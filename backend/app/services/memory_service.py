"""
Memory Service — unified facade for all memory operations.

Architecture reference: Section 9 — Memory System Design

This is the single interface that BaseAgent and AgentRunner use for:
- enrich_agent_context()  — retrieve relevant memories for prompt injection
- store_memory()          — persist new memories from agent outputs
- consolidate()           — prune, deduplicate, and expire stale memories
- get_stats()             — observability metrics

Constructor: MemoryService(session) where session is an AsyncSession.

Design:
- Wraps MemoryRepository (pgvector queries) + LLM Gateway (embedding generation)
- All public methods are async and production-ready (logging, error handling)
- Thread-safe: all state is per-invocation or from the injected DB session
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.enums import MemoryType
from app.db.repositories.memory import MemoryRepository
from app.services.memory_helpers import (
    AGENT_MEMORY_TYPES,
    MEMORY_VALIDITY_DAYS,
    MemoryResult,
    is_near_duplicate,
    pick_best_of_duplicates,
    score_and_rank,
)
from app.services.memory_retrieval import (
    RetrievalResult,
    retrieve_for_agent,
)

logger = logging.getLogger(__name__)


# ─── Consolidation result ────────────────────────────────────────────────────

@dataclass
class ConsolidationResult:
    """Result of a consolidation/pruning run."""
    expired_deleted: int = 0
    stale_deleted: int = 0
    duplicates_deleted: int = 0
    total_remaining: int = 0
    duration_ms: float = 0.0


# ─── Memory stats ────────────────────────────────────────────────────────────

@dataclass
class MemoryStats:
    """Observability metrics for the memory system."""
    total_memories: int = 0
    by_type: dict[str, int] | None = None
    oldest_memory: datetime | None = None
    newest_memory: datetime | None = None
    avg_access_count: float = 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# MEMORY SERVICE
# ═══════════════════════════════════════════════════════════════════════════════

class MemoryService:
    """
    Three-layer memory: Working Memory, Project Memory, Long-Term (pgvector).

    All memory operations flow through this class:
    1. Retrieval: enrich_agent_context() → embed query → semantic search → score → rank
    2. Storage:   store_memory()          → embed content → dedup check → store in pgvector
    3. Cleanup:   consolidate()           → prune expired + stale + duplicates

    Constructor takes an AsyncSession so each invocation has its own
    transactional scope (important since agent runs can span minutes).
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self._repo = MemoryRepository(db)
        self._settings = get_settings()

    # ═══════════════════════════════════════════════════════════════════════════
    # RETRIEVAL — called by BaseAgent._retrieve_memory()
    # ═══════════════════════════════════════════════════════════════════════════

    async def enrich_agent_context(
        self,
        agent_name: str,
        task_description: str,
        project_context: dict | None = None,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Retrieve relevant memories and return as a list of dicts for prompt injection.

        This is the primary interface called by BaseAgent._retrieve_memory().

        Steps:
        1. Generate embedding for the task description
        2. Determine which memory types this agent needs
        3. Run semantic search with multi-factor scoring
        4. Return top-k results as dicts

        Args:
            agent_name: Agent name (e.g., "spec", "frontend").
            task_description: Natural language query for semantic search.
            project_context: Optional dict with project_id for scoping.
            top_k: Max results (defaults to settings.memory_top_k).

        Returns:
            list of dicts, each with: content, memory_type, similarity,
            relevance_score, metadata, memory_id, access_count, project_id.
        """
        resolved_top_k = top_k or self._settings.memory_top_k
        threshold = self._settings.memory_similarity_threshold

        # 1. Check if this agent has memory types configured
        memory_types = AGENT_MEMORY_TYPES.get(agent_name, [])
        if not memory_types:
            logger.debug(
                "memory_service: agent '%s' has no memory types configured — skipping",
                agent_name,
            )
            return []

        # 2. Generate embedding for the query
        query_embedding = await self._embed_text(task_description)
        if not query_embedding:
            logger.warning(
                "memory_service: embedding generation failed for agent '%s'",
                agent_name,
            )
            return []

        # 3. Extract project_id for scoping
        project_id = None
        if project_context and project_context.get("project_id"):
            try:
                project_id = uuid.UUID(str(project_context["project_id"]))
            except (ValueError, TypeError):
                pass

        # 4. Run retrieval
        result = await retrieve_for_agent(
            repo=self._repo,
            agent_name=agent_name,
            query_embedding=query_embedding,
            project_id=project_id,
            top_k=resolved_top_k,
            threshold=threshold,
        )

        logger.info(
            "memory_service: agent=%s retrieved %d memories "
            "(candidates=%d, types=%s, project_scoped=%s)",
            agent_name,
            len(result.memories),
            result.total_candidates,
            result.memory_types_searched,
            result.project_scoped,
        )

        # 5. Convert to dicts for the agent
        return [m.to_dict() for m in result.memories]

    # ═══════════════════════════════════════════════════════════════════════════
    # STORAGE — called by BaseAgent.store_memory()
    # ═══════════════════════════════════════════════════════════════════════════

    async def store_memory(
        self,
        content: str,
        memory_type: str,
        project_id: str | None = None,
        agent_id: str | None = None,
        metadata: dict | None = None,
    ) -> str:
        """
        Store a new memory entry with auto-generated embedding.

        Steps:
        1. Validate inputs
        2. Generate embedding for the content
        3. Check for near-duplicates (cosine > dedup_threshold)
        4. Store in the code_memories table
        5. Return the memory ID

        Args:
            content: Text content to store and embed.
            memory_type: MemoryType string value (e.g., "spec_template").
            project_id: Optional project UUID string.
            agent_id: Optional agent name or UUID string.
            metadata: Optional metadata dict.

        Returns:
            Memory ID as a string.

        Raises:
            ValueError: If content is empty or memory_type is invalid.
        """
        # 1. Validate
        if not content or not content.strip():
            raise ValueError("Memory content cannot be empty")

        try:
            mem_type = MemoryType(memory_type)
        except ValueError:
            raise ValueError(
                f"Invalid memory type: '{memory_type}'. "
                f"Valid types: {[t.value for t in MemoryType]}"
            )

        # 2. Generate embedding
        embedding = await self._embed_text(content)
        if not embedding:
            raise RuntimeError(
                f"Failed to generate embedding for memory (type={memory_type})"
            )

        # 3. Check for near-duplicates
        dedup_threshold = self._settings.memory_dedup_threshold
        near_dupes = await self._repo.semantic_search(
            query_embedding=embedding,
            memory_types=[mem_type],
            project_id=uuid.UUID(project_id) if project_id else None,
            top_k=3,
            threshold=dedup_threshold,
        )

        if near_dupes:
            best_dupe = near_dupes[0]  # Highest similarity
            dupe_mem, similarity = best_dupe
            logger.info(
                "memory_service: near-duplicate found (similarity=%.4f, threshold=%.2f)"
                " — updating access instead of creating new memory",
                similarity, dedup_threshold,
            )
            # Update existing memory's access count instead of creating duplicate
            await self._repo.record_access([dupe_mem.id])
            await self.db.commit()
            return str(dupe_mem.id)

        # 4. Determine validity window
        valid_days = MEMORY_VALIDITY_DAYS.get(memory_type)

        # 5. Store
        proj_uuid = uuid.UUID(project_id) if project_id else None
        # agent_id might be a name string (from BaseAgent.name) — skip UUID conversion
        agent_uuid = None
        if agent_id:
            try:
                agent_uuid = uuid.UUID(agent_id)
            except ValueError:
                # agent_id is a name string, not a UUID — store in metadata instead
                if metadata is None:
                    metadata = {}
                metadata["agent_name"] = agent_id

        memory = await self._repo.store(
            content=content,
            embedding=embedding,
            memory_type=mem_type,
            project_id=proj_uuid,
            agent_id=agent_uuid,
            metadata=metadata,
            valid_days=valid_days,
        )
        await self.db.commit()

        logger.info(
            "memory_service: stored memory id=%s type=%s project=%s (%d chars)",
            memory.id, memory_type, project_id or "global", len(content),
        )

        return str(memory.id)

    # ═══════════════════════════════════════════════════════════════════════════
    # CONSOLIDATION — called by periodic Celery job
    # ═══════════════════════════════════════════════════════════════════════════

    async def consolidate(self) -> ConsolidationResult:
        """
        Run full memory consolidation:
        1. Delete expired memories (past valid_until)
        2. Delete stale memories (low access + old)
        3. Deduplicate near-identical memories

        This should be run weekly via Celery beat or a scheduled task.
        Architecture reference: Section 9.4

        Returns:
            ConsolidationResult with counts of deleted/remaining memories.
        """
        import time
        start = time.monotonic()

        result = ConsolidationResult()

        # 1. Prune expired
        result.expired_deleted = await self._repo.prune_expired()
        logger.info(
            "memory_service: consolidation — pruned %d expired memories",
            result.expired_deleted,
        )

        # 2. Prune stale
        result.stale_deleted = await self._repo.prune_stale(
            max_days_unused=self._settings.memory_staleness_days,
            min_access=3,
        )
        logger.info(
            "memory_service: consolidation — pruned %d stale memories",
            result.stale_deleted,
        )

        # 3. Deduplicate
        result.duplicates_deleted = await self._deduplicate_memories()
        logger.info(
            "memory_service: consolidation — removed %d duplicates",
            result.duplicates_deleted,
        )

        await self.db.commit()

        # 4. Get remaining count
        type_counts = await self._repo.count_by_type()
        result.total_remaining = sum(type_counts.values())

        elapsed = time.monotonic() - start
        result.duration_ms = elapsed * 1000

        logger.info(
            "memory_service: consolidation complete in %.1fms — "
            "expired=%d stale=%d dupes=%d remaining=%d",
            result.duration_ms,
            result.expired_deleted,
            result.stale_deleted,
            result.duplicates_deleted,
            result.total_remaining,
        )

        return result

    async def _deduplicate_memories(self, batch_size: int = 100) -> int:
        """
        Find and remove near-duplicate memories.

        Strategy: fetch low-access-count memories in batches, compare
        embeddings pairwise, keep the best of each duplicate group.
        """
        candidates = await self._repo.find_near_duplicates(
            threshold=self._settings.memory_dedup_threshold,
            limit=batch_size,
        )

        if len(candidates) < 2:
            return 0

        # Build duplicate groups via pairwise comparison
        # This is O(n²) but with small batch_size (100) it's fine
        to_delete: set[uuid.UUID] = set()
        processed: set[uuid.UUID] = set()

        for i, mem_a in enumerate(candidates):
            if mem_a.id in processed:
                continue

            group = [mem_a]

            for mem_b in candidates[i + 1:]:
                if mem_b.id in processed:
                    continue

                if (
                    mem_a.memory_type == mem_b.memory_type
                    and mem_a.embedding is not None
                    and mem_b.embedding is not None
                    and is_near_duplicate(
                        list(mem_a.embedding),
                        list(mem_b.embedding),
                        threshold=self._settings.memory_dedup_threshold,
                    )
                ):
                    group.append(mem_b)

            if len(group) > 1:
                # Convert to MemoryResult for picking best
                results = [
                    MemoryResult(
                        memory_id=str(m.id),
                        content=m.content,
                        memory_type=m.memory_type if isinstance(m.memory_type, str) else m.memory_type.value,
                        access_count=m.access_count or 0,
                        created_at=m.created_at,
                    )
                    for m in group
                ]
                best = pick_best_of_duplicates(results)

                for m in group:
                    processed.add(m.id)
                    if str(m.id) != best.memory_id:
                        to_delete.add(m.id)

        # Delete duplicates
        deleted_count = 0
        for mid in to_delete:
            try:
                mem = await self._repo.get_by_id(mid)
                if mem:
                    await self._repo.delete(mid)
                    deleted_count += 1
            except Exception as exc:
                logger.warning(
                    "memory_service: failed to delete duplicate %s: %s", mid, exc,
                )

        return deleted_count

    # ═══════════════════════════════════════════════════════════════════════════
    # OBSERVABILITY
    # ═══════════════════════════════════════════════════════════════════════════

    async def get_stats(self) -> MemoryStats:
        """
        Get memory system statistics for observability dashboards.

        Returns per-type counts, total count, and average access count.
        """
        type_counts = await self._repo.count_by_type()
        total = sum(type_counts.values())

        return MemoryStats(
            total_memories=total,
            by_type=type_counts,
        )

    async def get_agent_memory_config(self, agent_name: str) -> dict:
        """
        Get the memory configuration for a specific agent.

        Useful for debugging and admin dashboards.
        """
        return {
            "agent": agent_name,
            "memory_types": AGENT_MEMORY_TYPES.get(agent_name, []),
            "top_k": self._settings.memory_top_k,
            "similarity_threshold": self._settings.memory_similarity_threshold,
            "dedup_threshold": self._settings.memory_dedup_threshold,
            "validity_windows": {
                t: MEMORY_VALIDITY_DAYS.get(t)
                for t in AGENT_MEMORY_TYPES.get(agent_name, [])
            },
        }

    # ═══════════════════════════════════════════════════════════════════════════
    # EMBEDDING GENERATION (via LLM Gateway)
    # ═══════════════════════════════════════════════════════════════════════════

    async def _embed_text(self, text: str) -> list[float]:
        """
        Generate a 1536-dim embedding for text using the LLM Gateway.

        Falls back gracefully if the gateway is unavailable.
        Truncates text to avoid exceeding embedding model limits.
        """
        if not text or not text.strip():
            return []

        # Truncate to embedding model limit (~8K tokens ≈ ~32K chars)
        max_chars = 32_000
        if len(text) > max_chars:
            text = text[:max_chars]
            logger.debug(
                "memory_service: truncated text to %d chars for embedding", max_chars,
            )

        try:
            from app.llm_gateway.gateway import LLMGateway

            # Get or create gateway singleton
            if not hasattr(self, "_gateway"):
                self._gateway = LLMGateway()

            embedding = await self._gateway.embed(text)

            if not embedding:
                logger.warning("memory_service: embedding returned empty vector")
                return []

            return embedding

        except Exception as exc:
            logger.error(
                "memory_service: embedding generation failed: %s", exc,
            )
            return []

    # ═══════════════════════════════════════════════════════════════════════════
    # BATCH OPERATIONS
    # ═══════════════════════════════════════════════════════════════════════════

    async def store_batch(
        self,
        entries: list[dict],
    ) -> list[str]:
        """
        Store multiple memories in a single transaction.

        Each entry dict must contain: content, memory_type.
        Optional: project_id, agent_id, metadata.

        Returns list of memory IDs.
        """
        ids: list[str] = []
        for entry in entries:
            try:
                mid = await self.store_memory(
                    content=entry["content"],
                    memory_type=entry["memory_type"],
                    project_id=entry.get("project_id"),
                    agent_id=entry.get("agent_id"),
                    metadata=entry.get("metadata"),
                )
                ids.append(mid)
            except Exception as exc:
                logger.warning(
                    "memory_service: batch store failed for entry: %s", exc,
                )
                ids.append("")  # Placeholder for failed entries

        return ids

    async def search_raw(
        self,
        query: str,
        memory_types: list[str] | None = None,
        project_id: str | None = None,
        top_k: int = 10,
        threshold: float = 0.60,
    ) -> list[dict]:
        """
        Raw semantic search — useful for admin tools and debugging.

        Unlike enrich_agent_context(), this doesn't filter by agent
        and returns results at a lower threshold.
        """
        embedding = await self._embed_text(query)
        if not embedding:
            return []

        types = None
        if memory_types:
            types = [MemoryType(t) for t in memory_types]

        proj_uuid = uuid.UUID(project_id) if project_id else None

        raw_results = await self._repo.semantic_search(
            query_embedding=embedding,
            memory_types=types,
            project_id=proj_uuid,
            top_k=top_k,
            threshold=threshold,
        )

        return [
            {
                "memory_id": str(mem.id),
                "content": mem.content[:500],  # Truncate for list views
                "memory_type": mem.memory_type if isinstance(mem.memory_type, str) else mem.memory_type.value,
                "similarity": round(similarity, 4),
                "access_count": mem.access_count,
                "created_at": mem.created_at.isoformat() if mem.created_at else None,
                "project_id": str(mem.project_id) if mem.project_id else None,
            }
            for mem, similarity in raw_results
        ]
