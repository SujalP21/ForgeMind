"""
Memory retrieval module — specialised retrieval strategies per memory type.

Architecture reference: Section 9.3 — Semantic Search for Context Enrichment

Provides typed retrieval functions for each MemoryType category:
- spec template retrieval (for Spec Agent)
- architecture pattern retrieval (for Architect Agent)
- code pattern retrieval (for Frontend/Backend/QA/Debug Agents)
- bug fix pattern retrieval (for Debug/QA/Monitor Agents)
- review finding retrieval (for Reviewer/Security Agents)
- deploy config retrieval (for DevOps/Deploy Agents)
- post-deploy issue retrieval (for Monitor Agent)

Each function wraps MemoryRepository.semantic_search() with type-specific
filtering, scoring adjustments, and result formatting.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.enums import MemoryType
from app.db.repositories.memory import MemoryRepository
from app.services.memory_helpers import (
    MemoryResult,
    score_and_rank,
)

logger = logging.getLogger(__name__)


# ─── Typed retrieval result ──────────────────────────────────────────────────

@dataclass
class RetrievalResult:
    """Aggregated retrieval result with metadata for telemetry."""
    memories: list[MemoryResult]
    total_candidates: int    # Pre-threshold count
    memory_types_searched: list[str]
    project_scoped: bool


# ─── Core retrieval logic ────────────────────────────────────────────────────

async def _retrieve(
    repo: MemoryRepository,
    query_embedding: list[float],
    memory_types: list[MemoryType],
    *,
    project_id: uuid.UUID | None = None,
    top_k: int = 5,
    threshold: float = 0.70,
) -> RetrievalResult:
    """
    Core retrieval: semantic search → score → rank.

    Steps:
    1. Call MemoryRepository.semantic_search() (pgvector cosine)
    2. Convert DB rows to MemoryResult objects
    3. Apply multi-factor scoring (similarity + freshness + popularity)
    4. Rank and truncate to top_k
    5. Record access for returned memories

    Args:
        repo: Active MemoryRepository with a DB session.
        query_embedding: 1536-dim embedding of the query text.
        memory_types: Which MemoryType categories to search.
        project_id: Scope to a specific project (+ global memories).
        top_k: Maximum results to return.
        threshold: Minimum cosine similarity.

    Returns:
        RetrievalResult with scored and ranked memories.
    """
    # 1. Semantic search
    raw_results = await repo.semantic_search(
        query_embedding=query_embedding,
        memory_types=memory_types,
        project_id=project_id,
        top_k=top_k * 2,  # Over-fetch for scoring to filter
        threshold=threshold,
    )

    total_candidates = len(raw_results)

    if not raw_results:
        return RetrievalResult(
            memories=[],
            total_candidates=0,
            memory_types_searched=[t.value for t in memory_types],
            project_scoped=project_id is not None,
        )

    # 2. Convert to MemoryResult
    memory_results = [
        MemoryResult(
            memory_id=str(mem.id),
            content=mem.content,
            memory_type=mem.memory_type if isinstance(mem.memory_type, str) else mem.memory_type.value,
            metadata=mem.metadata_ if hasattr(mem, "metadata_") else {},
            similarity=similarity,
            access_count=mem.access_count or 0,
            created_at=mem.created_at,
            last_accessed=mem.last_accessed,
            project_id=str(mem.project_id) if mem.project_id else None,
        )
        for mem, similarity in raw_results
    ]

    # 3. Score and rank
    scored = score_and_rank(memory_results)

    # 4. Truncate to top_k
    top_results = scored[:top_k]

    # 5. Record access
    accessed_ids = [uuid.UUID(r.memory_id) for r in top_results]
    if accessed_ids:
        try:
            await repo.record_access(accessed_ids)
        except Exception as exc:
            logger.warning("memory_retrieval: access tracking failed: %s", exc)

    return RetrievalResult(
        memories=top_results,
        total_candidates=total_candidates,
        memory_types_searched=[t.value for t in memory_types],
        project_scoped=project_id is not None,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# TYPE-SPECIFIC RETRIEVAL FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

async def retrieve_spec_templates(
    repo: MemoryRepository,
    query_embedding: list[float],
    *,
    project_id: uuid.UUID | None = None,
    top_k: int = 3,
    threshold: float = 0.65,
) -> RetrievalResult:
    """
    Retrieve similar past specifications.

    Used by: SpecAgent
    Lower threshold (0.65) because specs are diverse — even loosely
    similar templates provide useful structural guidance.
    """
    return await _retrieve(
        repo, query_embedding,
        [MemoryType.SPEC_TEMPLATE],
        project_id=project_id,
        top_k=top_k,
        threshold=threshold,
    )


async def retrieve_architecture_patterns(
    repo: MemoryRepository,
    query_embedding: list[float],
    *,
    project_id: uuid.UUID | None = None,
    top_k: int = 3,
    threshold: float = 0.70,
) -> RetrievalResult:
    """
    Retrieve similar architecture patterns.

    Used by: ArchitectAgent, DevOpsAgent
    Searches both architecture_pattern and spec_template types
    to give the architect a holistic view.
    """
    return await _retrieve(
        repo, query_embedding,
        [MemoryType.ARCHITECTURE_PATTERN, MemoryType.SPEC_TEMPLATE],
        project_id=project_id,
        top_k=top_k,
        threshold=threshold,
    )


async def retrieve_code_patterns(
    repo: MemoryRepository,
    query_embedding: list[float],
    *,
    project_id: uuid.UUID | None = None,
    top_k: int = 5,
    threshold: float = 0.72,
) -> RetrievalResult:
    """
    Retrieve similar code patterns.

    Used by: FrontendAgent, BackendAgent, QAAgent, DebugAgent
    Slightly higher threshold (0.72) — code patterns need to be genuinely
    relevant to avoid injecting misleading context.
    """
    return await _retrieve(
        repo, query_embedding,
        [MemoryType.CODE_PATTERN],
        project_id=project_id,
        top_k=top_k,
        threshold=threshold,
    )


async def retrieve_bug_fix_patterns(
    repo: MemoryRepository,
    query_embedding: list[float],
    *,
    project_id: uuid.UUID | None = None,
    top_k: int = 5,
    threshold: float = 0.70,
) -> RetrievalResult:
    """
    Retrieve similar bug fix patterns (problem → solution pairs).

    Used by: DebugAgent, QAAgent, MonitorAgent
    Searches both bug_fix and code_pattern types since bug fixes
    often involve code pattern context.
    """
    return await _retrieve(
        repo, query_embedding,
        [MemoryType.BUG_FIX, MemoryType.CODE_PATTERN],
        project_id=project_id,
        top_k=top_k,
        threshold=threshold,
    )


async def retrieve_review_findings(
    repo: MemoryRepository,
    query_embedding: list[float],
    *,
    project_id: uuid.UUID | None = None,
    top_k: int = 5,
    threshold: float = 0.68,
) -> RetrievalResult:
    """
    Retrieve similar review findings.

    Used by: ReviewerAgent, SecurityAgent
    Lower threshold (0.68) — review insights are valuable even at
    moderate similarity because they highlight common anti-patterns.
    """
    return await _retrieve(
        repo, query_embedding,
        [MemoryType.REVIEW_FINDING],
        project_id=project_id,
        top_k=top_k,
        threshold=threshold,
    )


async def retrieve_deploy_configs(
    repo: MemoryRepository,
    query_embedding: list[float],
    *,
    project_id: uuid.UUID | None = None,
    top_k: int = 3,
    threshold: float = 0.72,
) -> RetrievalResult:
    """
    Retrieve similar deployment configurations.

    Used by: DevOpsAgent, DeployAgent
    """
    return await _retrieve(
        repo, query_embedding,
        [MemoryType.DEPLOY_CONFIG, MemoryType.ARCHITECTURE_PATTERN],
        project_id=project_id,
        top_k=top_k,
        threshold=threshold,
    )


async def retrieve_post_deploy_issues(
    repo: MemoryRepository,
    query_embedding: list[float],
    *,
    project_id: uuid.UUID | None = None,
    top_k: int = 5,
    threshold: float = 0.68,
) -> RetrievalResult:
    """
    Retrieve similar post-deployment issues and bug fixes.

    Used by: MonitorAgent
    Lower threshold because production issues can have subtle patterns
    that are worth surfacing.
    """
    return await _retrieve(
        repo, query_embedding,
        [MemoryType.POST_DEPLOY_ISSUE, MemoryType.BUG_FIX],
        project_id=project_id,
        top_k=top_k,
        threshold=threshold,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-TYPE RETRIEVAL (for agents that query multiple types)
# ═══════════════════════════════════════════════════════════════════════════════

async def retrieve_for_agent(
    repo: MemoryRepository,
    agent_name: str,
    query_embedding: list[float],
    *,
    project_id: uuid.UUID | None = None,
    top_k: int = 5,
    threshold: float = 0.70,
) -> RetrievalResult:
    """
    Generic retrieval dispatched by agent name.

    Uses the AGENT_MEMORY_TYPES mapping to determine which types to search,
    then calls the appropriate type-specific function.

    Falls back to the generic _retrieve() if no specialised function exists.
    """
    from app.services.memory_helpers import AGENT_MEMORY_TYPES

    type_strings = AGENT_MEMORY_TYPES.get(agent_name, [])
    if not type_strings:
        return RetrievalResult(
            memories=[], total_candidates=0,
            memory_types_searched=[], project_scoped=False,
        )

    # Convert string values to MemoryType enums
    memory_types = []
    for ts in type_strings:
        try:
            memory_types.append(MemoryType(ts))
        except ValueError:
            logger.warning(
                "memory_retrieval: unknown memory type '%s' for agent '%s'",
                ts, agent_name,
            )

    if not memory_types:
        return RetrievalResult(
            memories=[], total_candidates=0,
            memory_types_searched=type_strings, project_scoped=False,
        )

    return await _retrieve(
        repo, query_embedding,
        memory_types,
        project_id=project_id,
        top_k=top_k,
        threshold=threshold,
    )
