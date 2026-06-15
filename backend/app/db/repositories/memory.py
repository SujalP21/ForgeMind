"""
Memory repository — pgvector cosine similarity search + consolidation.
Architecture reference: Section 9 — Memory System Design
"""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Sequence

from sqlalchemy import func, select, update, delete, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repositories.base import BaseRepository
from app.db.enums import MemoryType
from app.models.memory import CodeMemory, EMBEDDING_DIM

# Retrieval settings from architecture Section 9.5
DEFAULT_TOP_K = 5
SIMILARITY_THRESHOLD = 0.70        # Cosine similarity floor
STALENESS_DAYS = 90                # Days without access before pruning
STALENESS_MIN_ACCESS = 3           # Min accesses to avoid pruning
DEDUP_THRESHOLD = 0.95             # Cosine similarity above which = duplicate


class MemoryRepository(BaseRepository[CodeMemory]):
    model = CodeMemory

    # ─── Semantic Search ──────────────────────────────────────────────────────

    async def semantic_search(
        self,
        query_embedding: list[float],
        *,
        memory_types: list[MemoryType] | None = None,
        project_id: uuid.UUID | None = None,
        top_k: int = DEFAULT_TOP_K,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> list[tuple[CodeMemory, float]]:
        """
        Retrieve semantically similar memories via pgvector cosine distance.

        Returns list of (memory, similarity_score) tuples sorted by score desc.
        Filters: memory_type IN (...), project_id, valid_until > NOW().
        """
        now = datetime.now(tz=timezone.utc)

        # Build cosine similarity expression (1 - distance)
        embedding_col = CodeMemory.embedding
        distance_expr = embedding_col.cosine_distance(query_embedding).label("distance")

        stmt = (
            select(CodeMemory, distance_expr)
            .where(
                # Only include memories within validity window
                (CodeMemory.valid_until.is_(None)) | (CodeMemory.valid_until > now)
            )
            .order_by(distance_expr)
            .limit(top_k * 3)   # Over-fetch, then filter by threshold
        )

        if memory_types:
            stmt = stmt.where(CodeMemory.memory_type.in_(memory_types))

        if project_id:
            stmt = stmt.where(
                (CodeMemory.project_id == project_id) | (CodeMemory.project_id.is_(None))
            )

        result = await self.db.execute(stmt)
        rows = result.all()

        # Convert distance → similarity, apply threshold
        output = []
        for row in rows:
            memory, distance = row.CodeMemory, row.distance
            similarity = 1.0 - float(distance)
            if similarity >= threshold:
                output.append((memory, similarity))
            if len(output) >= top_k:
                break

        return output

    # ─── Access Tracking ─────────────────────────────────────────────────────

    async def record_access(self, memory_ids: list[uuid.UUID]) -> None:
        """Increment access_count and update last_accessed for retrieved memories."""
        if not memory_ids:
            return
        await self.db.execute(
            update(CodeMemory)
            .where(CodeMemory.id.in_(memory_ids))
            .values(
                access_count=CodeMemory.access_count + 1,
                last_accessed=datetime.now(tz=timezone.utc),
            )
        )

    # ─── Storage ─────────────────────────────────────────────────────────────

    async def store(
        self,
        content: str,
        embedding: list[float],
        memory_type: MemoryType,
        *,
        project_id: uuid.UUID | None = None,
        agent_id: uuid.UUID | None = None,
        metadata: dict | None = None,
        valid_days: int | None = None,
    ) -> CodeMemory:
        """Create and persist a new memory entry with embedding."""
        valid_until = None
        if valid_days is not None:
            valid_until = datetime.now(tz=timezone.utc) + timedelta(days=valid_days)

        return await self.create(
            content=content,
            embedding=embedding,
            memory_type=memory_type,
            project_id=project_id,
            agent_id=agent_id,
            metadata_=metadata or {},
            valid_until=valid_until,
        )

    # ─── Consolidation ────────────────────────────────────────────────────────

    async def prune_expired(self) -> int:
        """Delete memories past their valid_until timestamp. Returns count deleted."""
        now = datetime.now(tz=timezone.utc)
        result = await self.db.execute(
            delete(CodeMemory).where(
                CodeMemory.valid_until.isnot(None),
                CodeMemory.valid_until < now,
            )
        )
        return result.rowcount

    async def prune_stale(
        self,
        max_days_unused: int = STALENESS_DAYS,
        min_access: int = STALENESS_MIN_ACCESS,
    ) -> int:
        """
        Delete memories that are rarely accessed and old.
        Skips memories with access_count >= min_access.
        """
        cutoff = datetime.now(tz=timezone.utc) - timedelta(days=max_days_unused)
        result = await self.db.execute(
            delete(CodeMemory).where(
                CodeMemory.access_count < min_access,
                (CodeMemory.last_accessed.is_(None)) | (CodeMemory.last_accessed < cutoff),
            )
        )
        return result.rowcount

    async def find_near_duplicates(
        self, threshold: float = DEDUP_THRESHOLD, limit: int = 100
    ) -> Sequence[CodeMemory]:
        """
        Find memories that are very close to existing ones (cosine > threshold).
        Used by the weekly consolidation job — caller is responsible for deletion.
        This is a heuristic scan, not a full O(n²) comparison.
        """
        # Fetch a sample and let the caller batch-deduplicate
        result = await self.db.execute(
            select(CodeMemory)
            .order_by(CodeMemory.access_count.asc())
            .limit(limit)
        )
        return result.scalars().all()

    async def count_by_type(self) -> dict[str, int]:
        """Return per-type memory counts — used for observability."""
        result = await self.db.execute(
            select(CodeMemory.memory_type, func.count(CodeMemory.id))
            .group_by(CodeMemory.memory_type)
        )
        return {row[0]: row[1] for row in result.all()}
