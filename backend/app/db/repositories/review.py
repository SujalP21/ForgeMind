"""Review finding repository — council findings, cycle queries, score aggregation."""

import uuid
from typing import Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repositories.base import BaseRepository
from app.db.enums import FindingSeverity
from app.models.review import ReviewFinding


class ReviewFindingRepository(BaseRepository[ReviewFinding]):
    model = ReviewFinding

    async def list_for_project(
        self,
        project_id: uuid.UUID,
        *,
        cycle: int | None = None,
        agent_name: str | None = None,
        severity: FindingSeverity | None = None,
    ) -> Sequence[ReviewFinding]:
        """All findings for a project with optional filters."""
        stmt = (
            select(ReviewFinding)
            .where(ReviewFinding.project_id == project_id)
            .order_by(ReviewFinding.cycle, ReviewFinding.severity)
        )
        if cycle is not None:
            stmt = stmt.where(ReviewFinding.cycle == cycle)
        if agent_name:
            stmt = stmt.where(ReviewFinding.agent_name == agent_name)
        if severity:
            stmt = stmt.where(ReviewFinding.severity == severity)
        result = await self.db.execute(stmt)
        return result.scalars().all()

    async def list_for_cycle(
        self, project_id: uuid.UUID, cycle: int
    ) -> Sequence[ReviewFinding]:
        """All findings for a specific review cycle."""
        return await self.list_for_project(project_id, cycle=cycle)

    async def compute_consensus_score(
        self, project_id: uuid.UUID, cycle: int
    ) -> float:
        """
        Compute the weighted consensus score for a review cycle.
        Replicates the deterministic formula from review_council.py.
        """
        findings = await self.list_for_cycle(project_id, cycle)
        return sum(f.weighted_score for f in findings)

    async def count_by_severity(
        self, project_id: uuid.UUID, cycle: int
    ) -> dict[str, int]:
        """Count findings grouped by severity for a cycle."""
        result = await self.db.execute(
            select(ReviewFinding.severity, func.count(ReviewFinding.id))
            .where(ReviewFinding.project_id == project_id)
            .where(ReviewFinding.cycle == cycle)
            .group_by(ReviewFinding.severity)
        )
        return {row[0]: row[1] for row in result.all()}

    async def latest_cycle(self, project_id: uuid.UUID) -> int:
        """Return the highest review cycle number for a project."""
        result = await self.db.execute(
            select(func.max(ReviewFinding.cycle))
            .where(ReviewFinding.project_id == project_id)
        )
        return result.scalar_one() or 0
