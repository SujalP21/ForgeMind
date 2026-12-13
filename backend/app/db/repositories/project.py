"""
Project repository — lifecycle queries, status transitions, cost aggregation.
"""

import uuid
from decimal import Decimal
from typing import Sequence

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.repositories.base import BaseRepository
from app.db.enums import ProjectStatus
from app.models.project import Project


class ProjectRepository(BaseRepository[Project]):
    model = Project

    # ─── Queries ─────────────────────────────────────────────────────────────

    async def get_with_relations(self, project_id: uuid.UUID) -> Project | None:
        """Fetch project eagerly loading tasks, findings, and costs."""
        result = await self.db.execute(
            select(Project)
            .where(Project.id == project_id)
            .options(
                selectinload(Project.tasks),
                selectinload(Project.review_findings),
                selectinload(Project.costs),
            )
        )
        return result.scalar_one_or_none()

    async def list_by_user(
        self,
        user_id: uuid.UUID,
        *,
        status: ProjectStatus | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> Sequence[Project]:
        """List projects for a user, newest first, with optional status filter."""
        stmt = (
            select(Project)
            .where(Project.user_id == user_id)
            .order_by(Project.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        if status:
            stmt = stmt.where(Project.status == status)
        result = await self.db.execute(stmt)
        return result.scalars().all()

    async def list_active(
        self, *, offset: int = 0, limit: int = 100
    ) -> Sequence[Project]:
        """
        Return projects currently in-flight (not in a terminal state).
        Paginated to prevent unbounded full-table scans at scale.
        Default limit=100 is safe for the worker polling loop.
        """
        terminal = (ProjectStatus.COMPLETE, ProjectStatus.FAILED, ProjectStatus.CANCELLED, ProjectStatus.NEEDS_REVIEW)
        result = await self.db.execute(
            select(Project)
            .where(Project.status.notin_(terminal))
            .order_by(Project.created_at.asc())
            .offset(offset)
            .limit(limit)
        )
        return result.scalars().all()

    # ─── Status Transitions ───────────────────────────────────────────────────

    async def transition(
        self,
        project_id: uuid.UUID,
        status: ProjectStatus,
        current_phase: str | None = None,
    ) -> Project | None:
        """Atomically update status and current_phase."""
        values: dict = {"status": status}
        if current_phase is not None:
            values["current_phase"] = current_phase
        await self.db.execute(
            update(Project)
            .where(Project.id == project_id)
            .values(**values)
        )
        return await self.get(project_id)

    async def mark_complete(
        self,
        project_id: uuid.UUID,
        github_url: str,
        deployment_url: str,
    ) -> Project | None:
        """Set project as COMPLETE with final URLs and completion timestamp."""
        from datetime import datetime, timezone
        await self.db.execute(
            update(Project)
            .where(Project.id == project_id)
            .values(
                status=ProjectStatus.COMPLETE,
                github_url=github_url,
                deployment_url=deployment_url,
                completed_at=datetime.now(tz=timezone.utc),
            )
        )
        return await self.get(project_id)

    async def mark_failed(
        self, project_id: uuid.UUID, error_message: str
    ) -> Project | None:
        """Set project as FAILED with an error message and completion timestamp."""
        from datetime import datetime, timezone
        await self.db.execute(
            update(Project)
            .where(Project.id == project_id)
            .values(
                status=ProjectStatus.FAILED,
                current_phase="FAILED",
                error_message=error_message,
                completed_at=datetime.now(tz=timezone.utc),
            )
        )
        return await self.get(project_id)

    # ─── Counters ─────────────────────────────────────────────────────────────

    async def increment_review_cycles(self, project_id: uuid.UUID) -> None:
        await self.db.execute(
            update(Project)
            .where(Project.id == project_id)
            .values(review_cycles=Project.review_cycles + 1)
        )

    async def increment_debug_attempts(self, project_id: uuid.UUID) -> None:
        await self.db.execute(
            update(Project)
            .where(Project.id == project_id)
            .values(debug_attempts=Project.debug_attempts + 1)
        )

    async def add_cost(self, project_id: uuid.UUID, amount: Decimal) -> None:
        """Atomically add to the project's total_cost_usd."""
        await self.db.execute(
            update(Project)
            .where(Project.id == project_id)
            .values(total_cost_usd=Project.total_cost_usd + amount)
        )

    async def save_artifacts(
        self,
        project_id: uuid.UUID,
        *,
        spec: dict | None = None,
        architecture: dict | None = None,
        api_contract: dict | None = None,
        file_tree: dict | None = None,
        health_status: dict | None = None,
    ) -> None:
        """Persist JSONB artifact fields produced by agents."""
        values: dict = {}
        if spec is not None:            values["spec"] = spec
        if architecture is not None:    values["architecture"] = architecture
        if api_contract is not None:    values["api_contract"] = api_contract
        if file_tree is not None:       values["file_tree"] = file_tree
        if health_status is not None:   values["health_status"] = health_status
        if values:
            await self.db.execute(
                update(Project).where(Project.id == project_id).values(**values)
            )
