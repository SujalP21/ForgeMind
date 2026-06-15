"""Task repository — agent work unit lifecycle and retry management."""

import uuid
from datetime import datetime, timezone
from typing import Sequence

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repositories.base import BaseRepository
from app.db.enums import TaskType, TaskStatus
from app.models.task import Task


class TaskRepository(BaseRepository[Task]):
    model = Task

    # ─── Queries ─────────────────────────────────────────────────────────────

    async def list_for_project(
        self,
        project_id: uuid.UUID,
        *,
        status: TaskStatus | None = None,
        task_type: TaskType | None = None,
    ) -> Sequence[Task]:
        """All tasks for a project, oldest first, with optional filters."""
        stmt = (
            select(Task)
            .where(Task.project_id == project_id)
            .order_by(Task.created_at.asc())
        )
        if status:
            stmt = stmt.where(Task.status == status)
        if task_type:
            stmt = stmt.where(Task.task_type == task_type)
        result = await self.db.execute(stmt)
        return result.scalars().all()

    async def get_latest(
        self, project_id: uuid.UUID, task_type: TaskType
    ) -> Task | None:
        """Get the most recent task of a given type for a project."""
        result = await self.db.execute(
            select(Task)
            .where(Task.project_id == project_id)
            .where(Task.task_type == task_type)
            .order_by(Task.created_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_pending_for_agent(
        self, agent_id: uuid.UUID
    ) -> Sequence[Task]:
        """Get QUEUED tasks assigned to a specific agent."""
        result = await self.db.execute(
            select(Task)
            .where(Task.agent_id == agent_id)
            .where(Task.status == TaskStatus.QUEUED)
            .order_by(Task.created_at.asc())
        )
        return result.scalars().all()

    # ─── Lifecycle ────────────────────────────────────────────────────────────

    async def start(self, task_id: uuid.UUID) -> Task | None:
        """Mark task as RUNNING and record start time."""
        await self.db.execute(
            update(Task)
            .where(Task.id == task_id)
            .values(status=TaskStatus.RUNNING, started_at=datetime.now(tz=timezone.utc))
        )
        return await self.get(task_id)

    async def complete(self, task_id: uuid.UUID, output: dict) -> Task | None:
        """Mark task as COMPLETED with output payload."""
        await self.db.execute(
            update(Task)
            .where(Task.id == task_id)
            .values(
                status=TaskStatus.COMPLETED,
                output=output,
                completed_at=datetime.now(tz=timezone.utc),
            )
        )
        return await self.get(task_id)

    async def fail(
        self, task_id: uuid.UUID, error: str, *, escalate: bool = False
    ) -> Task | None:
        """Mark task as FAILED (or ESCALATED) with error message."""
        new_status = TaskStatus.ESCALATED if escalate else TaskStatus.FAILED
        await self.db.execute(
            update(Task)
            .where(Task.id == task_id)
            .values(
                status=new_status,
                error=error,
                completed_at=datetime.now(tz=timezone.utc),
            )
        )
        return await self.get(task_id)

    async def retry(self, task_id: uuid.UUID) -> Task | None:
        """Increment attempt counter and reset to QUEUED for retry."""
        await self.db.execute(
            update(Task)
            .where(Task.id == task_id)
            .values(
                status=TaskStatus.QUEUED,
                attempt=Task.attempt + 1,
                error=None,
                started_at=None,
                completed_at=None,
            )
        )
        return await self.get(task_id)
