"""ProjectCost repository — cost aggregation and breakdown queries."""

import uuid
from decimal import Decimal
from typing import Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repositories.base import BaseRepository
from app.models.cost import ProjectCost


class ProjectCostRepository(BaseRepository[ProjectCost]):
    model = ProjectCost

    async def list_for_project(
        self, project_id: uuid.UUID
    ) -> Sequence[ProjectCost]:
        """All cost records for a project, newest first."""
        result = await self.db.execute(
            select(ProjectCost)
            .where(ProjectCost.project_id == project_id)
            .order_by(ProjectCost.created_at.desc())
        )
        return result.scalars().all()

    async def total_for_project(self, project_id: uuid.UUID) -> Decimal:
        """Sum of all LLM costs for a project."""
        result = await self.db.execute(
            select(func.sum(ProjectCost.cost_usd))
            .where(ProjectCost.project_id == project_id)
        )
        return result.scalar_one() or Decimal("0")

    async def breakdown_by_agent(
        self, project_id: uuid.UUID
    ) -> list[dict]:
        """Per-agent cost and token breakdown."""
        result = await self.db.execute(
            select(
                ProjectCost.agent_name,
                ProjectCost.model,
                func.sum(ProjectCost.prompt_tokens).label("total_prompt_tokens"),
                func.sum(ProjectCost.completion_tokens).label("total_completion_tokens"),
                func.sum(ProjectCost.cost_usd).label("total_cost_usd"),
                func.count(ProjectCost.id).label("call_count"),
            )
            .where(ProjectCost.project_id == project_id)
            .group_by(ProjectCost.agent_name, ProjectCost.model)
            .order_by(func.sum(ProjectCost.cost_usd).desc())
        )
        return [
            {
                "agent_name": row.agent_name,
                "model": row.model,
                "total_prompt_tokens": row.total_prompt_tokens,
                "total_completion_tokens": row.total_completion_tokens,
                "total_cost_usd": row.total_cost_usd,
                "call_count": row.call_count,
            }
            for row in result.all()
        ]

    async def breakdown_by_provider(
        self, project_id: uuid.UUID
    ) -> list[dict]:
        """Per-provider cost breakdown."""
        result = await self.db.execute(
            select(
                ProjectCost.provider,
                func.sum(ProjectCost.cost_usd).label("total_cost_usd"),
            )
            .where(ProjectCost.project_id == project_id)
            .group_by(ProjectCost.provider)
        )
        return [
            {"provider": row.provider, "total_cost_usd": row.total_cost_usd}
            for row in result.all()
        ]

    async def record(
        self,
        project_id: uuid.UUID,
        agent_name: str,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: Decimal,
        task_id: uuid.UUID | None = None,
    ) -> ProjectCost:
        """Convenience method — record a single LLM API call cost."""
        return await self.create(
            project_id=project_id,
            task_id=task_id,
            agent_name=agent_name,
            model=model,
            provider=provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
        )
