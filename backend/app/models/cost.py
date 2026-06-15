"""
ProjectCost model — per-call LLM usage accounting.
Table: project_costs
"""

import uuid
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.db.session import Base
from app.db.mixins import UUIDMixin
from app.db.enums import LLMProvider

if TYPE_CHECKING:
    from app.models.project import Project
    from app.models.task import Task


class ProjectCost(UUIDMixin, Base):
    """
    Records every LLM API call made by any agent.

    One row per LLM call — enables:
    - Per-project cost aggregation
    - Per-agent cost breakdown
    - Per-model/provider cost analysis
    - Budget alerts (threshold on total_cost_usd)
    """

    __tablename__ = "project_costs"
    __table_args__ = (
        Index("idx_costs_project_id",  "project_id"),
        Index("idx_costs_task_id",     "task_id"),
        Index("idx_costs_agent_name",  "agent_name"),
        Index("idx_costs_model",       "model"),
        Index("idx_costs_provider",    "provider"),
        Index("idx_costs_created_at",  "created_at"),
        CheckConstraint("prompt_tokens     >= 0", name="ck_costs_prompt_tokens_positive"),
        CheckConstraint("completion_tokens >= 0", name="ck_costs_completion_tokens_positive"),
        CheckConstraint("cost_usd          >= 0", name="ck_costs_cost_positive"),
        {"comment": "Per-call LLM cost accounting for all agent invocations"},
    )

    # ─── Scope ───────────────────────────────────────────────────────────────
    project_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        comment="Owning project",
    )
    task_id: Mapped[uuid.UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("tasks.id", ondelete="SET NULL"),
        nullable=True,
        comment="Agent task that triggered this LLM call",
    )

    # ─── Attribution ─────────────────────────────────────────────────────────
    agent_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment="Name of the agent that made the call",
    )

    # ─── Model / Provider ─────────────────────────────────────────────────────
    model: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment="Exact model identifier (e.g. 'gemini-2.5-pro')",
    )
    provider: Mapped[LLMProvider] = mapped_column(
        String(50),
        nullable=False,
        comment="LLM provider: gemini | claude | openai",
    )

    # ─── Usage ───────────────────────────────────────────────────────────────
    prompt_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        comment="Input token count",
    )
    completion_tokens: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        comment="Output token count",
    )
    cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(10, 6),
        nullable=False,
        comment="Calculated cost in USD for this call",
    )

    # ─── Timestamp ───────────────────────────────────────────────────────────
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    # ─── Relationships ────────────────────────────────────────────────────────
    project: Mapped["Project"] = relationship(
        "Project",
        back_populates="costs",
        lazy="select",
    )
    task: Mapped["Task | None"] = relationship(
        "Task",
        back_populates="costs",
        lazy="select",
    )

    # ─── Properties ──────────────────────────────────────────────────────────
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens
