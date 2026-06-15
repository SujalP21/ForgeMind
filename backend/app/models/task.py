"""
Task model — individual work units dispatched to agents within a project.
Table: tasks
"""

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.db.session import Base
from app.db.mixins import UUIDMixin
from app.db.enums import TaskType, TaskStatus

if TYPE_CHECKING:
    from app.models.project import Project
    from app.models.agent import AgentDefinition
    from app.models.review import ReviewFinding
    from app.models.cost import ProjectCost


class Task(UUIDMixin, Base):
    """
    A single unit of agent work within a project.

    DAG execution:
        depends_on  — list of task IDs that must be COMPLETED before this
                      task can transition from QUEUED → RUNNING.
        parent_task_id — optional single-parent for simple chains.

    LangGraph parallel fan-out example:
        architect_task  (no deps)
        frontend_task   depends_on=[architect_task.id]
        backend_task    depends_on=[architect_task.id]
        review_task     depends_on=[frontend_task.id, backend_task.id]
    """

    __tablename__ = "tasks"
    __table_args__ = (
        Index("idx_tasks_project_id",        "project_id"),
        Index("idx_tasks_status",            "status"),
        Index("idx_tasks_task_type",         "task_type"),
        Index("idx_tasks_agent_id",          "agent_id"),
        # Composite indexes for the two most-common query shapes
        Index("idx_tasks_project_status",    "project_id", "status"),
        Index("idx_tasks_project_created",   "project_id", "created_at"),
        Index("idx_tasks_project_type",      "project_id", "task_type"),
        CheckConstraint("attempt >= 1",          name="ck_tasks_attempt_positive"),
        CheckConstraint("max_retries >= 0",      name="ck_tasks_max_retries_positive"),
        {"comment": "Individual agent work units — one row per agent invocation"},
    )

    # ─── Foreign Keys ─────────────────────────────────────────────────────────
    project_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        comment="Owning project",
    )
    agent_id: Mapped[uuid.UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("agent_definitions.id", ondelete="SET NULL"),
        nullable=True,
        comment="Agent that handled this task (nullable for system tasks)",
    )

    # ─── DAG Dependency Tracking ──────────────────────────────────────────────
    depends_on: Mapped[list[uuid.UUID]] = mapped_column(
        ARRAY(PG_UUID(as_uuid=True)),
        nullable=False,
        default=list,
        server_default="{}",
        comment=(
            "UUIDs of tasks that must be COMPLETED before this task starts. "
            "Supports parallel fan-out/fan-in in the LangGraph DAG."
        ),
    )
    parent_task_id: Mapped[uuid.UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("tasks.id", ondelete="SET NULL"),
        nullable=True,
        comment="Optional parent task for simple sequential chains",
    )

    # ─── Type / Status ────────────────────────────────────────────────────────
    task_type: Mapped[TaskType] = mapped_column(
        String(50),
        nullable=False,
        comment="One of 17 task types from architecture Section 4.5",
    )
    status: Mapped[TaskStatus] = mapped_column(
        String(50),
        nullable=False,
        default=TaskStatus.PENDING,
        server_default=TaskStatus.PENDING.value,
        comment="Current task execution status",
    )

    # ─── Retry Logic ─────────────────────────────────────────────────────────
    attempt: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
        server_default="1",
        comment="Current attempt number (1-indexed)",
    )
    max_retries: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=3,
        server_default="3",
        comment="Maximum allowed retries before escalation",
    )

    # ─── Payload ─────────────────────────────────────────────────────────────
    input_context: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
        comment="Context passed to the agent (file references, memory results, configs)",
    )
    output: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
        comment="Structured output from the agent",
    )
    error: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Error message or traceback if task failed",
    )

    # ─── Timing ──────────────────────────────────────────────────────────────
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="When agent picked up this task",
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="When agent finished (success or failure)",
    )

    # ─── Relationships ────────────────────────────────────────────────────────
    project: Mapped["Project"] = relationship(
        "Project",
        back_populates="tasks",
        lazy="select",
    )
    agent: Mapped["AgentDefinition | None"] = relationship(
        "AgentDefinition",
        back_populates="tasks",
        lazy="select",
    )
    # Self-referential parent
    parent: Mapped["Task | None"] = relationship(
        "Task",
        remote_side="Task.id",
        foreign_keys="[Task.parent_task_id]",
        lazy="select",
    )
    review_findings: Mapped[list["ReviewFinding"]] = relationship(
        "ReviewFinding",
        back_populates="task",
        cascade="all, delete-orphan",
        lazy="select",
    )
    costs: Mapped[list["ProjectCost"]] = relationship(
        "ProjectCost",
        back_populates="task",
        cascade="all, delete-orphan",
        lazy="select",
    )

    # ─── Properties ──────────────────────────────────────────────────────────
    @property
    def duration_ms(self) -> float | None:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds() * 1000
        return None

    @property
    def can_retry(self) -> bool:
        return self.attempt < self.max_retries and self.status == TaskStatus.FAILED

    @property
    def is_ready(self) -> bool:
        """
        True if this task has no unfulfilled dependencies.
        Caller must verify all depends_on task IDs are COMPLETED externally.
        This property is a hint — the authoritative check is in TaskRepository.
        """
        return len(self.depends_on) == 0
