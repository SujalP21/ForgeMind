"""
Project model — tracks the entire SDLC lifecycle of a user-submitted project.
Table: projects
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
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.db.session import Base
from app.db.mixins import AuditMixin
from app.db.enums import ProjectStatus

if TYPE_CHECKING:
    from app.models.user import User
    from app.models.task import Task
    from app.models.review import ReviewFinding
    from app.models.cost import ProjectCost


class Project(AuditMixin, Base):
    """
    Project lifecycle record — created when a user submits a prompt.

    Status machine (from architecture Section 4.6):
        SUBMITTED → PLANNING → ARCHITECTING → CODING → REVIEWING
        → TESTING → DEBUGGING → DOCUMENTING → COMMITTING
        → DEPLOYING → MONITORING → COMPLETE
        (or FAILED / NEEDS_REVIEW at any point)
    """

    __tablename__ = "projects"
    __table_args__ = (
        Index("idx_projects_user_id",   "user_id"),
        Index("idx_projects_status",    "status"),
        Index("idx_projects_created_at","created_at"),
        CheckConstraint("review_cycles  >= 0", name="ck_projects_review_cycles_positive"),
        CheckConstraint("debug_attempts >= 0", name="ck_projects_debug_attempts_positive"),
        CheckConstraint("total_cost_usd >= 0", name="ck_projects_cost_positive"),
        {"comment": "Tracks the full SDLC lifecycle for each user project"},
    )

    # ─── Ownership ────────────────────────────────────────────────────────────
    user_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        comment="Owner of this project",
    )

    # ─── Input ───────────────────────────────────────────────────────────────
    prompt: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="Original natural-language prompt submitted by the user",
    )

    # ─── State Machine ────────────────────────────────────────────────────────
    status: Mapped[ProjectStatus] = mapped_column(
        String(50),
        nullable=False,
        default=ProjectStatus.SUBMITTED,
        server_default=ProjectStatus.SUBMITTED.value,
        comment="Current state-machine phase",
    )
    current_phase: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        comment="Human-readable current phase label",
    )

    # ─── Outputs ─────────────────────────────────────────────────────────────
    github_url: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="URL to the generated GitHub repository",
    )
    deployment_url: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Live URL of the deployed application",
    )

    # ─── Structured Artifacts (JSONB) ─────────────────────────────────────────
    spec: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
        comment="Structured spec produced by the Spec Agent",
    )
    architecture: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
        comment="Architecture document produced by the Architect Agent",
    )
    api_contract: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
        comment="API contract (decouples Frontend/Backend code gen)",
    )
    file_tree: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
        comment="Planned file tree from Architect Agent",
    )
    health_status: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
        comment="Post-deployment health report from Monitor Agent",
    )

    # ─── Local Verification ──────────────────────────────────────────────────
    local_url: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Host-accessible URL of the locally-running application",
    )
    verification_mode: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
        comment="Verification mode: LOCAL or DEPLOYED",
    )
    browser_test_results: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
        comment="Structured browser E2E test results from Playwright verification",
    )
    browser_status: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
        comment="Browser verification status: PASSED, UNVERIFIED, APP_FAILURE",
    )

    # ─── Counters ────────────────────────────────────────────────────────────
    review_cycles: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
        comment="Number of review-revision cycles completed",
    )
    debug_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
        comment="Number of debug attempts made",
    )
    post_deploy_fix_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
        comment="Post-deployment fix attempts",
    )

    # ─── Cost Tracking ───────────────────────────────────────────────────────
    total_cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(10, 6),
        nullable=False,
        default=Decimal("0"),
        server_default="0",
        comment="Cumulative LLM cost across all agents in USD",
    )

    # ─── LLM Selection ───────────────────────────────────────────────────────
    llm_provider: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        comment="User-selected LLM provider: google, openai, anthropic",
    )
    llm_model: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
        comment="User-selected LLM model: gemini-2.5-flash, gpt-4o, etc.",
    )
    routing_mode: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
        default="auto",
        server_default="auto",
        comment="Routing mode: auto or user_selected",
    )
    llm_preflight_result: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
        comment="LLM preflight validation result (PreflightResult.to_dict())",
    )

    # ─── Error Handling ───────────────────────────────────────────────────────
    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Last error message if status=FAILED",
    )

    # ─── Lifecycle Timestamps ─────────────────────────────────────────────────
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Timestamp when project reached COMPLETE or FAILED",
    )

    # ─── Relationships ────────────────────────────────────────────────────────
    user: Mapped["User"] = relationship(
        "User",
        back_populates="projects",
        lazy="select",
    )
    tasks: Mapped[list["Task"]] = relationship(
        "Task",
        back_populates="project",
        cascade="all, delete-orphan",
        lazy="select",
        order_by="Task.created_at",
    )
    review_findings: Mapped[list["ReviewFinding"]] = relationship(
        "ReviewFinding",
        back_populates="project",
        cascade="all, delete-orphan",
        lazy="select",
        order_by="ReviewFinding.created_at",
    )
    costs: Mapped[list["ProjectCost"]] = relationship(
        "ProjectCost",
        back_populates="project",
        cascade="all, delete-orphan",
        lazy="select",
    )

    # ─── Properties ──────────────────────────────────────────────────────────
    @property
    def is_terminal(self) -> bool:
        """True if project has reached a final state."""
        return self.status in (ProjectStatus.COMPLETE, ProjectStatus.FAILED, ProjectStatus.CANCELLED, ProjectStatus.NEEDS_REVIEW)

    @property
    def duration_seconds(self) -> float | None:
        """Total wall-clock time from creation to completion."""
        if self.completed_at and self.created_at:
            return (self.completed_at - self.created_at).total_seconds()
        return None
