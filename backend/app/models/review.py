"""
ReviewFinding model — stores structured findings from all 4 Review Council agents.
Table: review_findings
"""

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import ARRAY, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.db.session import Base
from app.db.mixins import UUIDMixin
from app.db.enums import FindingSeverity, FindingCategory

if TYPE_CHECKING:
    from app.models.project import Project
    from app.models.task import Task


class ReviewFinding(UUIDMixin, Base):
    """
    A single finding from a Review Council agent.

    Severity drives the consensus score:
        critical  → 10 pts × agent_authority
        high      →  5 pts × agent_authority
        medium    →  2 pts × agent_authority
        low       →  1 pt  × agent_authority

    If total score > CONSENSUS_REJECT_THRESHOLD (default 20) → REJECT.
    """

    __tablename__ = "review_findings"
    __table_args__ = (
        Index("idx_findings_project_id",       "project_id"),
        Index("idx_findings_project_cycle",    "project_id", "cycle"),
        Index("idx_findings_severity",         "severity"),
        Index("idx_findings_agent_name",       "agent_name"),
        Index("idx_findings_task_id",          "task_id"),
        {"comment": "Review Council findings — drives consensus scoring and revision routing"},
    )

    # ─── Scope ───────────────────────────────────────────────────────────────
    project_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        comment="Owning project",
    )
    task_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("tasks.id", ondelete="CASCADE"),
        nullable=False,
        comment="Review task that produced this finding",
    )

    # ─── Attribution ─────────────────────────────────────────────────────────
    agent_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment="Agent that raised this finding (reviewer, qa, security, devops)",
    )
    cycle: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        comment="Review cycle number (1-indexed, max 3 by default)",
    )

    # ─── Classification ───────────────────────────────────────────────────────
    severity: Mapped[FindingSeverity] = mapped_column(
        String(20),
        nullable=False,
        comment="critical | high | medium | low | info",
    )
    category: Mapped[FindingCategory | None] = mapped_column(
        String(50),
        nullable=True,
        comment="Finding category for grouping and filtering",
    )

    # ─── Location ────────────────────────────────────────────────────────────
    file_path: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Relative path to the affected file",
    )
    line_range: Mapped[list[int] | None] = mapped_column(
        ARRAY(Integer),
        nullable=True,
        comment="[start_line, end_line] within the affected file",
    )

    # ─── Description ─────────────────────────────────────────────────────────
    description: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="Human-readable description of the finding",
    )
    suggested_fix: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Concrete fix suggestion from the agent",
    )
    target_agent: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        comment="Which agent should fix this: 'frontend' | 'backend' | 'both'",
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
        back_populates="review_findings",
        lazy="select",
    )
    task: Mapped["Task"] = relationship(
        "Task",
        back_populates="review_findings",
        lazy="select",
    )

    # ─── Properties ──────────────────────────────────────────────────────────
    @property
    def weighted_score(self) -> float:
        """Severity score × agent authority weight for consensus engine."""
        severity_weights = {
            FindingSeverity.CRITICAL: 10,
            FindingSeverity.HIGH:      5,
            FindingSeverity.MEDIUM:    2,
            FindingSeverity.LOW:       1,
            FindingSeverity.INFO:      0,
        }
        agent_authority = {
            "reviewer": 1.0,
            "qa":       1.0,
            "security": 1.2,
            "devops":   1.1,
        }
        weight = severity_weights.get(self.severity, 1)
        authority = agent_authority.get(self.agent_name, 1.0)
        return weight * authority
