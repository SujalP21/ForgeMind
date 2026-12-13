"""
AgentDefinition model — registry of all 13 agents and their configuration.
Table: agent_definitions
"""

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import ARRAY, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.db.session import Base
from app.db.mixins import AuditMixin
from app.db.enums import AgentRole, AgentTier

if TYPE_CHECKING:
    from app.models.task import Task


class AgentDefinition(AuditMixin, Base):
    """
    Registry entry for an agent — stores identity, capabilities, model routing,
    and system prompt versioning.

    Supports:
    - Dynamic discovery: agents found by capabilities matching task_type
    - Prompt versioning: A/B testing without code deployment
    - Council membership: is_council_member flag for Review Council agents
    - Tiered hierarchy: tier (1=Planning → 5=Monitoring)
    """

    __tablename__ = "agent_definitions"
    __table_args__ = (
        UniqueConstraint("name", name="uq_agent_definitions_name"),
        Index("idx_agents_role",            "role"),
        Index("idx_agents_tier",            "tier"),
        Index("idx_agents_is_active",       "is_active"),
        Index("idx_agents_is_council",      "is_council_member"),
        CheckConstraint("max_concurrency > 0", name="ck_agents_concurrency_positive"),
        CheckConstraint("prompt_version   > 0", name="ck_agents_prompt_version_positive"),
        CheckConstraint("tier BETWEEN 1 AND 5", name="ck_agents_tier_range"),
        {"comment": "Registry of all 13 agents with configuration and model routing"},
    )

    # ─── Identity ────────────────────────────────────────────────────────────
    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment="Unique agent identifier (e.g. 'spec', 'architect', 'frontend')",
    )
    role: Mapped[AgentRole] = mapped_column(
        String(60),
        nullable=False,
        comment="Functional role category",
    )
    tier: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=AgentTier.CODE_GEN.value,
        server_default=str(AgentTier.CODE_GEN.value),
        comment="Tier 1=Planning, 2=CodeGen, 3=Review, 4=Delivery, 5=Monitoring",
    )

    # ─── Capabilities ─────────────────────────────────────────────────────────
    capabilities: Mapped[list[str]] = mapped_column(
        ARRAY(String),
        nullable=False,
        default=list,
        server_default="{}",
        comment="Task types this agent is capable of handling",
    )

    # ─── Prompting ────────────────────────────────────────────────────────────
    system_prompt: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="Full system-level prompt injected on every invocation",
    )
    prompt_version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
        server_default="1",
        comment="Incremented on each prompt update — supports A/B testing",
    )

    # ─── Model Routing (legacy — deprecated) ────────────────────────────────
    # These columns are preserved for backward compatibility.
    # New routing uses required_capabilities + routing_mode + preferred_tier.
    model_preference: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
        comment="DEPRECATED: Primary LLM model for this agent",
    )
    model_fallback: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
        comment="DEPRECATED: Fallback model if primary is unavailable",
    )

    # ─── Capability-Based Routing (new architecture) ─────────────────────────
    required_capabilities: Mapped[list[str] | None] = mapped_column(
        ARRAY(String(50)),
        nullable=True,
        default=list,
        server_default="{}",
        comment="Required LLM capabilities for this agent (e.g. chat, structured_output)",
    )
    routing_mode: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        default="auto",
        server_default="auto",
        comment="Routing mode: auto, user_selected, capability_based",
    )
    preferred_tier: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        comment="Optional tier preference: flagship, standard, fast",
    )

    # ─── Concurrency ─────────────────────────────────────────────────────────
    max_concurrency: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=3,
        server_default="3",
        comment="Max parallel invocations of this agent across all projects",
    )

    # ─── Flags ───────────────────────────────────────────────────────────────
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default="true",
        comment="Disabled agents are excluded from task routing",
    )
    is_council_member: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default="false",
        comment="True for Reviewer, QA, Security, DevOps agents in Review Council",
    )

    # ─── Relationships ────────────────────────────────────────────────────────
    tasks: Mapped[list["Task"]] = relationship(
        "Task",
        back_populates="agent",
        lazy="select",
    )
