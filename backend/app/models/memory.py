"""
CodeMemory model — pgvector-backed long-term semantic memory.
Table: code_memories

Architecture reference: Section 9 — Memory System Design

Memory Types (MemoryType enum):
    spec_template        — Reusable spec structures
    architecture_pattern — Common architectural decisions
    code_pattern         — Reusable code snippets
    bug_fix              — Known bug-fix solutions
    review_finding       — Historical review insights
    deploy_config        — Working deployment configurations
    post_deploy_issue    — Known production issues and fixes

Vector embedding: 1536-dim (text-embedding-3-small)
Similarity search: cosine distance via pgvector <=> operator
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector

from app.db.session import Base
from app.db.mixins import UUIDMixin
from app.db.enums import MemoryType

# Embedding dimension — text-embedding-3-small
EMBEDDING_DIM = 1536


class CodeMemory(UUIDMixin, Base):
    """
    Long-term semantic memory entry backed by pgvector.

    Each row stores:
    - The original text content
    - A 1536-dim embedding vector for cosine-similarity retrieval
    - Metadata for filtering (project, agent, type, validity window)
    - Access tracking for LRU-style consolidation

    Retrieval:
        SELECT *, embedding <=> :query_vec AS distance
        FROM code_memories
        WHERE memory_type = :type
          AND (valid_until IS NULL OR valid_until > NOW())
        ORDER BY distance
        LIMIT :k;
    """

    __tablename__ = "code_memories"
    __table_args__ = (
        # Exact-match filter indexes (applied before vector search)
        Index("idx_memories_type",        "memory_type"),
        Index("idx_memories_project_id",  "project_id"),
        Index("idx_memories_agent_id",    "agent_id"),
        Index("idx_memories_valid_until", "valid_until"),
        Index("idx_memories_access",      "access_count"),
        CheckConstraint("access_count >= 0", name="ck_memories_access_count_positive"),
        {"comment": "pgvector semantic memory — 1536-dim embeddings for cross-project learning"},
    )

    # ─── Scope ───────────────────────────────────────────────────────────────
    project_id: Mapped[uuid.UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        # Intentionally no FK constraint: memories outlive projects.
        # Orphan cleanup is handled by the consolidation job, not CASCADE.
        nullable=True,
        index=True,
        comment="Source project (NULL = cross-project global memory)",
    )
    agent_id: Mapped[uuid.UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        # No FK: agent definitions can be renamed/replaced; memories must persist.
        nullable=True,
        index=True,
        comment="Originating agent definition (NULL = system-level)",
    )

    # ─── Classification ───────────────────────────────────────────────────────
    memory_type: Mapped[MemoryType] = mapped_column(
        String(50),
        nullable=False,
        comment="Category for filtering during semantic retrieval",
    )

    # ─── Content ─────────────────────────────────────────────────────────────
    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="Raw text content that was embedded",
    )
    metadata_: Mapped[dict] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
        server_default="{}",
        comment="Arbitrary key-value metadata for filtering and context",
    )

    # ─── Vector Embedding ─────────────────────────────────────────────────────
    embedding: Mapped[Any] = mapped_column(
        Vector(EMBEDDING_DIM),
        nullable=False,
        comment=f"text-embedding-3-small {EMBEDDING_DIM}-dim vector",
    )

    # ─── Validity Window ─────────────────────────────────────────────────────
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    valid_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Expiry timestamp — NULL means no expiry",
    )

    # ─── Access Tracking ─────────────────────────────────────────────────────
    access_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
        comment="Number of times this memory was retrieved",
    )
    last_accessed: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Last retrieval timestamp — used for LRU consolidation",
    )

    # ─── Properties ──────────────────────────────────────────────────────────
    @property
    def is_expired(self) -> bool:
        if self.valid_until is None:
            return False
        from datetime import timezone
        return self.valid_until < datetime.now(tz=timezone.utc)

    def check_stale(
        self, max_days_unused: int = 90, min_access: int = 3
    ) -> bool:
        """
        Returns True if this memory is a candidate for pruning.

        Cannot be a @property because it takes parameters.
        Called by MemoryRepository.prune_stale().
        """
        if self.access_count >= min_access:
            return False
        if self.last_accessed is None:
            return True
        from datetime import timedelta, timezone
        cutoff = datetime.now(tz=timezone.utc) - timedelta(days=max_days_unused)
        return self.last_accessed < cutoff
