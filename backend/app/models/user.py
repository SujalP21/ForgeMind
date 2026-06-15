"""
User model — authentication, encrypted token storage.
Table: users
"""

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func
from sqlalchemy import DateTime

from app.db.session import Base
from app.db.mixins import AuditMixin

if TYPE_CHECKING:
    from app.models.project import Project


class User(AuditMixin, Base):
    """
    Platform user — stores credentials and encrypted provider tokens.

    Columns:
        id                    UUID PK (gen_random_uuid)
        email                 Unique email address
        password_hash         bcrypt hash of password
        github_token_encrypted  Fernet-encrypted GitHub PAT (nullable)
        vercel_token_encrypted  Fernet-encrypted Vercel token (nullable)
        is_active             Soft-disable without deletion
        created_at / updated_at  Audit timestamps
    """

    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("email", name="uq_users_email"),
        {"comment": "Platform users with encrypted provider token storage"},
    )

    # ─── Identity ────────────────────────────────────────────────────────────
    email: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="Unique email address for authentication",
    )
    password_hash: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        comment="bcrypt hash of the user's password",
    )

    # ─── Provider Tokens (Fernet-encrypted at rest) ───────────────────────────
    github_token_encrypted: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Fernet-encrypted GitHub Personal Access Token",
    )
    vercel_token_encrypted: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Fernet-encrypted Vercel deployment token",
    )

    # ─── Flags ───────────────────────────────────────────────────────────────
    is_active: Mapped[bool] = mapped_column(
        default=True,
        server_default="true",
        nullable=False,
        index=True,
    )

    # ─── Relationships ────────────────────────────────────────────────────────
    projects: Mapped[list["Project"]] = relationship(
        "Project",
        back_populates="user",
        cascade="all, delete-orphan",
        lazy="select",
    )

    # ─── Properties ──────────────────────────────────────────────────────────
    @property
    def has_github_token(self) -> bool:
        return self.github_token_encrypted is not None

    @property
    def has_vercel_token(self) -> bool:
        return self.vercel_token_encrypted is not None
