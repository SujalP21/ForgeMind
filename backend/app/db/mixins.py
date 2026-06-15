"""
SQLAlchemy ORM mixins — reusable column sets for all models.

Mixins:
    UUIDMixin       — UUID primary key with gen_random_uuid()
    TimestampMixin  — created_at / updated_at with server-side defaults
    SoftDeleteMixin — deleted_at for soft-delete support
    AuditMixin      — UUIDMixin + TimestampMixin combined (most common)
"""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql import func


class UUIDMixin:
    """
    UUID primary key — uses PostgreSQL gen_random_uuid() as server default.
    Falls back to uuid.uuid4() on the Python side for in-memory object creation.
    """

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
        index=True,
    )


class TimestampMixin:
    """
    Audit timestamps — both created_at and updated_at are set by PostgreSQL.
    updated_at is automatically refreshed on every UPDATE via server_onupdate.
    """

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class SoftDeleteMixin:
    """
    Soft-delete support — sets deleted_at instead of issuing DELETE.
    Records are excluded from normal queries via the is_deleted property.

    Usage in queries:
        .where(Model.deleted_at.is_(None))
    """

    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        default=None,
        index=True,
    )

    @property
    def is_deleted(self) -> bool:
        return self.deleted_at is not None

    def soft_delete(self) -> None:
        """Mark record as deleted without removing it from the database."""
        from datetime import datetime, timezone
        self.deleted_at = datetime.now(tz=timezone.utc)


class AuditMixin(UUIDMixin, TimestampMixin):
    """
    Convenience mixin combining UUID PK + audit timestamps.
    Used by: User, Project, Task, AgentDefinition, ReviewFinding, ProjectCost
    """
    pass
