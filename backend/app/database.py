"""
database.py — backward-compatibility shim.

All real database logic lives in app/db/.
This module re-exports the public API so existing imports don't break.
"""

from app.db.session import (  # noqa: F401
    Base,
    engine,
    async_session_factory,
    get_db,
    get_connection,
    init_db,
    dispose_db,
)
from app.db.mixins import UUIDMixin, TimestampMixin, SoftDeleteMixin, AuditMixin  # noqa: F401

__all__ = [
    "Base",
    "engine",
    "async_session_factory",
    "get_db",
    "get_connection",
    "init_db",
    "dispose_db",
    "UUIDMixin",
    "TimestampMixin",
    "SoftDeleteMixin",
    "AuditMixin",
]
