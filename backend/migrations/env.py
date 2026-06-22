"""
Alembic async migration environment.
Reads DATABASE_URL from app.config so it never diverges from the app.
"""

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import create_async_engine

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.config import get_settings

# ─── Alembic config ────────────────────────────────────────────────────────────
config = context.config
settings = get_settings()

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# ─── Import ALL models so Base.metadata is fully populated ───────────────────
from app.db.session import Base  # noqa: E402
from app.models import (  # noqa: F401, E402
    User,
    AgentDefinition,
    Project,
    Task,
    ReviewFinding,
    ProjectCost,
    CodeMemory,
)

target_metadata = Base.metadata


# ─── Offline (generates SQL without DB connection) ────────────────────────────
def run_migrations_offline() -> None:
    """Emit migration SQL to stdout — useful for DBA review."""
    context.configure(
        url=settings.database_url_sync,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


# ─── Online (applies migrations to live database) ─────────────────────────────
def do_run_migrations(connection) -> None:  # type: ignore[no-untyped-def]
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
        include_schemas=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Create an async engine and run migrations within a connection context."""
    connectable = create_async_engine(
        settings.database_url,
        poolclass=pool.NullPool,  # Don't keep connections open during migration
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


# ─── Entry point ──────────────────────────────────────────────────────────────
if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
