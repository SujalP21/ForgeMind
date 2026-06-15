"""
Async SQLAlchemy engine, session factory, and base declarative model.
Production-ready configuration with connection pooling and health checks.
"""

from collections.abc import AsyncGenerator
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool

from app.config import get_settings

settings = get_settings()


# ─── Engine ───────────────────────────────────────────────────────────────────

def _get_engine_kwargs() -> dict[str, Any]:
    """Build engine kwargs depending on environment."""
    base: dict[str, Any] = {
        "echo": settings.app_debug,
        "echo_pool": False,
        "future": True,
    }
    if settings.app_env == "testing":
        # Use NullPool for pytest (avoids shared connections across tests)
        base["poolclass"] = NullPool
    else:
        base.update(
            pool_size=20,
            max_overflow=10,
            pool_timeout=30,
            pool_recycle=3600,       # Recycle connections after 1 hour
            pool_pre_ping=True,      # Verify connection is alive before use
        )
    return base


engine = create_async_engine(
    settings.database_url,
    **_get_engine_kwargs(),
)

# ─── Session Factory ──────────────────────────────────────────────────────────

async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,       # Explicit flushes only (safer for long transactions)
    autocommit=False,
)


# ─── Declarative Base ─────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    """
    Shared declarative base for all SQLAlchemy ORM models.

    Provides:
    - type_annotation_map for pgvector support
    - __repr__ for debugging
    """

    def __repr__(self) -> str:
        cols = ", ".join(
            f"{col}={getattr(self, col, '?')!r}"
            for col in self.__table__.columns.keys()[:3]  # type: ignore[attr-defined]
        )
        return f"<{self.__class__.__name__}({cols})>"


# ─── FastAPI Dependency ────────────────────────────────────────────────────────

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency — yields a transactional async database session.

    Usage:
        @router.get("/")
        async def handler(db: AsyncSession = Depends(get_db)):
            ...
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# ─── Raw Connection Helper ─────────────────────────────────────────────────────

async def get_connection() -> AsyncGenerator[AsyncConnection, None]:
    """
    Yield a raw async connection — used by Alembic migrations and pgvector setup.
    """
    async with engine.begin() as conn:
        yield conn


# ─── Database Initialisation ──────────────────────────────────────────────────

async def init_db() -> None:
    """
    Run on application startup.
    - Enables pgvector extension
    - Creates all tables (dev/test only — prod uses Alembic)
    """
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
        if settings.app_env in ("development", "testing"):
            # Import all models so Base.metadata is populated
            from app.models import (  # noqa: F401
                User, Project, Task, AgentDefinition,
                CodeMemory, ProjectCost, ReviewFinding,
            )
            await conn.run_sync(Base.metadata.create_all)


async def dispose_db() -> None:
    """Dispose engine connection pool — run on application shutdown."""
    await engine.dispose()
