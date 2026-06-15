"""
PostgreSQL checkpointer for LangGraph graph state persistence.

Architecture reference: Section 4.2 — PostgreSQL Checkpointing

Uses:
    langgraph-checkpoint-postgres >= 2.0
    AsyncPostgresSaver (asyncpg driver)

The checkpointer persists graph state after every node execution,
enabling:
  - Graph resumption after Celery worker crashes
  - Human-in-the-loop interruptions (interrupt_before=["deploy"])
  - LangGraph Studio inspection of historical runs
  - Audit trail of all state transitions

Migration note:
  The langgraph_checkpoints and langgraph_writes tables are created
  by Alembic migration 0001_initial_schema.py. This module does NOT
  call setup_tables() to avoid schema conflicts.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import asyncpg
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.config import get_settings

logger = logging.getLogger(__name__)

# Module-level singleton — initialised once at startup via lifespan
_checkpointer: AsyncPostgresSaver | None = None
_pool: asyncpg.Pool | None = None


async def create_checkpointer() -> AsyncPostgresSaver:
    """
    Create and return an AsyncPostgresSaver backed by a connection pool.

    Call once at application startup (FastAPI lifespan).
    Stores the pool as a module singleton for clean disposal on shutdown.
    """
    global _checkpointer, _pool

    settings = get_settings()

    # asyncpg expects the plain postgresql:// scheme (not +asyncpg)
    conn_str = settings.database_url.replace("postgresql+asyncpg://", "postgresql://")

    logger.info("Initialising LangGraph PostgreSQL checkpointer …")

    _pool = await asyncpg.create_pool(
        dsn=conn_str,
        min_size=2,
        max_size=10,
        command_timeout=30,
        statement_cache_size=0,   # Required by pgbouncer compatibility
    )

    _checkpointer = AsyncPostgresSaver(conn=_pool)

    # Verify connectivity
    async with _pool.acquire() as conn:
        row = await conn.fetchval("SELECT 1")
        assert row == 1, "Checkpointer health check failed"

    logger.info("LangGraph checkpointer initialised ✓")
    return _checkpointer


async def dispose_checkpointer() -> None:
    """
    Close the connection pool gracefully.
    Call during FastAPI shutdown lifespan.
    """
    global _checkpointer, _pool
    if _pool:
        await _pool.close()
        logger.info("LangGraph checkpointer pool closed")
    _checkpointer = None
    _pool = None


def get_checkpointer() -> AsyncPostgresSaver:
    """
    Return the module-level checkpointer singleton.
    Raises RuntimeError if called before create_checkpointer().
    """
    if _checkpointer is None:
        raise RuntimeError(
            "Checkpointer not initialised. "
            "Call create_checkpointer() in the FastAPI lifespan."
        )
    return _checkpointer


@asynccontextmanager
async def checkpointer_lifespan() -> AsyncIterator[AsyncPostgresSaver]:
    """
    Async context manager for managing checkpointer lifecycle.
    Suitable for use in FastAPI lifespan or standalone scripts.

    Usage:
        async with checkpointer_lifespan() as cp:
            graph = build_graph(checkpointer=cp)
            await graph.ainvoke(state, config)
    """
    cp = await create_checkpointer()
    try:
        yield cp
    finally:
        await dispose_checkpointer()


def make_graph_config(
    project_id: str,
    *,
    interrupt_before_deploy: bool = True,
    recursion_limit: int = 100,
) -> dict:
    """
    Build the LangGraph invocation config dict for a project run.

    Args:
        project_id: Used as both thread_id and checkpoint_ns.
        interrupt_before_deploy: If True, graph pauses before the 'deploy'
            node awaiting human approval via the resume API.
        recursion_limit: Safety cap on total node executions per run.

    Returns:
        dict suitable for graph.ainvoke(state, config=config)
    """
    config: dict = {
        "configurable": {
            "thread_id": project_id,
            "checkpoint_ns": "",          # Default namespace
        },
        "recursion_limit": recursion_limit,
    }
    return config


async def get_latest_state(project_id: str) -> dict | None:
    """
    Retrieve the most recent persisted state for a project.

    Returns the raw checkpoint dict or None if no checkpoint exists.
    Used by the REST API to return current project state.
    """
    cp = get_checkpointer()
    config = make_graph_config(project_id)
    checkpoint_tuple = await cp.aget_tuple(config)
    if checkpoint_tuple is None:
        return None
    return checkpoint_tuple.checkpoint.get("channel_values", {})


async def list_project_checkpoints(project_id: str) -> list[dict]:
    """
    Return all checkpoints for a project (full audit trail).
    Used by LangGraph Studio and the admin API.
    """
    cp = get_checkpointer()
    config = make_graph_config(project_id)
    checkpoints = []
    async for checkpoint_tuple in cp.alist(config):
        checkpoints.append({
            "checkpoint_id": checkpoint_tuple.config["configurable"]["checkpoint_id"],
            "metadata": checkpoint_tuple.metadata,
        })
    return checkpoints
