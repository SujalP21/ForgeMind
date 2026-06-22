"""
Celery application — async task queue for agent orchestration.

Orchestration Strategy (MVP)
============================
The primary orchestration path is **in-process** via ``asyncio.create_task()``
in the API route (``app.api.projects.create_project``).  This runs the
LangGraph graph on the FastAPI event loop, which is sufficient for
single-process deployments.

The Celery task ``orchestrate_project`` below provides a **secondary path**
for production deployments where orchestration must survive process restarts.
It bridges Celery's synchronous worker model to the async LangGraph graph
via ``asyncio.run()``.

To use Celery orchestration:
1. Start a Celery worker: ``celery -A app.celery_app worker -l info``
2. In ``app.api.projects.create_project``, replace the
   ``asyncio.create_task(run_project(...))`` call with
   ``orchestrate_project.delay(project_id, user_id, prompt)``
"""

from celery import Celery
from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "multi_agent_platform",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)


@celery_app.task(name="orchestrate_project", bind=True, max_retries=2)
def orchestrate_project(
    self,
    project_id: str,
    user_id: str,
    user_prompt: str,
) -> dict:
    """
    Celery task that invokes the LangGraph orchestration graph.

    This is the **production** orchestration entry point.  It runs the
    async ``run_project()`` coroutine inside a dedicated event loop via
    ``asyncio.run()``, which is safe in Celery's synchronous worker
    threads (prefork or solo pool).

    Args:
        project_id: UUID str of the project.
        user_id: UUID str of the project owner.
        user_prompt: Raw user requirement text.

    Returns:
        Final ProjectState dict (JSON-serialisable).

    Retries:
        Up to 2 retries with 30s exponential backoff on transient
        failures (DB connection, LLM timeout).  Permanent failures
        (validation, auth) do not retry.
    """
    import asyncio
    import logging

    logger = logging.getLogger(__name__)
    logger.info(
        "celery: starting orchestrate_project task for project=%s user=%s",
        project_id, user_id,
    )

    try:
        from app.orchestrator.graph import run_project

        final_state = asyncio.run(
            run_project(
                project_id=project_id,
                user_id=user_id,
                user_prompt=user_prompt,
                interrupt_before_deploy=True,
            )
        )

        logger.info(
            "celery: orchestrate_project completed for project=%s phase=%s",
            project_id, final_state.get("current_phase", "unknown"),
        )
        return final_state

    except Exception as exc:
        logger.exception(
            "celery: orchestrate_project failed for project=%s: %s",
            project_id, exc,
        )
        # Retry on transient errors (connection, timeout)
        # Do not retry on validation or permanent errors
        transient_errors = (
            ConnectionError,
            TimeoutError,
            OSError,
        )
        if isinstance(exc, transient_errors):
            raise self.retry(exc=exc, countdown=30 * (self.request.retries + 1))
        raise
