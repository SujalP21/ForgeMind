"""
Celery application — async task queue for agent orchestration.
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
def orchestrate_project(self, project_id: str) -> dict:
    """
    Celery task that invokes the LangGraph orchestration graph.
    Triggered when a new project is submitted via the API.
    """
    # TODO: Load project from database
    # TODO: Build initial ProjectState
    # TODO: Invoke build_graph().ainvoke(state)
    # TODO: Update project status in database
    # TODO: Broadcast completion via WebSocket
    raise NotImplementedError
