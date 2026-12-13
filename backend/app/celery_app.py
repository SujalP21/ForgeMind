"""Compatibility task for enqueueing an existing submitted project."""

from celery import Celery
from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "forgemind",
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
    import asyncio
    import uuid
    from app.db.session import async_session_factory, dispose_db
    from app.db.enums import ProjectStatus
    from app.models.project import Project
    from app.services.workflow_worker import enqueue

    async def submit():
        try:
            async with async_session_factory.begin() as db:
                project = await db.get(Project, uuid.UUID(project_id))
                if project is None or project.status != ProjectStatus.SUBMITTED or str(project.user_id) != user_id:
                    return {"queued": False}
                return {"queued": await enqueue(db, project.id)}
        finally:
            await dispose_db()

    return asyncio.run(submit())
