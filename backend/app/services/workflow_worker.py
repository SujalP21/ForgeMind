"""PostgreSQL-backed command queue. A row lock gives each project one executor."""
import asyncio
import logging

from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from uuid import UUID
from sqlalchemy.dialects.postgresql import insert

from app.db.enums import ProjectStatus
from app.db.repositories.project import ProjectRepository
from app.db.session import async_session_factory
from app.models.project import Project
from app.models.workflow_job import WorkflowJob
from app.orchestrator.checkpoint import make_graph_config
from app.orchestrator.graph import get_graph, run_project

logger = logging.getLogger(__name__)
GATES = {"deploy", "llm_approval_gate"}


async def enqueue(db: AsyncSession, project_id: UUID, action: str = "start",
                  alternative: str | None = None, checkpoint_id: str | None = None) -> bool:
    statement = insert(WorkflowJob).values(
        project_id=project_id, action=action, alternative=alternative, checkpoint_id=checkpoint_id,
    )
    result = await db.execute(statement.on_conflict_do_nothing().returning(WorkflowJob.project_id))
    return result.scalar_one_or_none() is not None


async def execute_job(job, project, graph):
    project_id = str(project.id)
    config = make_graph_config(project_id, recursion_limit=150)
    snapshot = await graph.aget_state(config)
    pending = set(snapshot.next)
    current_id = (snapshot.config or {}).get("configurable", {}).get("checkpoint_id")
    authorized = current_id == job.checkpoint_id
    if job.action == "start" and not snapshot.values:
        await run_project(project_id, str(project.user_id), project.prompt, llm_provider=project.llm_provider,
                          llm_model=project.llm_model, routing_mode=project.routing_mode or "auto")
    elif job.action.startswith("reject"):
        gate = "deploy" if job.action == "reject_deploy" else "llm_approval_gate"
        if gate in pending and authorized:
            phase = "FAILED" if gate == "deploy" else "CANCELLED"
            terminal = "fail_project" if gate == "deploy" else "cancel_project"
            await graph.aupdate_state(config, {"current_phase": phase, "error": "Rejected by project owner"}, as_node=terminal)
    elif job.action == "approve_llm" and "llm_approval_gate" in pending and authorized:
        await graph.aupdate_state(config, {"llm_approved_alternative": job.alternative}, as_node="preflight_llm")
        await graph.ainvoke(None, config)
    elif (job.action == "approve_llm" and "llm_approval_gate" in pending
          and (snapshot.parent_config or {}).get("configurable", {}).get("checkpoint_id") == job.checkpoint_id
          and snapshot.values.get("llm_approved_alternative") == job.alternative):
        # Recovery between recording the approved alternative and executing its gate.
        await graph.ainvoke(None, config)
    elif job.action == "approve_deploy" and "deploy" in pending and authorized:
        await graph.ainvoke(None, config)
    elif pending and not pending.intersection(GATES):
        # Recovery after process termination, from the last committed superstep.
        from app.db.repositories.task import TaskRepository
        from app.db.enums import TaskStatus
        async with async_session_factory.begin() as recovery:
            tasks = TaskRepository(recovery)
            for task in await tasks.list_for_project(project.id, status=TaskStatus.RUNNING):
                await tasks.fail(task.id, "Worker interrupted before checkpoint completion")
        await graph.ainvoke(None, config)
    return await graph.aget_state(config)


async def process_one() -> bool:
    async with async_session_factory.begin() as db:
        job = await db.scalar(select(WorkflowJob).order_by(WorkflowJob.created_at)
                              .limit(1).with_for_update(skip_locked=True))
        if job is None:
            return False
        project = await db.get(Project, job.project_id)
        repo = ProjectRepository(db)
        try:
            snapshot = await execute_job(job, project, get_graph())
            if job.action == "recover" and not snapshot.values:
                await repo.update(project.id, status=ProjectStatus.NEEDS_REVIEW, current_phase="NEEDS_REVIEW",
                                  error_message="No saved workflow checkpoint was available during migration")
            elif "deploy" in snapshot.next:
                await repo.transition(project.id, ProjectStatus.WAITING_FOR_DEPLOY_APPROVAL, "WAITING_FOR_DEPLOY_APPROVAL")
            elif job.action.startswith("reject") and not snapshot.next:
                phase = ProjectStatus(snapshot.values["current_phase"])
                await repo.transition(project.id, phase, phase.value)
        except OperationalError:
            raise  # Roll back the claim so a temporarily unavailable database can recover.
        except Exception as exc:
            logger.exception("Project %s workflow failed", project.id)
            await repo.mark_failed(project.id, str(exc))
        await db.delete(job)
        return True


async def work_forever():
    while True:
        try:
            if await process_one():
                continue
        except Exception:
            logger.exception("Could not process workflow queue")
        await asyncio.sleep(1)
