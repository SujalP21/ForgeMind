"""
Project API routes.

Provides endpoints for creating projects, listing them, fetching details,
and interacting with the LangGraph orchestrator (approval/rejection).
"""

import asyncio
import logging
import uuid

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from app.db.repositories.project import ProjectRepository
from app.models.project import Project
from app.db.enums import ProjectStatus
from app.dependencies import DbDep, CurrentUserDep
from app.schemas.project import (
    ProjectCreate,
    ProjectResponse,
    ProjectWithTasksResponse,
)
from app.schemas.common import PaginatedResponse
from app.orchestrator.graph import run_project, resume_project

logger = logging.getLogger(__name__)

router = APIRouter()


class ApprovalRequest(BaseModel):
    """Schema for approving or rejecting a deployment."""
    approved: bool


@router.post(
    "",
    response_model=ProjectResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new project",
)
async def create_project(
    payload: ProjectCreate,
    current_user: CurrentUserDep,
    db: DbDep,
) -> Project:
    """
    Create a new project from a natural language prompt and start the
    LangGraph orchestrator workflow in the background.
    """
    # 1. Create the project record in the DB
    project = Project(
        user_id=uuid.UUID(current_user["sub"]),
        prompt=payload.prompt,
        status=ProjectStatus.SUBMITTED,
        current_phase="SUBMITTED",
    )
    db.add(project)
    await db.flush()
    await db.refresh(project)

    # 2. Launch the orchestrator as a fire-and-forget async task.
    #    We use asyncio.create_task instead of BackgroundTasks because:
    #    - BackgroundTasks run after response send, inside the dependency
    #      cleanup phase — the DB session from get_db() is already closed.
    #    - run_project() is a long-running coroutine (minutes) that creates
    #      its own DB sessions internally; it must not depend on the
    #      request-scoped session.
    #    - asyncio.create_task runs on the same event loop but is fully
    #      decoupled from the request lifecycle.
    project_id_str = str(project.id)
    user_id_str = current_user["sub"]

    task = asyncio.create_task(
        run_project(
            project_id=project_id_str,
            user_id=user_id_str,
            user_prompt=payload.prompt,
            interrupt_before_deploy=True,
        ),
        name=f"orchestrator-{project_id_str[:8]}",
    )
    # Log uncaught exceptions from the fire-and-forget task
    task.add_done_callback(_log_task_exception)

    return project


def _log_task_exception(task: asyncio.Task) -> None:
    """Callback to log unhandled exceptions from fire-and-forget tasks."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc:
        logger.error(
            "Background orchestrator task %s failed: %s",
            task.get_name(),
            exc,
            exc_info=exc,
        )


@router.get(
    "",
    response_model=PaginatedResponse[ProjectResponse],
    summary="List projects",
)
async def list_projects(
    current_user: CurrentUserDep,
    db: DbDep,
    status_filter: ProjectStatus | None = None,
    page: int = 1,
    size: int = 20,
) -> dict:
    """
    List projects owned by the authenticated user.
    """
    repo = ProjectRepository(db)
    user_uuid = uuid.UUID(current_user["sub"])
    offset = (page - 1) * size

    projects = await repo.list_by_user(
        user_id=user_uuid,
        status=status_filter,
        offset=offset,
        limit=size,
    )

    # Real count query for accurate pagination
    total = await repo.count(user_id=user_uuid)

    return {
        "total": total,
        "page": page,
        "size": size,
        "items": projects,
    }


@router.get(
    "/{project_id}",
    response_model=ProjectWithTasksResponse,
    summary="Get project details",
)
async def get_project(
    project_id: uuid.UUID,
    current_user: CurrentUserDep,
    db: DbDep,
) -> Project:
    """
    Get full details of a project, including its tasks and artifacts.
    """
    repo = ProjectRepository(db)
    project = await repo.get_with_relations(project_id)

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    if str(project.user_id) != current_user["sub"]:
        raise HTTPException(status_code=403, detail="Not authorized to access this project")

    return project


@router.post(
    "/{project_id}/approval",
    response_model=ProjectResponse,
    summary="Approve or reject deployment",
)
async def approve_deployment(
    project_id: uuid.UUID,
    payload: ApprovalRequest,
    current_user: CurrentUserDep,
    db: DbDep,
) -> Project:
    """
    Approve or reject a project deployment that is paused waiting for human review.
    """
    repo = ProjectRepository(db)
    project = await repo.get(project_id)

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    if str(project.user_id) != current_user["sub"]:
        raise HTTPException(status_code=403, detail="Not authorized to access this project")

    if project.status not in (ProjectStatus.COMMITTING, ProjectStatus.DEPLOYING):
        raise HTTPException(
            status_code=400,
            detail="Project is not in a state that allows approval",
        )

    # Resume graph as a fire-and-forget async task (same rationale as create_project)
    task = asyncio.create_task(
        resume_project(
            project_id=str(project.id),
            approved=payload.approved,
        ),
        name=f"resume-{str(project.id)[:8]}",
    )
    task.add_done_callback(_log_task_exception)

    return project
