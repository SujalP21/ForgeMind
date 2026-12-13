"""
Project API routes.

Provides endpoints for creating projects, listing them, fetching details,
and interacting with the LangGraph orchestrator (approval/rejection).
"""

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
from app.services.workflow_worker import enqueue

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
        llm_provider=payload.llm_provider,
        llm_model=payload.llm_model,
        routing_mode=payload.routing_mode,
    )
    db.add(project)
    await db.flush()
    await db.refresh(project)

    await enqueue(db, project.id)
    return project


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
    total = await repo.count(user_id=user_uuid, status=status_filter)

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

    if project.status not in (ProjectStatus.WAITING_FOR_DEPLOY_APPROVAL, ProjectStatus.COMMITTING):
        raise HTTPException(
            status_code=400,
            detail="Project is not in a state that allows approval",
        )

    await queue_decision(db, project, "deploy", payload.approved)
    return project


# ─── LLM Selection & Approval ────────────────────────────────────────────────

from app.schemas.project import LLMApprovalRequest, LLMSelectionResponse


@router.get(
    "/{project_id}/llm-selection",
    response_model=LLMSelectionResponse,
    summary="Get current LLM selection for a project",
)
async def get_llm_selection(
    project_id: uuid.UUID,
    current_user: CurrentUserDep,
    db: DbDep,
) -> dict:
    """
    Return the current LLM configuration, preflight result, and status
    for a project. Used by the frontend to display model selection state.
    """
    repo = ProjectRepository(db)
    project = await repo.get(project_id)

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if str(project.user_id) != current_user["sub"]:
        raise HTTPException(status_code=403, detail="Not authorized")

    # Determine selection status
    if project.status == ProjectStatus.WAITING_FOR_LLM_APPROVAL:
        selection_status = "waiting_approval"
    elif project.status == ProjectStatus.CANCELLED:
        selection_status = "cancelled"
    else:
        selection_status = "available"

    return {
        "project_id": str(project.id),
        "routing_mode": project.routing_mode or "auto",
        "requested_model": project.llm_model,
        "requested_provider": project.llm_provider,
        "active_model": project.llm_model,
        "preflight_result": project.llm_preflight_result,
        "status": selection_status,
    }


@router.post(
    "/{project_id}/llm-approval",
    response_model=ProjectResponse,
    summary="Approve or reject LLM alternative",
)
async def approve_llm_alternative(
    project_id: uuid.UUID,
    payload: LLMApprovalRequest,
    current_user: CurrentUserDep,
    db: DbDep,
) -> Project:
    """
    Approve or reject an LLM alternative for a project paused in
    WAITING_FOR_LLM_APPROVAL state.

    When approved:
    - The selected_alternative becomes the new explicit project model
    - routing_mode stays USER_SELECTED
    - The orchestrator graph resumes

    When rejected:
    - Project transitions to CANCELLED (not FAILED)
    - The Debug Agent is NEVER invoked
    """
    repo = ProjectRepository(db)
    project = await repo.get(project_id)

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if str(project.user_id) != current_user["sub"]:
        raise HTTPException(status_code=403, detail="Not authorized")

    if project.status != ProjectStatus.WAITING_FOR_LLM_APPROVAL:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Project is in state '{ProjectStatus(project.status).value}', not "
                f"WAITING_FOR_LLM_APPROVAL. Cannot approve/reject LLM alternative."
            ),
        )

    if payload.approved and not payload.selected_alternative:
        raise HTTPException(
            status_code=400,
            detail="selected_alternative is required when approving",
        )

    alternatives = (project.llm_preflight_result or {}).get("alternatives", [])
    if payload.approved and payload.selected_alternative not in {a["canonical_id"] for a in alternatives}:
        raise HTTPException(status_code=422, detail="Select an offered alternative")
    await queue_decision(db, project, "llm", payload.approved, payload.selected_alternative)
    return project


async def queue_decision(db, project, kind, approved, alternative=None):
    from app.orchestrator.graph import get_graph
    from app.orchestrator.checkpoint import make_graph_config

    gate = "deploy" if kind == "deploy" else "llm_approval_gate"
    snapshot = await get_graph().aget_state(make_graph_config(str(project.id)))
    if gate not in snapshot.next:
        raise HTTPException(status_code=409, detail="Project is no longer at this approval")
    action = ("approve_" if approved else "reject_") + kind
    checkpoint_id = snapshot.config["configurable"]["checkpoint_id"]
    if not await enqueue(db, project.id, action, alternative, checkpoint_id):
        raise HTTPException(status_code=409, detail="Project is processing another command")
