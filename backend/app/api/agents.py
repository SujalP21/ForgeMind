"""
Agent configuration and registry API routes.

Provides endpoints for discovering agents, checking capabilities,
and updating system prompts / model routing.

All endpoints require authentication. Updating shared settings requires an administrator.
"""

import uuid

from fastapi import APIRouter, HTTPException

from app.models.agent import AgentDefinition
from app.dependencies import CurrentUserDep, AgentRegistryDep
from app.schemas.agent import AgentResponse, AgentUpdate

router = APIRouter()


@router.get(
    "",
    response_model=list[AgentResponse],
    summary="List all agents",
)
async def list_agents(
    registry: AgentRegistryDep,
    current_user: CurrentUserDep,
) -> list[AgentDefinition]:
    """
    List all active agents configured in the registry.
    Agents are ordered by tier (Planning → CodeGen → Review → Delivery).
    """
    agents = await registry.list_all_active()
    return list(agents)


@router.get(
    "/council",
    response_model=list[AgentResponse],
    summary="List Review Council agents",
)
async def list_council_members(
    registry: AgentRegistryDep,
    current_user: CurrentUserDep,
) -> list[AgentDefinition]:
    """
    List all active agents that are members of the Review Council.
    """
    agents = await registry.get_council_members()
    return list(agents)


@router.get(
    "/{agent_id}",
    response_model=AgentResponse,
    summary="Get agent details",
)
async def get_agent(
    agent_id: uuid.UUID,
    registry: AgentRegistryDep,
    current_user: CurrentUserDep,
) -> AgentDefinition:
    """
    Get detailed configuration for a specific agent.
    """
    agent = await registry.get_agent_by_id(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    return agent


@router.patch(
    "/{agent_id}",
    response_model=AgentResponse,
    summary="Update agent configuration",
)
async def update_agent(
    agent_id: uuid.UUID,
    payload: AgentUpdate,
    registry: AgentRegistryDep,
    current_user: CurrentUserDep,
) -> AgentDefinition:
    """
    Update agent configuration (prompt, model, concurrency, etc).
    Note: updating the system_prompt automatically increments the prompt_version.

    Routes through the AgentRegistryService so any caching or side-effects
    in the service layer are correctly applied.
    """
    from app.config import get_settings
    if uuid.UUID(current_user["sub"]) not in get_settings().admin_user_ids:
        raise HTTPException(status_code=403, detail="Administrator access required")

    changes = payload.model_dump(exclude_unset=True)
    agent = await registry.update_configuration(agent_id, changes)
    if agent is None:
        raise HTTPException(status_code=404, detail="Agent not found")
    return agent
