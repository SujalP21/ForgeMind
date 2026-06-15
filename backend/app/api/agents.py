"""
Agent configuration and registry API routes.

Provides endpoints for discovering agents, checking capabilities,
and updating system prompts / model routing.

All endpoints require authentication. The PATCH endpoint should
additionally require admin privileges in production.
"""

import uuid

from fastapi import APIRouter, HTTPException

from app.models.agent import AgentDefinition
from app.dependencies import DbDep, CurrentUserDep, AgentRegistryDep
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
    # TODO: add admin role gate — currently any authenticated user can mutate agents
) -> AgentDefinition:
    """
    Update agent configuration (prompt, model, concurrency, etc).
    Note: updating the system_prompt automatically increments the prompt_version.

    Routes through the AgentRegistryService so any caching or side-effects
    in the service layer are correctly applied.
    """
    # Fetch the current agent to check existence and compare values
    agent = await registry.get_agent_by_id(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    update_data = payload.model_dump(exclude_unset=True)
    if not update_data:
        return agent  # Nothing to update

    # If system_prompt changed, use the service's prompt versioning method
    if "system_prompt" in update_data and update_data["system_prompt"] != agent.system_prompt:
        updated = await registry.update_agent_prompt(agent_id, update_data.pop("system_prompt"))
        if not updated:
            raise HTTPException(status_code=500, detail="Failed to update agent prompt")
        agent = updated

    # If model routing changed, use the service method
    if "model_preference" in update_data or "model_fallback" in update_data:
        primary = update_data.pop("model_preference", agent.model_preference or "")
        fallback = update_data.pop("model_fallback", agent.model_fallback or "")
        updated = await registry.update_model_routing(agent_id, primary, fallback)
        if updated:
            agent = updated

    # For remaining fields (max_concurrency, is_active, is_council_member, capabilities),
    # update via the underlying repository through the registry's session.
    if update_data:
        updated = await registry._repo.update(agent_id, **update_data)
        if updated:
            agent = updated

    return agent
