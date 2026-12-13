"""
Agent Registry Service — manages agent definitions, discovery, and health.

Architecture reference: Section 2.2 — Agent Registry

Provides:
- Agent CRUD and lifecycle management
- Capability-based agent discovery
- Review Council member management
- System prompt versioning (A/B testing)
- Default agent seeding on first startup
- Agent health tracking with heartbeat
- Runtime configuration retrieval for AgentRunner
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.enums import AgentRole, AgentTier
from app.db.repositories.agent import AgentRepository
from app.models.agent import AgentDefinition

logger = logging.getLogger(__name__)


# ─── Agent health tracking ───────────────────────────────────────────────────

@dataclass
class AgentHealth:
    """Runtime health status for a registered agent."""
    agent_name: str
    is_healthy: bool = True
    last_heartbeat: float = 0.0
    active_tasks: int = 0
    total_completed: int = 0
    total_failures: int = 0
    avg_duration_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "agent_name": self.agent_name,
            "is_healthy": self.is_healthy,
            "active_tasks": self.active_tasks,
            "total_completed": self.total_completed,
            "total_failures": self.total_failures,
            "avg_duration_ms": round(self.avg_duration_ms, 1),
        }


# Module-level health tracking (shared across requests)
_agent_health: dict[str, AgentHealth] = {}


# ═══════════════════════════════════════════════════════════════════════════════
# AGENT REGISTRY SERVICE
# ═══════════════════════════════════════════════════════════════════════════════

class AgentRegistryService:
    """
    Manages agent definitions, capabilities, model assignments, and health status.

    Used by:
    - AgentRunner: loads agent config (system prompt, model routing) before invocation
    - Orchestrator: discovers which agents can handle a task type
    - Review Council: gets council member list
    - Admin API: CRUD operations on agent definitions
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self._repo = AgentRepository(db)

    # ─── Registration ────────────────────────────────────────────────────────

    async def register_agent(self, agent: AgentDefinition) -> AgentDefinition:
        """Register a new agent definition."""
        existing = await self._repo.get_by_name(agent.name)
        if existing:
            logger.warning(
                "agent_registry: agent '%s' already exists (id=%s)",
                agent.name, existing.id,
            )
            return existing

        self.db.add(agent)
        await self.db.flush()
        logger.info("agent_registry: registered agent '%s' (id=%s)", agent.name, agent.id)
        return agent

    # ─── Lookup ──────────────────────────────────────────────────────────────

    async def get_agent_by_name(self, name: str) -> AgentDefinition | None:
        """Look up an active agent by its unique name."""
        return await self._repo.get_by_name(name)

    async def get_agent_by_id(self, agent_id: uuid.UUID) -> AgentDefinition | None:
        """Look up an agent by primary key."""
        return await self._repo.get(agent_id)

    async def list_all_active(self) -> Sequence[AgentDefinition]:
        """List all active agents, ordered by tier."""
        return await self._repo.list_active()

    # ─── Capability-based discovery ──────────────────────────────────────────

    async def get_agents_for_task(self, task_type: str) -> list[AgentDefinition]:
        """
        Find active agents whose capabilities include the given task type.

        Uses JSONB @> containment operator for efficient lookup.
        Returns agents ordered by tier (planning → code_gen → review → delivery).
        """
        agents = await self._repo.find_capable(task_type)
        result = list(agents)
        if not result:
            logger.debug(
                "agent_registry: no agents found with capability '%s'", task_type,
            )
        return result

    # ─── Review Council ──────────────────────────────────────────────────────

    async def get_council_members(self) -> list[AgentDefinition]:
        """
        Get all active Review Council members.

        Council = Reviewer + QA + Security + DevOps agents.
        These run in parallel during the review phase.
        """
        members = await self._repo.list_council_members()
        result = list(members)
        logger.debug(
            "agent_registry: %d council members active", len(result),
        )
        return result

    # ─── Prompt versioning ───────────────────────────────────────────────────

    async def update_configuration(self, agent_id: uuid.UUID, changes: dict) -> AgentDefinition | None:
        """Apply a registry patch and version any changed prompt in the same write."""
        if not changes:
            return await self.get_agent_by_id(agent_id)
        return await self._repo.update_configuration(agent_id, changes)

    async def update_agent_prompt(
        self,
        agent_id: uuid.UUID,
        prompt: str,
        version: int | None = None,
    ) -> AgentDefinition | None:
        """
        Update an agent's system prompt (supports A/B testing).

        If version is not provided, the prompt_version is auto-incremented.
        """
        agent = await self._repo.update_prompt(agent_id, prompt)
        if agent:
            logger.info(
                "agent_registry: updated prompt for '%s' to v%d",
                agent.name, agent.prompt_version,
            )
        return agent

    async def update_model_routing(
        self,
        agent_id: uuid.UUID,
        primary_model: str,
        fallback_model: str = "",
    ) -> AgentDefinition | None:
        """Update the model routing for an agent."""
        agent = await self._repo.update(
            agent_id,
            model_preference=primary_model,
            model_fallback=fallback_model,
        )
        if agent:
            logger.info(
                "agent_registry: updated model routing for '%s': %s → %s",
                agent.name, primary_model, fallback_model,
            )
        return agent

    async def deactivate_agent(self, agent_id: uuid.UUID) -> None:
        """Disable an agent — it will be excluded from task routing."""
        await self._repo.deactivate(agent_id)
        logger.info("agent_registry: deactivated agent id=%s", agent_id)

    # ─── Runtime config retrieval (used by AgentRunner) ──────────────────────

    async def get_runtime_config(self, agent_name: str) -> dict:
        """
        Get the full runtime configuration for an agent.

        This is what AgentRunner._load_agent_definition() calls.
        Returns a flat dict with all fields needed to build AgentContext.
        """
        agent = await self._repo.get_by_name(agent_name)
        if not agent:
            return {}

        return {
            "id": str(agent.id),
            "name": agent.name,
            "role": agent.role.value if hasattr(agent.role, "value") else agent.role,
            "tier": agent.tier,
            "system_prompt": agent.system_prompt,
            "prompt_version": agent.prompt_version,
            "capabilities": agent.capabilities,
            "max_concurrency": agent.max_concurrency,
            "is_council_member": agent.is_council_member,
            # Capability-based routing (new)
            "required_capabilities": agent.required_capabilities,
            "routing_mode": agent.routing_mode,
            "preferred_tier": agent.preferred_tier,
            # Legacy (deprecated)
            "model_preference": agent.model_preference,
            "model_fallback": agent.model_fallback,
        }

    # ─── Health tracking ─────────────────────────────────────────────────────

    async def get_health(self, agent_id: uuid.UUID) -> dict:
        """Check agent health — availability, load, last heartbeat."""
        agent = await self._repo.get(agent_id)
        if not agent:
            return {"error": "Agent not found"}

        health = _agent_health.get(agent.name)
        if not health:
            health = AgentHealth(agent_name=agent.name)
            _agent_health[agent.name] = health

        return {
            **health.to_dict(),
            "is_active": agent.is_active,
            "max_concurrency": agent.max_concurrency,
            "at_capacity": health.active_tasks >= agent.max_concurrency,
        }

    def record_task_start(self, agent_name: str) -> None:
        """Record that an agent task has started (for concurrency tracking)."""
        health = _agent_health.setdefault(agent_name, AgentHealth(agent_name=agent_name))
        health.active_tasks += 1
        health.last_heartbeat = time.monotonic()

    def record_task_end(
        self,
        agent_name: str,
        duration_ms: float,
        success: bool = True,
    ) -> None:
        """Record that an agent task has completed."""
        health = _agent_health.setdefault(agent_name, AgentHealth(agent_name=agent_name))
        health.active_tasks = max(0, health.active_tasks - 1)
        health.last_heartbeat = time.monotonic()

        if success:
            health.total_completed += 1
        else:
            health.total_failures += 1

        # Running average of duration
        total = health.total_completed + health.total_failures
        if total > 0:
            health.avg_duration_ms = (
                (health.avg_duration_ms * (total - 1) + duration_ms) / total
            )

    def get_all_health(self) -> dict[str, dict]:
        """Get health status for all known agents (for admin dashboard)."""
        return {name: h.to_dict() for name, h in _agent_health.items()}

    # ─── Seeding ─────────────────────────────────────────────────────────────

    async def seed_default_agents(self) -> None:
        """
        Register the 13 default agents on first startup.

        Idempotent: uses ON CONFLICT DO NOTHING.
        """
        await self._repo.seed_defaults()
        await self.db.commit()
        logger.info("agent_registry: seeded default agent definitions")
