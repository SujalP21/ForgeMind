"""Agent repository — registry queries, prompt versioning, seeding."""

import uuid
from typing import Sequence

from sqlalchemy import case, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repositories.base import BaseRepository
from app.db.enums import AgentRole, AgentTier
from app.models.agent import AgentDefinition


class AgentRepository(BaseRepository[AgentDefinition]):
    model = AgentDefinition

    # ─── Queries ─────────────────────────────────────────────────────────────

    async def get_by_name(self, name: str) -> AgentDefinition | None:
        """Fetch an active agent by its unique name."""
        result = await self.db.execute(
            select(AgentDefinition)
            .where(AgentDefinition.name == name)
            .where(AgentDefinition.is_active.is_(True))
        )
        return result.scalar_one_or_none()

    async def list_active(self) -> Sequence[AgentDefinition]:
        """All active agents ordered by tier."""
        result = await self.db.execute(
            select(AgentDefinition)
            .where(AgentDefinition.is_active.is_(True))
            .order_by(AgentDefinition.tier, AgentDefinition.name)
        )
        return result.scalars().all()

    async def list_council_members(self) -> Sequence[AgentDefinition]:
        """All active Review Council agents (Reviewer, QA, Security, DevOps)."""
        result = await self.db.execute(
            select(AgentDefinition)
            .where(AgentDefinition.is_council_member.is_(True))
            .where(AgentDefinition.is_active.is_(True))
        )
        return result.scalars().all()

    async def find_capable(self, task_type: str) -> Sequence[AgentDefinition]:
        """Find active agents whose capabilities include the given task type."""
        result = await self.db.execute(
            select(AgentDefinition)
            .where(AgentDefinition.is_active.is_(True))
            .where(AgentDefinition.capabilities.contains([task_type]))
        )
        return result.scalars().all()

    # ─── Prompt Versioning ────────────────────────────────────────────────────

    async def update_configuration(self, agent_id: uuid.UUID, changes: dict) -> AgentDefinition | None:
        values = dict(changes)
        if "system_prompt" in values:
            values["prompt_version"] = case(
                (AgentDefinition.system_prompt != values["system_prompt"], AgentDefinition.prompt_version + 1),
                else_=AgentDefinition.prompt_version,
            )
        return await self.update(agent_id, **values)

    async def update_prompt(
        self, agent_id: uuid.UUID, new_prompt: str
    ) -> AgentDefinition | None:
        """Replace system prompt and auto-increment prompt_version."""
        await self.db.execute(
            update(AgentDefinition)
            .where(AgentDefinition.id == agent_id)
            .values(
                system_prompt=new_prompt,
                prompt_version=AgentDefinition.prompt_version + 1,
            )
        )
        return await self.get(agent_id)

    async def deactivate(self, agent_id: uuid.UUID) -> None:
        """Disable an agent — it will be excluded from task routing."""
        await self.update(agent_id, is_active=False)

    # ─── Seeding ─────────────────────────────────────────────────────────────

    async def seed_defaults(self) -> None:
        """
        Insert the 13 default agent definitions on first startup.
        Uses ON CONFLICT DO NOTHING (idempotent).
        """
        from sqlalchemy.dialects.postgresql import insert

        defaults = _default_agent_definitions()
        stmt = insert(AgentDefinition).values(defaults)
        stmt = stmt.on_conflict_do_nothing(index_elements=["name"])
        await self.db.execute(stmt)


def _default_agent_definitions() -> list[dict]:
    """
    Default configuration for all 13 platform agents.

    Routing fields:
    - required_capabilities: LLM capabilities this agent needs
    - routing_mode: 'auto' = let the router pick the best model
    - preferred_tier: optional hint (None = no preference)
    - model_preference/model_fallback: legacy, set to None
    """
    # Common capability sets
    _CHAT_SO = ["chat", "structured_output"]  # Most agents need this
    _CHAT_SO_STR = ["chat", "structured_output", "streaming"]

    return [
        {
            "name": "spec",
            "role": AgentRole.SPEC_GENERATION,
            "tier": AgentTier.PLANNING,
            "capabilities": ["SPEC_GENERATE"],
            "system_prompt": "You are the Spec Agent. Convert user requirements into structured technical specifications.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 5,
            "is_council_member": False,
        },
        {
            "name": "architect",
            "role": AgentRole.ARCHITECTURE_DESIGN,
            "tier": AgentTier.PLANNING,
            "capabilities": ["ARCHITECTURE_DESIGN"],
            "system_prompt": "You are the Architect Agent. Design system architecture, file trees, API contracts, and data models.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 3,
            "is_council_member": False,
        },
        {
            "name": "frontend",
            "role": AgentRole.FRONTEND_CODE_GEN,
            "tier": AgentTier.CODE_GEN,
            "capabilities": ["FRONTEND_GENERATE"],
            "system_prompt": "You are the Frontend Agent. Generate HTML, CSS, and JavaScript based on architecture specs. When generating JSDOM/Jest test files: read HTML and JS files with fs.readFileSync, create JSDOM with runScripts:'dangerously' and url:'http://localhost', execute JS via dom.window.eval(). Never use resources:'usable' — it silently fails for local file:// scripts.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 3,
            "is_council_member": False,
        },
        {
            "name": "backend",
            "role": AgentRole.BACKEND_CODE_GEN,
            "tier": AgentTier.CODE_GEN,
            "capabilities": ["BACKEND_GENERATE"],
            "system_prompt": "You are the Backend Agent. Generate Node.js/Express server code based on architecture specs.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 3,
            "is_council_member": False,
        },
        {
            "name": "reviewer",
            "role": AgentRole.CODE_REVIEW,
            "tier": AgentTier.REVIEW,
            "capabilities": ["CODE_REVIEW"],
            "system_prompt": "You are the Reviewer Agent. Evaluate code quality, architecture adherence, and spec conformance.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 5,
            "is_council_member": True,
        },
        {
            "name": "qa",
            "role": AgentRole.QA_REVIEW,
            "tier": AgentTier.REVIEW,
            "capabilities": ["QA_REVIEW", "TEST_RUN"],
            "system_prompt": "You are the QA Agent. Generate unit tests and evaluate test coverage.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 5,
            "is_council_member": True,
        },
        {
            "name": "security",
            "role": AgentRole.SECURITY_REVIEW,
            "tier": AgentTier.REVIEW,
            "capabilities": ["SECURITY_REVIEW"],
            "system_prompt": "You are the Security Agent. Scan code for OWASP Top 10 vulnerabilities, secrets, and input validation issues.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 3,
            "is_council_member": True,
        },
        {
            "name": "devops",
            "role": AgentRole.DEVOPS_REVIEW,
            "tier": AgentTier.REVIEW,
            "capabilities": ["DEVOPS_REVIEW"],
            "system_prompt": "You are the DevOps Agent. Review deployment readiness, configs, and infrastructure concerns.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 3,
            "is_council_member": True,
        },
        {
            "name": "debug",
            "role": AgentRole.DEBUG_FIX,
            "tier": AgentTier.CODE_GEN,
            "capabilities": ["DEBUG_FIX", "POST_DEPLOY_DEBUG"],
            "system_prompt": "You are the Debug Agent. Fix failing tests and compilation errors by modifying source files.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 3,
            "is_council_member": False,
        },
        {
            "name": "docs",
            "role": AgentRole.DOC_GENERATION,
            "tier": AgentTier.DELIVERY,
            "capabilities": ["DOC_GENERATE"],
            "system_prompt": "You are the Docs Agent. Generate README, API documentation, and inline code comments.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 3,
            "is_council_member": False,
        },
        {
            "name": "deploy",
            "role": AgentRole.DEPLOYMENT,
            "tier": AgentTier.DELIVERY,
            "capabilities": ["GIT_COMMIT", "GIT_PUSH", "DEPLOY"],
            "system_prompt": "You are the Deploy Agent. Push code to GitHub and trigger Vercel deployments.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 2,
            "is_council_member": False,
        },
        {
            "name": "monitor",
            "role": AgentRole.POST_DEPLOY_MONITOR,
            "tier": AgentTier.MONITORING,
            "capabilities": ["POST_DEPLOY_MONITOR"],
            "system_prompt": "You are the Monitor Agent. Perform health checks and smoke tests on deployed applications.",
            "model_preference": None,
            "model_fallback": None,
            "required_capabilities": _CHAT_SO,
            "routing_mode": "auto",
            "preferred_tier": None,
            "max_concurrency": 5,
            "is_council_member": False,
        },
    ]
