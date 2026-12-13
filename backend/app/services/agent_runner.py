"""
AgentRunner — bridge between orchestrator graph nodes and agent implementations.

Architecture reference: Section 2.2 (Agent Registry), Section 2.8 (LLM Gateway)

The AgentRunner is responsible for:
1. Loading agent definitions from the registry (DB)
2. Instantiating the correct agent class
3. Building AgentContext with all dependencies
4. Invoking the agent with validated input
5. Persisting artifacts to the project workspace
6. Emitting WebSocket events for real-time streaming
7. Recording LLM costs to the database
8. Returning structured output to the orchestrator node

Design:
- This module provides module-level async functions (run_spec_agent, run_frontend_agent, etc.)
  that the orchestrator nodes.py imports via deferred import.
- Each function is a thin wrapper around the generic _run_agent() function.
- Agent class discovery uses a registry dict — no dynamic imports or exec().
"""

from __future__ import annotations

import logging
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.agents.base import AgentContext, BaseAgent
from app.config import get_settings

logger = logging.getLogger(__name__)


class AgentExecutionError(RuntimeError):
    """Raised when an agent fails to produce a valid output or completes with an error."""
    pass


# ═══════════════════════════════════════════════════════════════════════════════
# AGENT CLASS REGISTRY — maps agent names to their implementation classes
# ═══════════════════════════════════════════════════════════════════════════════

# Lazy-loaded to avoid circular imports at module level.
# Each entry is (module_path, class_name).
_AGENT_CLASS_MAP: dict[str, tuple[str, str]] = {
    "spec":       ("app.agents.spec_agent",                "SpecAgent"),
    "architect":  ("app.agents.architect_agent",            "ArchitectAgent"),
    "frontend":   ("app.agents.frontend_agent",             "FrontendAgent"),
    "backend":    ("app.agents.backend_agent",              "BackendAgent"),
    "reviewer":   ("app.agents.reviewer_agent",             "ReviewerAgent"),
    "qa":         ("app.agents.qa_agent",                   "QAAgent"),
    "security":   ("app.agents.security_agent",             "SecurityAgent"),
    "devops":     ("app.agents.devops_agent",               "DevOpsAgent"),
    "debug":      ("app.agents.debug_agent",                "DebugAgent"),
    "docs":       ("app.agents.docs_agent",                 "DocsAgent"),
    "deploy":     ("app.agents.deploy_agent",               "DeployAgent"),
    "monitor":    ("app.agents.post_deploy_monitor_agent",  "PostDeployMonitorAgent"),
}

# Cached class instances (agents are stateless singletons)
_AGENT_INSTANCES: dict[str, BaseAgent] = {}


def _get_agent_instance(agent_name: str) -> BaseAgent:
    """
    Lazily import and instantiate an agent class by name.

    Uses a module-level cache so agents are only imported once.
    """
    if agent_name in _AGENT_INSTANCES:
        return _AGENT_INSTANCES[agent_name]

    entry = _AGENT_CLASS_MAP.get(agent_name)
    if entry is None:
        raise ValueError(
            f"Unknown agent '{agent_name}'. "
            f"Registered agents: {sorted(_AGENT_CLASS_MAP.keys())}"
        )

    module_path, class_name = entry
    import importlib
    module = importlib.import_module(module_path)
    agent_class = getattr(module, class_name)
    instance = agent_class()
    _AGENT_INSTANCES[agent_name] = instance
    return instance


# ═══════════════════════════════════════════════════════════════════════════════
# GENERIC AGENT RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

async def _run_agent(
    agent_name: str,
    project_id: str,
    raw_input: dict,
    *,
    task_id: str | None = None,
) -> dict:
    """
    Generic agent execution pipeline.

    Steps:
    1. Load agent definition from DB (system prompt, model routing)
    2. Build AgentContext with all dependencies
    3. Run agent lifecycle (validate → memory → execute → post)
    4. Record LLM costs to DB
    5. Return output dict

    Args:
        agent_name: Registered agent name (e.g., "spec", "frontend").
        project_id: UUID string of the project.
        raw_input: Dict of agent-specific input fields.
        task_id: Optional task UUID string for cost tracking.

    Returns:
        Agent output as a plain dict.
    """
    settings = get_settings()

    # 1. Get agent instance
    agent = _get_agent_instance(agent_name)

    # 2. Load agent definition from DB for runtime config (metadata only)
    agent_def = await _load_agent_definition(agent_name)
    prompt_version = agent_def.get("prompt_version", 1)

    # Capability-based routing (new architecture)
    required_capabilities = agent_def.get("required_capabilities")
    if not required_capabilities:
        # Fall back to agent class default
        required_capabilities = list(getattr(agent, "REQUIRED_CAPABILITIES", {"chat", "structured_output"}))
    routing_mode = agent_def.get("routing_mode", "auto") or "auto"
    preferred_tier = agent_def.get("preferred_tier", "") or ""

    project_routing_mode, project_llm_provider, project_llm_model = await _project_selection(project_id)
    if project_routing_mode == "user_selected":
        routing_mode = "user_selected"

    # Legacy fields (preserved for backward compat, used as hints)
    model_preference = agent_def.get("model_preference", "") or ""
    model_fallback = agent_def.get("model_fallback", "") or ""

    # Always load system prompt from codebase (single source of truth)
    from app.agents.prompts import get_prompt
    try:
        prompt_entry = get_prompt(agent_name)
        system_prompt = prompt_entry.system_prompt
    except KeyError:
        system_prompt = f"You are the {agent_name} agent."

    # 3. Build workspace path
    workspace_path = str(
        Path(settings.sandbox_workspace_root) / project_id
    )
    Path(workspace_path).mkdir(parents=True, exist_ok=True)

    # 4. Build AgentContext with injected dependencies
    llm_gateway = _get_llm_gateway()
    memory_session, memory_service = await _get_memory_service()

    try:
        context = AgentContext(
            project_id=project_id,
            task_id=task_id,
            llm_gateway=llm_gateway,
            memory_service=memory_service,
            db_session_factory=_get_session_factory(),
            system_prompt=system_prompt,
            prompt_version=prompt_version,
            # Capability-based routing
            required_capabilities=set(required_capabilities),
            routing_mode=routing_mode,
            preferred_tier=preferred_tier,
            # Project-level LLM selection
            llm_provider=project_llm_provider,
            llm_model=project_llm_model,
            # Legacy (hints only)
            model_preference=model_preference,
            model_fallback=model_fallback,
            workspace_path=workspace_path,
        )

        # Ensure project_id is in raw_input
        raw_input["project_id"] = project_id

        # 5. Run the agent
        logger.info(
            "runner: invoking agent=%s project=%s routing=%s caps=%s (v%d)",
            agent_name, project_id, routing_mode,
            required_capabilities, prompt_version,
        )

        output = await agent.run(context, raw_input)

        # 6. Record costs
        if context.total_cost_usd > 0:
            await _record_costs(
                project_id=project_id,
                task_id=task_id,
                agent_name=agent_name,
                llm_calls=context.llm_calls,
            )

        logger.info(
            "runner: agent=%s project=%s completed (tokens: %d+%d, cost=$%.6f, calls=%d)",
            agent_name, project_id,
            context.total_prompt_tokens, context.total_completion_tokens,
            context.total_cost_usd, len(context.llm_calls),
        )

        return output

    finally:
        # Close the memory service DB session to prevent connection leaks
        if memory_session is not None:
            await memory_session.close()


# ═══════════════════════════════════════════════════════════════════════════════
# DEPENDENCY LOADERS (deferred to avoid import cycles)
# ═══════════════════════════════════════════════════════════════════════════════

async def _project_selection(project_id: str) -> tuple[str | None, str | None, str | None]:
    """Read the owner's committed selection once per agent invocation."""
    from app.db.session import async_session_factory
    from app.models.project import Project

    async with async_session_factory() as db:
        project = await db.get(Project, uuid.UUID(project_id))
        if project is None:
            raise AgentExecutionError(f"Project {project_id} does not exist")
        return project.routing_mode, project.llm_provider, project.llm_model


async def _load_agent_definition(agent_name: str) -> dict:
    """
    Load agent configuration from the database.

    Falls back to empty dict if DB is unavailable (allows tests without DB).
    """
    try:
        from app.db.session import async_session_factory
        from app.db.repositories.agent import AgentRepository

        async with async_session_factory() as db:
            repo = AgentRepository(db)
            agent_def = await repo.get_by_name(agent_name)
            if agent_def:
                return {
                    "system_prompt": agent_def.system_prompt,
                    "model_preference": agent_def.model_preference,
                    "model_fallback": agent_def.model_fallback,
                    "prompt_version": agent_def.prompt_version,
                    "capabilities": agent_def.capabilities,
                    "tier": agent_def.tier,
                    # Capability-based routing (new)
                    "required_capabilities": agent_def.required_capabilities,
                    "routing_mode": agent_def.routing_mode,
                    "preferred_tier": agent_def.preferred_tier,
                }
    except Exception as exc:
        logger.warning(
            "runner: failed to load agent definition for '%s' from DB: %s",
            agent_name, exc,
        )
    return {}


def _get_llm_gateway():
    """Get or create the LLM gateway singleton."""
    from app.llm_gateway.gateway import LLMGateway
    # Module-level singleton
    if not hasattr(_get_llm_gateway, "_instance"):
        _get_llm_gateway._instance = LLMGateway()
    return _get_llm_gateway._instance


async def _get_memory_service():
    """
    Get a memory service instance with a fresh DB session.

    Returns:
        Tuple of (session, MemoryService) — the caller MUST close the
        session when done (see _run_agent's finally block).
        Returns (None, None) if the memory service is unavailable.
    """
    try:
        from app.db.session import async_session_factory
        from app.services.memory_service import MemoryService

        # The memory service needs a DB session for pgvector queries.
        # We create a new session per invocation since each agent run
        # may span multiple LLM calls over several minutes.
        # The session is returned separately so the caller can close it.
        session = async_session_factory()
        return session, MemoryService(session)
    except Exception as exc:
        logger.warning("runner: memory service unavailable: %s", exc)
        return None, None


def _get_session_factory():
    """Get the async session factory."""
    try:
        from app.db.session import async_session_factory
        return async_session_factory
    except Exception:
        return None


async def _record_costs(
    project_id: str,
    task_id: str | None,
    agent_name: str,
    llm_calls: list[dict],
) -> None:
    """Record LLM costs in the database."""
    try:
        from app.db.session import async_session_factory
        from app.db.repositories.cost import ProjectCostRepository
        from app.db.repositories.project import ProjectRepository

        async with async_session_factory() as db:
            repo = ProjectCostRepository(db)
            for call in llm_calls:
                await repo.record(
                    project_id=uuid.UUID(project_id),
                    agent_name=agent_name,
                    model=call.get("model", "unknown"),
                    provider=call.get("provider", "unknown"),
                    prompt_tokens=call.get("prompt_tokens", 0),
                    completion_tokens=call.get("completion_tokens", 0),
                    cost_usd=Decimal(str(call.get("cost_usd", 0))),
                    task_id=uuid.UUID(task_id) if task_id else None,
                )
            total = sum(Decimal(str(call.get("cost_usd", 0))) for call in llm_calls)
            await ProjectRepository(db).add_cost(uuid.UUID(project_id), total)
            await db.commit()

        logger.debug(
            "runner: recorded %d cost entries for agent=%s project=%s",
            len(llm_calls), agent_name, project_id,
        )
    except Exception as exc:
        logger.warning(
            "runner: failed to record costs for agent=%s: %s", agent_name, exc,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API — called by orchestrator/nodes.py via deferred imports
# ═══════════════════════════════════════════════════════════════════════════════

async def run_spec_agent(
    *,
    project_id: str,
    user_prompt: str,
) -> dict:
    """
    Run the Spec Agent — translate user prompt into structured spec.

    Called by: nodes.spec_agent_node()
    Returns: spec dict (project_name, features, pages, api_endpoints, etc.)
    """
    output = await _run_agent(
        "spec",
        project_id,
        {"user_prompt": user_prompt},
    )
    if not output.get("success", True):
        raise AgentExecutionError(output.get("error", "Spec agent failed without an error message."))
    
    spec = output.get("spec", {})
    if not spec:
        raise AgentExecutionError("Spec agent returned an empty specification.")
        
    return spec


async def run_architect_agent(
    *,
    project_id: str,
    spec: dict,
) -> dict:
    """
    Run the Architect Agent — design architecture from spec.

    Called by: nodes.architect_agent_node()
    Returns: {architecture, api_contract, file_tree, data_models}
    """
    output = await _run_agent(
        "architect",
        project_id,
        {"spec": spec},
    )
    if not output.get("success", True):
        raise AgentExecutionError(output.get("error", "Architect agent failed without an error message."))
        
    architecture = output.get("architecture")
    file_tree = output.get("file_tree")
    if not architecture or not file_tree:
        raise AgentExecutionError("Architect agent did not return a valid architecture and file tree.")

    return {
        "architecture": architecture,
        "api_contract": output.get("api_contract"),
        "file_tree": file_tree,
        "data_models": output.get("data_models", []),
    }


async def run_frontend_agent(
    *,
    project_id: str,
    architecture: dict | None,
    api_contract: dict | None,
    file_tree: dict | None,
    review_findings: list[dict] | None = None,
) -> dict:
    """
    Run the Frontend Agent — generate all frontend code.

    Called by: nodes.frontend_agent_node()
    Returns: {files_written: [...]}
    """
    output = await _run_agent(
        "frontend",
        project_id,
        {
            "architecture": architecture,
            "api_contract": api_contract,
            "file_tree": file_tree,
            "review_findings": review_findings or [],
        },
    )
    if not output.get("success", True):
        raise AgentExecutionError(output.get("error", "Frontend agent failed without an error message."))
        
    files_written = output.get("files_written", [])
    if not files_written:
        raise AgentExecutionError("Frontend agent did not return any written files.")
        
    return {"files_written": files_written}


async def run_backend_agent(
    *,
    project_id: str,
    architecture: dict | None,
    api_contract: dict | None,
    file_tree: dict | None,
    review_findings: list[dict] | None = None,
) -> dict:
    """
    Run the Backend Agent — generate all backend code.

    Called by: nodes.backend_agent_node()
    Returns: {files_written: [...]}
    """
    output = await _run_agent(
        "backend",
        project_id,
        {
            "architecture": architecture,
            "api_contract": api_contract,
            "file_tree": file_tree,
            "review_findings": review_findings or [],
        },
    )
    if not output.get("success", True):
        raise AgentExecutionError(output.get("error", "Backend agent failed without an error message."))
        
    files_written = output.get("files_written", [])
    if not files_written:
        raise AgentExecutionError("Backend agent did not return any written files.")
        
    return {"files_written": files_written}


async def run_review_agent(
    *,
    project_id: str,
    agent_name: str,
    focus_areas: list[str],
    spec: dict | None,
    architecture: dict | None,
    api_contract: dict | None,
    frontend_files: list[str],
    backend_files: list[str],
    prior_findings: list[dict] | None = None,
) -> list[dict]:
    """
    Run a Review Council agent (reviewer, qa, security, devops).

    Called by: review_council._run_review_agent()
    Returns: list of finding dicts
    """
    output = await _run_agent(
        agent_name,
        project_id,
        {
            "focus_areas": focus_areas,
            "spec": spec,
            "architecture": architecture,
            "api_contract": api_contract,
            "frontend_files": frontend_files,
            "backend_files": backend_files,
            "prior_findings": prior_findings or [],
        },
    )
    if not output.get("success", True):
        raise AgentExecutionError(output.get("error", f"Review agent '{agent_name}' failed."))
        
    return output.get("findings", [])


async def run_debug_agent(
    *,
    project_id: str,
    test_failures: list[dict],
    raw_output: str = "",
    execution_phase: str = "TEST",
    frontend_files: list[str],
    backend_files: list[str],
    api_contract: dict | None = None,
    attempt: int = 1,
    previous_patches: list[dict] | None = None,
    post_deploy_issues: list[dict] | None = None,
) -> dict:
    """
    Run the Debug Agent — fix failing tests, install errors, or build errors.

    Called by: nodes.debug_agent_node(), nodes.post_deploy_debug_node()
    Returns: {
        "patches": list[dict],        # [{file_path, description, content}]
        "failure_class": str,          # SOURCE_BUG|TEST_BUG|ENVIRONMENT|DEPENDENCY
        "analysis": str,
        "confidence": str,
    }
    """
    output = await _run_agent(
        "debug",
        project_id,
        {
            "test_failures": test_failures,
            "raw_output": raw_output,
            "execution_phase": execution_phase,
            "frontend_files": frontend_files,
            "backend_files": backend_files,
            "api_contract": api_contract,
            "attempt": attempt,
            "previous_patches": previous_patches or [],
            "post_deploy_issues": post_deploy_issues or [],
        },
    )
    if not output.get("success", True):
        raise AgentExecutionError(output.get("error", "Debug agent failed without an error message."))
        
    return {
        "patches": output.get("patches", []),
        "failure_class": output.get("failure_class", "SOURCE_BUG"),
        "analysis": output.get("analysis", ""),
        "confidence": output.get("confidence", "medium"),
    }


async def run_docs_agent(
    *,
    project_id: str,
    spec: dict | None,
    api_contract: dict | None,
    frontend_files: list[str],
    backend_files: list[str],
) -> dict:
    """
    Run the Docs Agent — generate documentation.

    Called by: nodes.docs_agent_node()
    Returns: {files_written: int, ...}
    """
    output = await _run_agent(
        "docs",
        project_id,
        {
            "spec": spec,
            "api_contract": api_contract,
            "frontend_files": frontend_files,
            "backend_files": backend_files,
        },
    )
    if not output.get("success", True):
        raise AgentExecutionError(output.get("error", "Docs agent failed without an error message."))
        
    return output
