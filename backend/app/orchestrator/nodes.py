"""
LangGraph node implementations — one async function per graph node.

Architecture reference: Sections 3.x (Agent Roles) and 4.2 (Graph Definition)

Each node:
  1. Emits a task_start event.
  2. Creates a DB task record (TaskRepository).
  3. Calls the underlying agent service / LLM.
  4. Persists results to DB (task.output, project state counters).
  5. Emits a task_done / task_error event.
  6. Returns a partial ProjectState dict (LangGraph merges with reducer).

Error handling:
  - All nodes catch exceptions internally.
  - On non-recoverable error: sets state["error"] and state["current_phase"] = "FAILED".
  - The graph routing layer decides whether to retry or hard-fail.
  - Transient errors increment debug_attempts and allow recovery.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from app.config import get_settings
from app.db.enums import ProjectStatus, TaskStatus, TaskType
from app.services.agent_runner import AgentExecutionError
from app.orchestrator.state import (
    AgentEvent,
    ProjectState,
    ReviewFindingDict,
    ReviewState,
    TestResult,
    make_event,
)

logger = logging.getLogger(__name__)


# ─── Node helpers ──────────────────────────────────────────────────────────────

async def _create_task(
    project_id: str,
    task_type: TaskType,
    agent_name: str | None,
    input_context: dict,
) -> str:
    """Create a DB task record and return its UUID string."""
    from app.db.session import async_session_factory
    from app.db.repositories.task import TaskRepository
    from app.db.repositories.agent import AgentRepository

    async with async_session_factory() as db:
        task_repo  = TaskRepository(db)
        agent_repo = AgentRepository(db)

        agent_def = await agent_repo.get_by_name(agent_name) if agent_name else None
        task = await task_repo.create(
            project_id=uuid.UUID(project_id),
            agent_id=agent_def.id if agent_def else None,
            task_type=task_type.value,
            status=TaskStatus.RUNNING.value,
            input_context=input_context,
        )
        await db.commit()
        return str(task.id)


async def _complete_task(task_id: str, output: dict) -> None:
    """Mark a DB task as COMPLETED with output payload."""
    from app.db.session import async_session_factory
    from app.db.repositories.task import TaskRepository

    async with async_session_factory() as db:
        repo = TaskRepository(db)
        await repo.complete(uuid.UUID(task_id), output)
        await db.commit()


async def _fail_task(task_id: str, error: str) -> None:
    """Mark a DB task as FAILED with error message."""
    from app.db.session import async_session_factory
    from app.db.repositories.task import TaskRepository

    async with async_session_factory() as db:
        repo = TaskRepository(db)
        await repo.fail(uuid.UUID(task_id), error)
        await db.commit()


async def _transition_project(project_id: str, status: ProjectStatus, current_phase: str | None = None) -> None:
    """Update project.status and current_phase in DB."""
    from app.db.session import async_session_factory
    from app.db.repositories.project import ProjectRepository

    if current_phase is None:
        current_phase = status.value

    async with async_session_factory() as db:
        repo = ProjectRepository(db)
        await repo.transition(uuid.UUID(project_id), status, current_phase)
        await db.commit()


# ─── TIER 0: LLM Preflight & Approval ─────────────────────────────────────────

async def preflight_llm_node(state: ProjectState) -> dict:
    """
    Run LLM preflight validation before any agent executes.

    AUTO mode:
        Verify at least one model is available → proceed.
    USER_SELECTED mode:
        Model available → proceed.
        Model unavailable → discover alternatives → WAITING_FOR_LLM_APPROVAL.

    This node NEVER triggers the Debug Agent. LLM availability failures
    are infrastructure/account issues, not code-generation bugs.
    """
    from app.llm_gateway.capabilities import RoutingMode
    from app.llm_gateway.gateway import LLMGateway
    from app.llm_gateway.preflight import LLMPreflightService

    project_id = state["project_id"]
    routing_mode_str = state.get("routing_mode", "auto")
    requested_provider = state.get("llm_provider")
    requested_model = state.get("llm_model")

    logger.info(
        "project=%s preflight_llm: routing_mode=%s provider=%s model=%s",
        project_id, routing_mode_str, requested_provider, requested_model,
    )

    try:
        routing_mode = RoutingMode(routing_mode_str)
    except ValueError:
        routing_mode = RoutingMode.AUTO

    gateway = LLMGateway()
    service = LLMPreflightService(gateway)

    result = await service.run_preflight(
        routing_mode=routing_mode,
        requested_provider=requested_provider,
        requested_model=requested_model,
    )
    result_dict = result.to_dict()

    from app.db.session import async_session_factory
    from app.db.repositories.project import ProjectRepository

    async with async_session_factory.begin() as db:
        await ProjectRepository(db).update(uuid.UUID(project_id), llm_preflight_result=result_dict)

    if result.available:
        # Model is available — proceed to planning
        event = make_event(
            "message", project_id,
            f"LLM preflight passed: {result.resolved_model} "
            f"(confidence={result.confidence.value})",
            phase="SUBMITTED",
            agent_name="preflight",
            metadata={"preflight_result": result_dict},
        )
        return {
            "llm_preflight_result": result_dict,
            "events": [event],
        }

    # Model unavailable
    if routing_mode == RoutingMode.USER_SELECTED and result.alternatives:
        # USER_SELECTED + alternatives available → need user approval
        logger.info(
            "project=%s preflight: model=%s unavailable, %d alternatives found → WAITING_FOR_LLM_APPROVAL",
            project_id, requested_model, len(result.alternatives),
        )
        await _transition_project(project_id, ProjectStatus.WAITING_FOR_LLM_APPROVAL)

        event = make_event(
            "phase_change", project_id,
            f"LLM model '{requested_model}' unavailable: {result.failure_detail}. "
            f"{len(result.alternatives)} alternatives available.",
            phase="WAITING_FOR_LLM_APPROVAL",
            agent_name="preflight",
            metadata={"preflight_result": result_dict},
        )
        return {
            "current_phase": "WAITING_FOR_LLM_APPROVAL",
            "llm_preflight_result": result_dict,
            "events": [event],
        }

    # No alternatives or AUTO mode with no candidates → fail
    logger.error(
        "project=%s preflight: FAILED — %s: %s",
        project_id, result.failure_reason, result.failure_detail,
    )
    event = make_event(
        "phase_change", project_id,
        f"LLM preflight FAILED: {result.failure_detail}",
        phase="FAILED",
        agent_name="preflight",
        metadata={"preflight_result": result_dict},
    )
    return {
        "current_phase": "FAILED",
        "error": f"LLM preflight failed: {result.failure_detail}",
        "error_node": "preflight_llm",
        "llm_preflight_result": result_dict,
        "events": [event],
    }


async def llm_approval_gate_node(state: ProjectState) -> dict:
    """
    Resume point after user approves an alternative model.

    When the user approves an alternative, they provide the canonical ID
    of the replacement model. This node:
    1. Sets the project's llm_model and llm_provider to the approved alternative
    2. Keeps routing_mode as USER_SELECTED (the approved alternative IS the
       new explicit choice — ForgeMind must NOT silently switch again)
    3. Transitions the project from WAITING_FOR_LLM_APPROVAL to PLANNING

    If the user rejected (llm_approved_alternative is None), the project
    was already transitioned to CANCELLED by the API endpoint, so this
    node should not be reached — but we handle it defensively.
    """
    from app.llm_gateway.model_registry import get_model_definition

    project_id = state["project_id"]
    approved_alt = state.get("llm_approved_alternative")

    if not approved_alt:
        # Defensive: should not reach here if user rejected
        logger.warning(
            "project=%s llm_approval_gate reached without approved alternative",
            project_id,
        )
        return {
            "current_phase": "CANCELLED",
            "error": "No alternative model approved",
            "error_node": "llm_approval_gate",
        }

    # Resolve the approved model to get provider info
    defn = get_model_definition(approved_alt)
    if defn is None:
        raise ValueError("Approved model no longer exists in the catalog")
    new_provider, new_model, canonical = defn.provider_id, defn.model_id, defn.canonical_id

    logger.info(
        "project=%s llm_approval_gate: approved alternative=%s (provider=%s, model=%s), routing_mode stays USER_SELECTED",
        project_id, canonical, new_provider, new_model,
    )

    from app.db.session import async_session_factory
    from app.db.repositories.project import ProjectRepository

    async with async_session_factory.begin() as db:
        await ProjectRepository(db).update(uuid.UUID(project_id), llm_provider=new_provider, llm_model=new_model)

    event = make_event(
        "phase_change", project_id,
        f"LLM alternative approved: {canonical}. Proceeding with project.",
        phase="PLANNING",
        agent_name="preflight",
        metadata={
            "approved_model": canonical,
            "approved_provider": new_provider,
        },
    )

    return {
        "llm_provider": new_provider,
        "llm_model": new_model,
        "routing_mode": "user_selected",  # CRITICAL: stays USER_SELECTED
        "llm_approved_alternative": approved_alt,
        "events": [event],
    }


async def cancel_project_node(state: ProjectState) -> dict:
    """
    Terminal cancellation node — user rejected LLM alternatives.

    This is distinct from fail_project_node:
    - CANCELLED = user chose not to proceed (not a technical failure)
    - FAILED = a technical/code-generation failure occurred

    The Debug Agent must NEVER receive a CANCELLED project.
    """
    project_id = state["project_id"]
    reason = state.get("error") or "User cancelled — rejected LLM alternatives"

    logger.info("project=%s CANCELLED: %s", project_id, reason)
    await _transition_project(project_id, ProjectStatus.CANCELLED)

    event = make_event(
        "phase_change", project_id,
        f"Project CANCELLED: {reason}",
        phase="CANCELLED",
        metadata={"reason": reason},
    )
    return {
        "current_phase": "CANCELLED",
        "events": [event],
    }


# ─── TIER 1: Planning & Design nodes ──────────────────────────────────────────

async def spec_agent_node(state: ProjectState) -> dict:
    """
    Spec Agent — translate user prompt into structured specification.

    Input:  state.user_prompt
    Output: state.spec (structured requirements dict)
    """
    project_id = state["project_id"]
    logger.info("project=%s [spec_agent] starting", project_id)

    task_id = await _create_task(
        project_id, TaskType.SPEC_GENERATE, "spec",
        {"prompt": state["user_prompt"]},
    )

    await _transition_project(project_id, ProjectStatus.PLANNING)
    event_start = make_event(
        "task_start", project_id, "Spec Agent: analysing requirements",
        phase="PLANNING", task_type="SPEC_GENERATE", agent_name="spec",
    )

    try:
        from app.services.agent_runner import run_spec_agent
        spec = await run_spec_agent(
            project_id=project_id,
            user_prompt=state["user_prompt"],
        )
        await _complete_task(task_id, {"spec": spec})
        event_done = make_event(
            "task_done", project_id, "Spec Agent: requirements analysed",
            phase="PLANNING", task_type="SPEC_GENERATE", agent_name="spec",
            metadata={"features_count": len((spec or {}).get("features", []))},
        )
        return {
            "current_phase": "PLANNING",
            "spec": spec,
            "active_task_ids": {"spec": task_id},
            "events": [event_start, event_done],
        }

    except AgentExecutionError as exc:
        logger.error("project=%s [spec_agent] failed: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Spec Agent failed: {exc}",
            phase="PLANNING", agent_name="spec",
        )
        return {
            "current_phase": "FAILED",
            "error": str(exc),
            "error_node": "plan",
            "events": [event_start, event_err],
        }
    except Exception as exc:
        logger.exception("project=%s [spec_agent] unexpected error: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        raise


async def architect_agent_node(state: ProjectState) -> dict:
    """
    Architect Agent — design system architecture, file tree, API contract.

    Input:  state.spec
    Output: state.architecture, state.api_contract, state.file_tree
    """
    project_id = state["project_id"]
    logger.info("project=%s [architect_agent] starting", project_id)

    task_id = await _create_task(
        project_id, TaskType.ARCHITECTURE_DESIGN, "architect",
        {"spec_features": len((state.get("spec") or {}).get("features", []))},
    )

    await _transition_project(project_id, ProjectStatus.ARCHITECTING)
    event_start = make_event(
        "task_start", project_id, "Architect Agent: designing system architecture",
        phase="ARCHITECTING", task_type="ARCHITECTURE_DESIGN", agent_name="architect",
    )

    try:
        from app.services.agent_runner import run_architect_agent
        result = await run_architect_agent(
            project_id=project_id,
            spec=state["spec"],
        )
        await _complete_task(task_id, result)
        event_done = make_event(
            "task_done", project_id, "Architect Agent: architecture designed",
            phase="ARCHITECTING", task_type="ARCHITECTURE_DESIGN", agent_name="architect",
            metadata={
                "api_endpoints": len((result.get("api_contract") or {}).get("endpoints", [])),
                "files_planned": len((result.get("file_tree") or {}).get("files", [])),
            },
        )
        return {
            "current_phase": "ARCHITECTING",
            "architecture": result.get("architecture"),
            "api_contract": result.get("api_contract"),
            "file_tree":    result.get("file_tree"),
            "active_task_ids": {"architect": task_id},
            "events": [event_start, event_done],
        }

    except AgentExecutionError as exc:
        logger.error("project=%s [architect_agent] failed: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Architect Agent failed: {exc}",
            phase="ARCHITECTING", agent_name="architect",
        )
        return {
            "current_phase": "FAILED",
            "error": str(exc),
            "error_node": "architect",
            "events": [event_start, event_err],
        }
    except Exception as exc:
        logger.exception("project=%s [architect_agent] unexpected error: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        raise


# ─── TIER 2: Code Generation nodes ────────────────────────────────────────────

async def frontend_agent_node(state: ProjectState) -> dict:
    """
    Frontend Agent — generate HTML/CSS/JS from architecture and API contract.

    Runs in PARALLEL with backend_agent_node (via Send() fan-out).
    Both agents use operator.add reducers on their file lists.

    Input:  state.architecture, state.api_contract, state.file_tree
    Output: state.frontend_files (accumulated via operator.add)
    """
    project_id = state["project_id"]
    logger.info("project=%s [frontend_agent] starting (parallel)", project_id)

    task_id = await _create_task(
        project_id, TaskType.FRONTEND_GENERATE, "frontend",
        {
            "review_cycle": state.get("review_cycles", 0),
            "prior_findings_count": len([
                f for f in (state.get("review_findings") or [])
                if f.get("target_agent") in ("frontend", "both")
            ]),
        },
    )

    event_start = make_event(
        "task_start", project_id, "Frontend Agent: generating HTML/CSS/JS",
        phase="CODING", task_type="FRONTEND_GENERATE", agent_name="frontend",
    )

    try:
        from app.services.agent_runner import run_frontend_agent
        frontend_findings = [
            f for f in (state.get("review_findings") or [])
            if f.get("target_agent") in ("frontend", "both")
        ]
        result = await run_frontend_agent(
            project_id=project_id,
            architecture=state.get("architecture"),
            api_contract=state.get("api_contract"),
            file_tree=state.get("file_tree"),
            review_findings=frontend_findings,  # Empty on first pass
        )
        files_written: list[str] = result.get("files_written") or []
        await _complete_task(task_id, {"files": files_written})
        event_done = make_event(
            "task_done", project_id,
            f"Frontend Agent: {len(files_written)} files written",
            phase="CODING", task_type="FRONTEND_GENERATE", agent_name="frontend",
            metadata={"files": files_written},
        )
        return {
            "current_phase": "CODING",
            "frontend_files": files_written,   # operator.add accumulates
            "active_task_ids": {"frontend": task_id},
            "events": [event_start, event_done],
        }

    except AgentExecutionError as exc:
        logger.error("project=%s [frontend_agent] failed: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Frontend Agent failed: {exc}",
            phase="CODING", agent_name="frontend",
        )
        return {
            "current_phase": "FAILED",
            "error": str(exc),
            "error_node": "frontend",
            "events": [event_start, event_err],
        }
    except Exception as exc:
        logger.exception("project=%s [frontend_agent] unexpected error: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        raise


async def backend_agent_node(state: ProjectState) -> dict:
    """
    Backend Agent — generate Node.js/Express server code.

    Runs in PARALLEL with frontend_agent_node.

    Input:  state.architecture, state.api_contract, state.file_tree
    Output: state.backend_files (accumulated via operator.add)
    """
    project_id = state["project_id"]
    logger.info("project=%s [backend_agent] starting (parallel)", project_id)

    task_id = await _create_task(
        project_id, TaskType.BACKEND_GENERATE, "backend",
        {
            "review_cycle": state.get("review_cycles", 0),
            "prior_findings_count": len([
                f for f in (state.get("review_findings") or [])
                if f.get("target_agent") in ("backend", "both")
            ]),
        },
    )

    event_start = make_event(
        "task_start", project_id, "Backend Agent: generating server code",
        phase="CODING", task_type="BACKEND_GENERATE", agent_name="backend",
    )

    try:
        from app.services.agent_runner import run_backend_agent
        backend_findings = [
            f for f in (state.get("review_findings") or [])
            if f.get("target_agent") in ("backend", "both")
        ]
        result = await run_backend_agent(
            project_id=project_id,
            architecture=state.get("architecture"),
            api_contract=state.get("api_contract"),
            file_tree=state.get("file_tree"),
            review_findings=backend_findings,
        )
        files_written: list[str] = result.get("files_written") or []
        await _complete_task(task_id, {"files": files_written})
        event_done = make_event(
            "task_done", project_id,
            f"Backend Agent: {len(files_written)} files written",
            phase="CODING", task_type="BACKEND_GENERATE", agent_name="backend",
            metadata={"files": files_written},
        )
        return {
            "current_phase": "CODING",
            "backend_files": files_written,
            "active_task_ids": {"backend": task_id},
            "events": [event_start, event_done],
        }

    except AgentExecutionError as exc:
        logger.error("project=%s [backend_agent] failed: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Backend Agent failed: {exc}",
            phase="CODING", agent_name="backend",
        )
        return {
            "current_phase": "FAILED",
            "error": str(exc),
            "error_node": "backend",
            "events": [event_start, event_err],
        }
    except Exception as exc:
        logger.exception("project=%s [backend_agent] unexpected error: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        raise


async def join_code_outputs_node(state: ProjectState) -> dict:
    """
    Fan-in barrier node — waits for all dispatched code-gen agents to complete.

    LangGraph automatically waits for all Send() branches before executing
    this node. This node performs validation and emits a summary event.

    Validation is architecture-aware: a frontend-only project is expected
    to have zero backend files, and that is NOT an error.

    Input:  state.frontend_files, state.backend_files (both accumulated)
    Output: Validated state with CODING → REVIEWING transition
    """
    from app.orchestrator.state import needs_backend

    project_id = state["project_id"]
    fe_files = state.get("frontend_files") or []
    be_files = state.get("backend_files") or []
    needs_be = needs_backend(state)

    logger.info(
        "project=%s [join_code] merging outputs: %d frontend + %d backend files (backend_expected=%s)",
        project_id, len(fe_files), len(be_files), needs_be,
    )

    # Fail only when agents that were EXPECTED to run produced nothing
    if not fe_files and (not needs_be or not be_files):
        return {
            "current_phase": "FAILED",
            "error": "Code generation produced no output files",
            "error_node": "join_code",
            "events": [make_event(
                "task_error", project_id,
                "Code generation produced no output files",
                phase="CODING",
            )],
        }

    await _transition_project(project_id, ProjectStatus.REVIEWING)
    event = make_event(
        "phase_change", project_id,
        f"Code generation complete: {len(fe_files)} frontend + {len(be_files)} backend files",
        phase="REVIEWING",
        metadata={
            "frontend_files": fe_files,
            "backend_files": be_files,
            "total_files": len(fe_files) + len(be_files),
        },
    )
    # Reset review_findings for the upcoming cycle.
    # _capped_add semantics: combined = left + right. To CLEAR the accumulated
    # findings we cannot return [] (that would concatenate nothing, leaving stale
    # findings). Instead we rely on review_council_node which always supplies a
    # freshly-initialised ReviewState with review_findings=[], so the subgraph
    # output replaces the parent field via the bridge node return value.
    # join_code therefore does NOT touch review_findings; the bridge handles the reset.
    return {
        "current_phase": "REVIEWING",
        "events": [event],
    }


# ─── Artifact Validation gate ─────────────────────────────────────────────────

MAX_REMEDIATION_CYCLES: int = 2


async def validate_artifacts_node(state: ProjectState) -> dict:
    """
    Deterministic structural validation gate — zero LLM cost.

    Runs between ``join_code`` and ``review_council``.  Checks that
    generated artifacts are structurally complete (package.json valid,
    test files exist, test script not a stub, etc.).

    On failure:
    - Returns structured remediation violations.
    - The routing function ``route_after_validation`` dispatches the
      project back to the responsible code agent with specific feedback.

    On pass:
    - Proceeds to the Review Council.

    This gate prevents the Review Council from reviewing incomplete code
    (saving 4 LLM calls) and prevents the Execution Engine from running
    ``npm test`` on a project with no test files (saving container + time).
    """
    from app.services.validate_artifacts import validate_project_artifacts

    project_id = state["project_id"]
    fe_files = state.get("frontend_files") or []
    be_files = state.get("backend_files") or []
    remediation_cycles = state.get("remediation_cycles", 0)

    logger.info(
        "project=%s [validate_artifacts] cycle=%d checking %d files",
        project_id, remediation_cycles, len(fe_files) + len(be_files),
    )

    result = validate_project_artifacts(
        project_id=project_id,
        frontend_files=fe_files,
        backend_files=be_files,
    )

    if result.passed:
        event = make_event(
            "task_done", project_id,
            f"Artifact validation passed ({len(result.violations)} non-blocking issues)",
            phase="VALIDATING", task_type="VALIDATE", agent_name="validator",
        )
        return {
            "current_phase": "REVIEWING",
            "validation_result": result.to_dict(),
            "events": [event],
        }

    # ── Validation failed ────────────────────────────────────────────────
    violation_summary = "; ".join(v.reason for v in result.violations if v.blocking)
    event = make_event(
        "task_error", project_id,
        f"Artifact validation FAILED: {violation_summary}",
        phase="VALIDATING", task_type="VALIDATE", agent_name="validator",
        metadata=result.to_dict(),
    )

    logger.warning(
        "project=%s [validate_artifacts] FAILED — %d blocking violations, "
        "remediation_cycle=%d/%d",
        project_id, result.to_dict()["blocking_count"],
        remediation_cycles, MAX_REMEDIATION_CYCLES,
    )

    return {
        "current_phase": "VALIDATING",
        "validation_result": result.to_dict(),
        "remediation_cycles": remediation_cycles + 1,
        "events": [event],
        # Store violations as review_findings so code agents see them
        # as structured feedback in their next cycle.
        "review_findings": [
            ReviewFindingDict(
                id=str(uuid.uuid4()),
                agent_name="validator",
                severity="critical",
                category="missing_artifact",
                file_path=None,
                line_range=None,
                description=v.reason,
                suggested_fix=v.suggestion,
                target_agent=v.target_agent,
                weighted_score=10.0,  # Max weight — must be addressed
            )
            for v in result.violations
            if v.blocking
        ],
    }


# ─── Review Council bridge node ────────────────────────────────────────────────

async def review_council_node(state: ProjectState) -> dict:
    """
    Bridge node that invokes the Review Council subgraph.

    Extracts the ProjectState slice needed for ReviewState,
    runs the subgraph, then merges council outputs back into ProjectState.
    """
    project_id = state["project_id"]
    logger.info(
        "project=%s [review_council] cycle=%d starting",
        project_id, state.get("review_cycles", 0),
    )

    await _transition_project(project_id, ProjectStatus.REVIEWING)
    event_start = make_event(
        "phase_change", project_id,
        f"Review Council starting (cycle {state.get('review_cycles', 0) + 1}/3)",
        phase="REVIEWING",
        metadata={"cycle": state.get("review_cycles", 0) + 1},
    )

    from app.orchestrator.review_council import build_review_council_subgraph
    from app.orchestrator.checkpoint import get_checkpointer

    review_input: ReviewState = {
        "project_id": project_id,
        "user_prompt": state["user_prompt"],
        "spec": state.get("spec"),
        "architecture": state.get("architecture"),
        "api_contract": state.get("api_contract"),
        "frontend_files": state.get("frontend_files") or [],
        "backend_files": state.get("backend_files") or [],
        "review_cycles": state.get("review_cycles", 0),
        "active_task_ids": state.get("active_task_ids") or {},
        "review_findings": [],      # Fresh accumulator for this cycle
        "consensus_decision": None,
        "consensus_score": None,
        "rejection_reason": None,
        "events": [],
    }

    council = build_review_council_subgraph(checkpointer=False)
    council_output: ReviewState = await council.ainvoke(review_input)

    new_cycle = state.get("review_cycles", 0) + 1

    return {
        "review_findings": council_output.get("review_findings") or [],
        "review_cycles": new_cycle,
        "consensus_decision": council_output.get("consensus_decision"),
        "consensus_score": council_output.get("consensus_score"),
        "rejection_reason": council_output.get("rejection_reason"),
        "events": [event_start] + (council_output.get("events") or []),
    }


# ─── Apply review feedback node ───────────────────────────────────────────────

async def apply_feedback_node(state: ProjectState) -> dict:
    """
    Apply Review Council feedback — routes findings to Frontend and/or Backend.

    After REJECT, this node tells each code agent what to fix.
    State resets review_findings so the next council cycle starts fresh.
    """
    project_id = state["project_id"]
    findings = state.get("review_findings") or []

    logger.info(
        "project=%s [apply_feedback] applying %d findings (cycle=%d)",
        project_id, len(findings), state.get("review_cycles", 0),
    )

    await _transition_project(project_id, ProjectStatus.REVISING)
    event = make_event(
        "phase_change", project_id,
        f"Applying review feedback: {len(findings)} findings to fix",
        phase="REVISING",
        metadata={
            "total_findings": len(findings),
            "frontend_findings": len([f for f in findings if f.get("target_agent") in ("frontend", "both")]),
            "backend_findings": len([f for f in findings if f.get("target_agent") in ("backend", "both")]),
            "rejection_reason": state.get("rejection_reason"),
        },
    )

    # Reset file lists — code agents will re-generate with fixes.
    # _replace_list semantics: right=[] is treated as no-op (preserve left).
    # To signal a full reset, we return a special single-item sentinel list
    # that the agents will discard, then replace with their fresh output.
    # Actually: because apply_feedback routes to frontend+backend nodes which
    # each write NEW files, those nodes' returns overwrite via _replace_list
    # (right is non-empty → replaces left). So we don’t need to pre-clear here;
    # the code agent outputs will naturally replace stale paths.
    # We do clear review_findings reference so the bridge node starts fresh
    # (review_council_node always injects review_findings=[] into ReviewState).
    return {
        "current_phase": "REVISING",
        "events": [event],
    }


# ─── TIER 3 (continued): Testing & Debug nodes ────────────────────────────────

async def test_execution_node(state: ProjectState) -> dict:
    """
    QA pipeline execution — runs INSTALL → TEST → BUILD in Docker sandbox.

    Uses ``run_project_pipeline`` which stops on first failure.
    On debug retries, determines the earliest affected phase based on
    which files the Debug Agent patched (manifest change → re-INSTALL,
    source-only change → resume from TEST).

    Input:  state.frontend_files, state.backend_files
    Output: state.test_results (TestResult dict with execution_phase)
    """
    project_id = state["project_id"]
    debug_attempt = state.get("debug_attempts", 0)
    logger.info(
        "project=%s [test_execution] running pipeline (debug_attempt=%d)",
        project_id, debug_attempt,
    )

    task_id = await _create_task(
        project_id, TaskType.TEST_RUN, "qa",
        {"debug_attempt": debug_attempt},
    )

    await _transition_project(project_id, ProjectStatus.TESTING)
    event_start = make_event(
        "task_start", project_id, "Running project pipeline in sandbox",
        phase="TESTING", task_type="TEST_RUN", agent_name="qa",
    )

    try:
        from app.services.sandbox_service import run_project_pipeline
        from app.services.sandbox_runners import ExecutionPhase

        # ── Smart resume: determine earliest phase to re-run ──
        resume_from = None
        if debug_attempt > 0:
            # Check if debug patches touched manifest files → re-INSTALL
            patches = state.get("debug_patches") or []
            manifest_files = {
                "package.json", "package-lock.json",
                "requirements.txt", "pyproject.toml", "Pipfile",
                "pom.xml", "build.gradle", "build.gradle.kts",
            }
            patched_files = {p.get("file_path", "") for p in patches if isinstance(p, dict)}
            patched_basenames = {f.rsplit("/", 1)[-1] for f in patched_files}

            if patched_basenames & manifest_files:
                resume_from = ExecutionPhase.INSTALL
                logger.info(
                    "project=%s [test_execution] manifest changed, re-running from INSTALL",
                    project_id,
                )
            else:
                resume_from = ExecutionPhase.TEST
                logger.info(
                    "project=%s [test_execution] source-only changes, resuming from TEST",
                    project_id,
                )

        test_results: TestResult = await run_project_pipeline(
            project_id=project_id,
            frontend_files=state.get("frontend_files") or [],
            backend_files=state.get("backend_files") or [],
            resume_from=resume_from,
        )
        await _complete_task(task_id, {
            "passed": test_results["passed"],
            "total": test_results["total"],
            "coverage_pct": test_results.get("coverage_pct"),
            "execution_phase": test_results.get("execution_phase", ""),
        })

        exec_phase = test_results.get("execution_phase", "TEST")
        status = "PASSED" if test_results["passed"] else f"FAILED at {exec_phase}"
        event_done = make_event(
            "task_done", project_id,
            f"Pipeline {status}: {test_results['passing']}/{test_results['total']} passing",
            phase="TESTING", task_type="TEST_RUN", agent_name="qa",
            metadata={
                "passed": test_results["passed"],
                "passing": test_results["passing"],
                "total": test_results["total"],
                "coverage_pct": test_results.get("coverage_pct"),
                "failing_tests": len((test_results or {}).get("failures", [])),
                "execution_phase": exec_phase,
                "runner": test_results.get("runner", ""),
            },
        )
        return {
            "current_phase": "TESTING",
            "test_results": test_results,
            "events": [event_start, event_done],
        }

    except Exception as exc:
        logger.exception("project=%s [test_execution] error: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        # Return failed test result so routing sees test failure
        failed_result: TestResult = {
            "passed": False,
            "total": 0,
            "passing": 0,
            "failing": 0,
            "coverage_pct": None,
            "failures": [{"test_name": "setup", "error": str(exc), "file": "", "line": 0}],
            "raw_output": str(exc),
            "execution_phase": "INSTALL",
        }
        event_err = make_event(
            "task_error", project_id, f"Pipeline execution failed: {exc}",
            phase="TESTING", agent_name="qa",
        )
        return {
            "current_phase": "TESTING",
            "test_results": failed_result,
            "events": [event_start, event_err],
        }


async def debug_agent_node(state: ProjectState) -> dict:
    """
    Debug Agent — fix failing tests and compilation errors autonomously.

    Loop: debug → test → debug → test (max 5 iterations)

    Input:  state.test_results (failures), state.frontend_files, state.backend_files
    Output: state.debug_patches accumulated, state.debug_attempts incremented
    """
    project_id = state["project_id"]
    attempt = state.get("debug_attempts", 0)

    logger.info(
        "project=%s [debug_agent] attempt %d/%d",
        project_id, attempt + 1, get_settings().debug_max_attempts,
    )

    task_id = await _create_task(
        project_id, TaskType.DEBUG_FIX, "debug",
        {
            "attempt": attempt + 1,
            "failing_tests": len((state.get("test_results") or {}).get("failures", [])),
        },
    )

    await _transition_project(project_id, ProjectStatus.DEBUGGING)
    event_start = make_event(
        "task_start", project_id,
        f"Debug Agent: attempt {attempt + 1}/{get_settings().debug_max_attempts}",
        phase="DEBUGGING", task_type="DEBUG_FIX", agent_name="debug",
        metadata={"attempt": attempt + 1},
    )

    try:
        from app.services.agent_runner import run_debug_agent
        test_results = state.get("test_results") or {}
        debug_result = await run_debug_agent(
            project_id=project_id,
            test_failures=(test_results or {}).get("failures", []),
            raw_output=(test_results or {}).get("raw_output", ""),
            execution_phase=(test_results or {}).get("execution_phase", "TEST"),
            frontend_files=state.get("frontend_files") or [],
            backend_files=state.get("backend_files") or [],
            api_contract=state.get("api_contract"),
            attempt=attempt + 1,
            previous_patches=state.get("debug_patches") or [],
        )
        patches = debug_result.get("patches", [])
        failure_class = debug_result.get("failure_class", "SOURCE_BUG")

        logger.info(
            "project=%s [debug_agent] attempt=%d failure_class=%s patches=%d",
            project_id, attempt + 1, failure_class, len(patches),
        )

        await _complete_task(task_id, {
            "patches_applied": len(patches),
            "failure_class": failure_class,
        })
        event_done = make_event(
            "task_done", project_id,
            f"Debug Agent: {len(patches)} patches applied (class={failure_class})",
            phase="DEBUGGING", task_type="DEBUG_FIX", agent_name="debug",
            metadata={
                "patches": len(patches),
                "attempt": attempt + 1,
                "failure_class": failure_class,
            },
        )
        return {
            "current_phase": "DEBUGGING",
            "debug_attempts": attempt + 1,
            "debug_patches": patches,   # operator.add accumulates
            "test_results": None,       # Clear: will be re-run by test node
            "events": [event_start, event_done],
        }

    except AgentExecutionError as exc:
        logger.error("project=%s [debug_agent] attempt %d failed: %s",
                         project_id, attempt + 1, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Debug Agent failed: {exc}",
            phase="DEBUGGING", agent_name="debug",
        )
        return {
            "current_phase": "DEBUGGING",
            "debug_attempts": attempt + 1,
            "error": str(exc),
            "error_node": "debug",
            "events": [event_start, event_err],
        }
    except Exception as exc:
        logger.exception("project=%s [debug_agent] attempt %d unexpected error: %s",
                         project_id, attempt + 1, exc)
        await _fail_task(task_id, str(exc))
        raise


# ─── TIER 4: Delivery nodes ────────────────────────────────────────────────────

async def docs_agent_node(state: ProjectState) -> dict:
    """
    Docs Agent — generate README, API docs, inline code comments.

    Input:  state.spec, state.api_contract, state.frontend_files, state.backend_files
    Output: state.docs_generated = True
    """
    project_id = state["project_id"]
    logger.info("project=%s [docs_agent] generating documentation", project_id)

    task_id = await _create_task(
        project_id, TaskType.DOC_GENERATE, "docs",
        {
            "frontend_files": len(state.get("frontend_files") or []),
            "backend_files": len(state.get("backend_files") or []),
        },
    )

    await _transition_project(project_id, ProjectStatus.DOCUMENTING)
    event_start = make_event(
        "task_start", project_id, "Docs Agent: generating documentation",
        phase="DOCUMENTING", task_type="DOC_GENERATE", agent_name="docs",
    )

    try:
        from app.services.agent_runner import run_docs_agent
        docs_result = await run_docs_agent(
            project_id=project_id,
            spec=state.get("spec"),
            api_contract=state.get("api_contract"),
            frontend_files=state.get("frontend_files") or [],
            backend_files=state.get("backend_files") or [],
        )
        await _complete_task(task_id, docs_result)
        event_done = make_event(
            "task_done", project_id,
            f"Docs Agent: {docs_result.get('files_written', 0)} doc files generated",
            phase="DOCUMENTING", task_type="DOC_GENERATE", agent_name="docs",
            metadata=docs_result,
        )
        return {
            "current_phase": "DOCUMENTING",
            "docs_generated": True,
            "events": [event_start, event_done],
        }

    except AgentExecutionError as exc:
        logger.error("project=%s [docs_agent] failed: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Docs Agent failed: {exc}",
            phase="DOCUMENTING", agent_name="docs",
        )
        # Docs failure is non-fatal — continue to git commit
        return {
            "current_phase": "DOCUMENTING",
            "docs_generated": False,
            "events": [event_start, event_err],
        }
    except Exception as exc:
        logger.exception("project=%s [docs_agent] unexpected error: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        raise


# ─── TIER 3.5: Local Verification nodes ───────────────────────────────────────

async def start_app_node(state: ProjectState) -> dict:
    """
    Start the generated application inside a Docker container with port mapping.

    Detects the start command from the project's runner (package.json scripts, etc.)
    and launches the app in a new container. The host-mapped port is stored in
    state.local_url for subsequent health check and browser verification.

    Input:  state.frontend_files, state.backend_files
    Output: state.local_url, state.app_container_id
    """
    project_id = state["project_id"]
    logger.info("project=%s [start_app] starting generated application", project_id)

    task_id = await _create_task(
        project_id, TaskType.APP_START, None,
        {"debug_attempt": state.get("debug_attempts", 0)},
    )

    await _transition_project(project_id, ProjectStatus.STARTING)
    event_start = make_event(
        "task_start", project_id, "Starting generated application locally",
        phase="STARTING", task_type="APP_START",
    )

    try:
        from app.services.sandbox_service import _get_sandbox
        import json

        sandbox = _get_sandbox()

        # Detect runner and get start config
        container_id = await sandbox.create_container(project_id)
        try:
            runner = await sandbox._detect_runner(container_id)

            # Read package.json for Node projects to determine start command
            package_json = None
            if runner.name == "node":
                pkg_data = await sandbox._read_file_in_container(
                    container_id, "package.json",
                )
                if pkg_data:
                    try:
                        package_json = json.loads(pkg_data.decode("utf-8"))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        pass

            start_config = runner.get_start_config(package_json=package_json)
        finally:
            await sandbox.destroy_container(container_id)
        if not start_config:
            raise RuntimeError(
                f"Cannot determine start command for {runner.name} project"
            )

        logger.info(
            "project=%s [start_app] detected: cmd='%s' port=%d runner=%s",
            project_id, start_config.command, start_config.port, runner.name,
        )

        # Start the application in a new container with port mapping
        app_info = await sandbox.start_application(
            project_id=project_id,
            start_command=start_config.command,
            internal_port=start_config.port,
        )

        await _complete_task(task_id, {
            "local_url": app_info.local_url,
            "host_port": app_info.host_port,
            "start_command": start_config.command,
        })

        event_done = make_event(
            "task_done", project_id,
            f"Application started at {app_info.local_url}",
            phase="STARTING",
            metadata={
                "local_url": app_info.local_url,
                "host_port": app_info.host_port,
                "internal_port": app_info.internal_port,
                "start_command": start_config.command,
                "runner": runner.name,
            },
        )

        # Register container for TTL cleanup
        from app.services.app_lifecycle_service import register_app_container
        register_app_container(app_info.container_id, project_id)

        return {
            "current_phase": "STARTING",
            "local_url": app_info.local_url,
            "app_container_id": app_info.container_id,
            "app_internal_port": app_info.internal_port,
            "startup_error": None,
            "verification_mode": "LOCAL",
            "events": [event_start, event_done],
        }

    except Exception as exc:
        logger.exception("project=%s [start_app] failed: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Application start failed: {exc}",
            phase="STARTING",
        )
        # Set up for debug loop — treat like a test failure at START phase
        failed_result: TestResult = {
            "passed": False,
            "total": 0,
            "passing": 0,
            "failing": 0,
            "coverage_pct": None,
            "failures": [{"test_name": "app_start", "error": str(exc), "file": "", "line": 0}],
            "raw_output": str(exc),
            "execution_phase": "START",
        }
        return {
            "current_phase": "STARTING",
            "startup_error": str(exc),
            "local_url": None,
            "test_results": failed_result,
            "events": [event_start, event_err],
        }


async def health_check_node(state: ProjectState) -> dict:
    """
    Health check node — polls the locally-started application until it responds.

    Input:  state.local_url, state.app_container_id
    Output: state.startup_error (None if healthy)
    """
    project_id = state["project_id"]
    local_url = state.get("local_url", "")
    app_container_id = state.get("app_container_id")
    internal_port = state.get("app_internal_port")

    # The backend container can't reach the app via localhost:HOST_PORT.
    # We need the Docker network URL: http://app-{id}:{internal_port}
    app_container_name = f"app-{project_id[:12]}"

    if internal_port:
        health_url = f"http://{app_container_name}:{internal_port}"
    else:
        # Fallback: use default port
        health_url = f"http://{app_container_name}:3000"

    logger.info(
        "project=%s [health_check] polling %s (host_url=%s)",
        project_id, health_url, local_url,
    )

    task_id = await _create_task(
        project_id, TaskType.HEALTH_CHECK, None,
        {"local_url": local_url, "health_url": health_url},
    )

    await _transition_project(project_id, ProjectStatus.HEALTH_CHECKING)
    event_start = make_event(
        "task_start", project_id, f"Health checking {health_url}",
        phase="HEALTH_CHECKING", task_type="HEALTH_CHECK",
    )

    try:
        from app.services.health_check_service import check_app_health

        health_result = await check_app_health(
            health_url,
            container_id=app_container_id,
        )

        await _complete_task(task_id, health_result.to_dict())

        if health_result.is_healthy:
            # Also verify host URL (http://localhost:PORT) is accessible
            host_check_ok = True
            if local_url:
                try:
                    import httpx
                    async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as host_client:
                        host_resp = await host_client.get(local_url)
                        if host_resp.status_code >= 400:
                            host_check_ok = False
                            logger.warning(
                                "project=%s host URL %s returned %d",
                                project_id, local_url, host_resp.status_code,
                            )
                        elif len(host_resp.text.strip()) == 0:
                            host_check_ok = False
                            logger.warning(
                                "project=%s host URL %s returned empty content",
                                project_id, local_url,
                            )
                        else:
                            logger.info(
                                "project=%s host URL %s verified OK (HTTP %d, %d bytes)",
                                project_id, local_url, host_resp.status_code, len(host_resp.text),
                            )
                except Exception as exc:
                    logger.warning(
                        "project=%s host URL verification failed: %s (continuing anyway)",
                        project_id, exc,
                    )
                    # Host check failure is non-fatal — Docker-internal check passed

            event_done = make_event(
                "task_done", project_id,
                f"Application healthy at {local_url} ({health_result.response_time_ms:.0f}ms)",
                phase="HEALTH_CHECKING",
                metadata=health_result.to_dict(),
            )
            return {
                "current_phase": "HEALTH_CHECKING",
                "startup_error": None,
                "verification_failure_phase": None,  # Clear any previous failure
                "events": [event_start, event_done],
            }
        else:
            # Unhealthy — will route to debug
            error_msg = health_result.error or "Health check failed"
            event_err = make_event(
                "task_error", project_id, f"Health check failed: {error_msg}",
                phase="HEALTH_CHECKING",
                metadata=health_result.to_dict(),
            )
            # Feed the failure into test_results so debug agent can work with it
            failed_result: TestResult = {
                "passed": False,
                "total": 0,
                "passing": 0,
                "failing": 0,
                "coverage_pct": None,
                "failures": [{
                    "test_name": "health_check",
                    "error": error_msg,
                    "file": "",
                    "line": 0,
                }],
                "raw_output": health_result.container_logs or error_msg,
                "execution_phase": "HEALTH_CHECK",
            }
            return {
                "current_phase": "HEALTH_CHECKING",
                "startup_error": error_msg,
                "test_results": failed_result,
                "browser_status": "UNVERIFIED" if health_result.classification == "HEALTH_INFRA_FAILURE" else None,
                "verification_failure_phase": "HEALTH_CHECK",
                "events": [event_start, event_err],
            }

    except Exception as exc:
        logger.exception("project=%s [health_check] error: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Health check error: {exc}",
            phase="HEALTH_CHECKING",
        )
        failed_result2: TestResult = {
            "passed": False,
            "total": 0,
            "passing": 0,
            "failing": 0,
            "coverage_pct": None,
            "failures": [{"test_name": "health_check", "error": str(exc), "file": "", "line": 0}],
            "raw_output": str(exc),
            "execution_phase": "HEALTH_CHECK",
        }
        return {
            "current_phase": "HEALTH_CHECKING",
            "startup_error": str(exc),
            "test_results": failed_result2,
            "browser_status": "UNVERIFIED",
            "verification_failure_phase": "HEALTH_CHECK",
            "events": [event_start, event_err],
        }


async def browser_test_node(state: ProjectState) -> dict:
    """
    Browser verification node — runs Playwright E2E tests against the local app.

    Input:  state.local_url, state.architecture (for browser_tests field)
    Output: state.browser_test_results
    """
    project_id = state["project_id"]
    local_url = state.get("local_url", "")
    app_container_id = state.get("app_container_id")

    logger.info(
        "project=%s [browser_test] running E2E verification against %s",
        project_id, local_url,
    )

    task_id = await _create_task(
        project_id, TaskType.BROWSER_TEST, None,
        {"local_url": local_url},
    )

    await _transition_project(project_id, ProjectStatus.BROWSER_TESTING)
    event_start = make_event(
        "task_start", project_id, f"Browser E2E verification: {local_url}",
        phase="BROWSER_TESTING", task_type="BROWSER_TEST",
    )

    try:
        from app.services.browser_test_service import run_browser_verification

        # Extract acceptance tests from architecture if present
        architecture = state.get("architecture") or {}
        acceptance_tests = architecture.get("browser_tests")

        # Derive app container name and internal port from sandbox
        app_container_name = f"app-{project_id[:12]}"
        internal_port = None
        try:
            from app.services.sandbox_service import _get_sandbox
            sandbox = _get_sandbox()
            app_info = sandbox.get_app_container_info(project_id)
            if app_info:
                internal_port = app_info.internal_port
        except Exception:
            pass

        browser_result = await run_browser_verification(
            project_id=project_id,
            local_url=local_url,
            acceptance_tests=acceptance_tests,
            app_container_name=app_container_name,
            internal_port=internal_port,
        )

        result_dict = browser_result.to_dict()
        await _complete_task(task_id, result_dict)

        if browser_result.passed:
            event_done = make_event(
                "task_done", project_id,
                f"Browser E2E: PASSED ({browser_result.passing_tests}/{browser_result.total_tests} tests)",
                phase="BROWSER_TESTING",
                metadata=result_dict,
            )
            return {
                "current_phase": "BROWSER_TESTING",
                "browser_test_results": result_dict,
                "browser_status": "PASSED",
                "verification_failure_phase": None,  # Clear any previous failure
                "events": [event_start, event_done],
            }
        else:
            error_msg = browser_result.error or "Browser test failed"
            event_err = make_event(
                "task_error", project_id, f"Browser E2E: FAILED — {error_msg}",
                phase="BROWSER_TESTING",
                metadata=result_dict,
            )
            # Feed into test_results for debug agent
            failed_result: TestResult = {
                "passed": False,
                "total": browser_result.total_tests,
                "passing": browser_result.passing_tests,
                "failing": browser_result.failing_tests,
                "coverage_pct": None,
                "failures": [
                    {
                        "test_name": f"browser:{tr.get('id', 'unknown')}",
                        "error": tr.get("error", ""),
                        "file": "",
                        "line": 0,
                    }
                    for tr in browser_result.test_results
                    if not tr.get("passed", True)
                ] or [{"test_name": "browser_smoke", "error": error_msg, "file": "", "line": 0}],
                "raw_output": browser_result.container_stdout[:5000] if browser_result.container_stdout else error_msg,
                "execution_phase": "BROWSER_TEST",
            }
            # Set browser_status and verification_failure_phase based on classification
            classification = browser_result.classification
            if classification == "BROWSER_APP_FAILURE":
                browser_status = None  # Will be set after debug/recovery
                verification_failure_phase = "BROWSER_TEST"
            else:
                # BROWSER_INFRA_FAILURE
                browser_status = "UNVERIFIED"
                verification_failure_phase = None  # Not app's fault, don't debug

            return {
                "current_phase": "BROWSER_TESTING",
                "browser_test_results": result_dict,
                "browser_status": browser_status,
                "verification_failure_phase": verification_failure_phase,
                "test_results": failed_result,
                "events": [event_start, event_err],
            }

    except Exception as exc:
        logger.exception("project=%s [browser_test] error: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Browser test error: {exc}",
            phase="BROWSER_TESTING",
        )
        failed_result2: TestResult = {
            "passed": False,
            "total": 0,
            "passing": 0,
            "failing": 0,
            "coverage_pct": None,
            "failures": [{"test_name": "browser_setup", "error": str(exc), "file": "", "line": 0}],
            "raw_output": str(exc),
            "execution_phase": "BROWSER_TEST",
        }
        return {
            "current_phase": "BROWSER_TESTING",
            "browser_test_results": {"passed": False, "error": str(exc), "classification": "BROWSER_INFRA_FAILURE"},
            "browser_status": "UNVERIFIED",
            "verification_failure_phase": None,
            "test_results": failed_result2,
            "events": [event_start, event_err],
        }


async def delivery_router_node(state: ProjectState) -> dict:
    """
    Passthrough node — emits a routing event.
    Required because LangGraph conditional_edges needs a source node.
    This node runs AFTER browser tests pass and BEFORE GitHub/deploy routing.
    """
    project_id = state["project_id"]
    logger.info(
        "project=%s [delivery_router] local verification complete, routing delivery",
        project_id,
    )

    event = make_event(
        "phase_change", project_id,
        "Local verification passed — routing to delivery",
        phase="DOCUMENTING",
        metadata={
            "verification_mode": state.get("verification_mode", "LOCAL"),
            "local_url": state.get("local_url"),
        },
    )
    from app.services.delivery_credentials import integration_flags
    return {
        **await integration_flags(state["user_id"]),
        "current_phase": "DOCUMENTING",
        "events": [event],
    }


async def git_commit_node(state: ProjectState) -> dict:
    """
    Git Agent — push code to GitHub repository.

    Input:  state.frontend_files, state.backend_files
    Output: state.github_url
    """
    project_id = state["project_id"]
    logger.info("project=%s [git_commit] committing and pushing", project_id)

    task_id = await _create_task(
        project_id, TaskType.GIT_COMMIT, "deploy",
        {
            "files": (
                (state.get("frontend_files") or []) + (state.get("backend_files") or [])
            ),
        },
    )

    await _transition_project(project_id, ProjectStatus.COMMITTING)
    event_start = make_event(
        "task_start", project_id, "Committing code to GitHub",
        phase="COMMITTING", task_type="GIT_COMMIT", agent_name="deploy",
    )

    try:
        from app.services.github_service import commit_and_push
        from app.services.delivery_credentials import owner_token
        result = await commit_and_push(
            github_token=await owner_token(state["user_id"], "github"),
            project_id=project_id,
            spec=state.get("spec"),
            frontend_files=state.get("frontend_files") or [],
            backend_files=state.get("backend_files") or [],
        )
        from app.db.repositories.project import ProjectRepository
        from app.db.session import async_session_factory
        async with async_session_factory.begin() as db:
            await ProjectRepository(db).update(uuid.UUID(project_id), github_url=result["github_url"])
        await _complete_task(task_id, result)
        event_done = make_event(
            "task_done", project_id,
            f"Code committed: {result.get('github_url')}",
            phase="COMMITTING", agent_name="deploy",
            metadata=result,
        )
        return {
            "current_phase": "COMMITTING",
            "github_repo_name": result["repo_name"],
            "github_repo_id": result["repo_id"],
            "github_ref": result["branch"],
            "github_sha": result["commit_sha"],
            "github_url": result.get("github_url"),
            "active_task_ids": {"git": task_id},
            "events": [event_start, event_done],
        }

    except Exception as exc:
        logger.exception("project=%s [git_commit] failed: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Git commit failed: {exc}",
            phase="COMMITTING", agent_name="deploy",
        )
        return {
            "current_phase": "FAILED",
            "error": str(exc),
            "error_node": "git_commit",
            "events": [event_start, event_err],
        }


async def deploy_node(state: ProjectState) -> dict:
    """
    Deploy Agent — trigger Vercel deployment.

    This node is wrapped by interrupt_before=["deploy"] in the compiled graph,
    so a human approval step is injected BEFORE this node executes.

    Input:  state.github_url, state.github_repo_name
    Output: state.deployment_url
    """
    project_id = state["project_id"]
    logger.info("project=%s [deploy] triggering Vercel deployment", project_id)

    task_id = await _create_task(
        project_id, TaskType.DEPLOY, "deploy",
        {
            "github_url": state.get("github_url"),
            "repo_name": state.get("github_repo_name"),
        },
    )

    await _transition_project(project_id, ProjectStatus.DEPLOYING)
    event_start = make_event(
        "task_start", project_id, "Deploy Agent: triggering Vercel deployment",
        phase="DEPLOYING", task_type="DEPLOY", agent_name="deploy",
        metadata={"github_url": state.get("github_url")},
    )

    try:
        from app.services.deployment_service import deploy_to_vercel
        from app.services.delivery_credentials import owner_token
        result = await deploy_to_vercel(
            vercel_token=await owner_token(state["user_id"], "vercel"),
            repo_id=state.get("github_repo_id"),
            ref=state.get("github_ref", "main"),
            sha=state.get("github_sha"),
            project_id=project_id,
            github_url=state.get("github_url"),
            repo_name=state.get("github_repo_name"),
            spec=state.get("spec"),
        )
        if result.get("status") != "READY" or not result.get("deployment_url"):
            raise RuntimeError(result.get("error") or "Deployment did not reach READY")
        await _complete_task(task_id, result)
        event_done = make_event(
            "task_done", project_id,
            f"Deployment complete: {result.get('deployment_url')}",
            phase="DEPLOYING", agent_name="deploy",
            metadata=result,
        )
        return {
            "current_phase": "DEPLOYING",
            "deployment_url": result.get("deployment_url"),
            "human_approval_required": False,  # Clear flag after deploy
            "events": [event_start, event_done],
        }

    except Exception as exc:
        logger.exception("project=%s [deploy] failed: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Deployment failed: {exc}",
            phase="DEPLOYING", agent_name="deploy",
        )
        return {
            "current_phase": "FAILED",
            "error": str(exc),
            "error_node": "deploy",
            "events": [event_start, event_err],
        }


# ─── TIER 5: Post-Deployment monitoring ───────────────────────────────────────

async def monitor_node(state: ProjectState) -> dict:
    """
    Post-Deploy Monitor Agent — health checks and smoke tests on live URL.

    Input:  state.deployment_url, state.api_contract
    Output: state.health_status ("HEALTHY" | "UNHEALTHY")
    """
    project_id = state["project_id"]
    deployment_url = state.get("deployment_url", "")

    logger.info(
        "project=%s [monitor] health checking %s (fix_attempt=%d)",
        project_id, deployment_url, state.get("post_deploy_fix_attempts", 0),
    )

    task_id = await _create_task(
        project_id, TaskType.POST_DEPLOY_MONITOR, "monitor",
        {
            "deployment_url": deployment_url,
            "fix_attempt": state.get("post_deploy_fix_attempts", 0),
        },
    )

    await _transition_project(project_id, ProjectStatus.MONITORING)
    event_start = make_event(
        "task_start", project_id,
        f"Monitor Agent: health checking {deployment_url}",
        phase="MONITORING", task_type="POST_DEPLOY_MONITOR", agent_name="monitor",
    )

    try:
        from app.services.monitoring_service import run_health_checks
        health_result = await run_health_checks(
            project_id=project_id,
            deployment_url=deployment_url,
            api_contract=state.get("api_contract"),
        )
        is_healthy = health_result.get("is_healthy", False)
        await _complete_task(task_id, health_result)

        if is_healthy:
            await _transition_project(project_id, ProjectStatus.COMPLETE)

        event_done = make_event(
            "task_done", project_id,
            f"Health check: {'HEALTHY' if is_healthy else 'UNHEALTHY'}",
            phase="MONITORING", agent_name="monitor",
            metadata=health_result,
        )
        return {
            "current_phase": "MONITORING",
            "health_status": "HEALTHY" if is_healthy else "UNHEALTHY",
            "post_deploy_issues": health_result.get("issues") or [],
            "events": [event_start, event_done],
        }

    except Exception as exc:
        logger.exception("project=%s [monitor] health check failed: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Health check failed: {exc}",
            phase="MONITORING", agent_name="monitor",
        )
        return {
            "current_phase": "MONITORING",
            "health_status": "UNHEALTHY",
            "post_deploy_issues": [{"error": str(exc)}],
            "events": [event_start, event_err],
        }


async def post_deploy_debug_node(state: ProjectState) -> dict:
    """
    Post-deploy Debug Agent — fix runtime issues detected by Monitor Agent.

    Reuses the Debug Agent logic but triggered by post-deploy issues
    rather than test failures.

    Input:  state.post_deploy_issues, state.deployment_url
    Output: state.post_deploy_fix_attempts incremented, triggers re-test
    """
    project_id = state["project_id"]
    fix_attempt = state.get("post_deploy_fix_attempts", 0)

    logger.info(
        "project=%s [post_deploy_debug] fix attempt %d/%d",
        project_id, fix_attempt + 1, get_settings().post_deploy_max_fix_attempts,
    )

    task_id = await _create_task(
        project_id, TaskType.POST_DEPLOY_DEBUG, "debug",
        {
            "fix_attempt": fix_attempt + 1,
            "issues": state.get("post_deploy_issues") or [],
        },
    )

    event_start = make_event(
        "task_start", project_id,
        f"Post-deploy debug: attempt {fix_attempt + 1}/{get_settings().post_deploy_max_fix_attempts}",
        phase="DEBUGGING", task_type="POST_DEPLOY_DEBUG", agent_name="debug",
    )

    try:
        from app.services.agent_runner import run_debug_agent
        patches = await run_debug_agent(
            project_id=project_id,
            test_failures=[],
            post_deploy_issues=state.get("post_deploy_issues") or [],
            frontend_files=state.get("frontend_files") or [],
            backend_files=state.get("backend_files") or [],
            api_contract=state.get("api_contract"),
            attempt=fix_attempt + 1,
        )
        await _complete_task(task_id, {"patches_applied": len(patches)})
        event_done = make_event(
            "task_done", project_id,
            f"Post-deploy patches applied: {len(patches)}",
            phase="DEBUGGING", agent_name="debug",
            metadata={"patches": len(patches)},
        )
        return {
            "post_deploy_fix_attempts": fix_attempt + 1,
            "debug_patches": patches,
            "health_status": "PENDING",   # Will be re-checked by monitor
            "events": [event_start, event_done],
        }

    except AgentExecutionError as exc:
        logger.error("project=%s [post_deploy_debug] failed: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        event_err = make_event(
            "task_error", project_id, f"Post-deploy debug failed: {exc}",
            phase="DEBUGGING", agent_name="debug",
        )
        return {
            "post_deploy_fix_attempts": fix_attempt + 1,
            "events": [event_start, event_err],
        }
    except Exception as exc:
        logger.exception("project=%s [post_deploy_debug] unexpected error: %s", project_id, exc)
        await _fail_task(task_id, str(exc))
        raise


# ─── Terminal nodes ────────────────────────────────────────────────────────────

async def needs_review_node(state: ProjectState) -> dict:
    from app.db.session import async_session_factory
    from app.db.repositories.project import ProjectRepository

    reason = state.get("rejection_reason") or "Generated artifacts require manual review"
    async with async_session_factory.begin() as db:
        await ProjectRepository(db).update(
            uuid.UUID(state["project_id"]), status=ProjectStatus.NEEDS_REVIEW,
            current_phase="NEEDS_REVIEW", error_message=reason,
        )
    return {"current_phase": "NEEDS_REVIEW", "events": [make_event(
        "phase_change", state["project_id"], reason, phase="NEEDS_REVIEW",
    )]}


async def fail_project_node(state: ProjectState) -> dict:
    """
    Terminal failure node — called when max retries are exhausted.
    Marks the project FAILED in DB and emits final failure event.
    """
    project_id = state["project_id"]
    reason = state.get("error") or "Max retries exhausted"

    logger.error("project=%s FAILED: %s", project_id, reason)
    from app.db.session import async_session_factory
    from app.db.repositories.project import ProjectRepository
    async with async_session_factory.begin() as db:
        await ProjectRepository(db).mark_failed(uuid.UUID(project_id), reason)

    event = make_event(
        "phase_change", project_id,
        f"Project FAILED: {reason}",
        phase="FAILED",
        metadata={
            "reason": reason,
            "error_node": state.get("error_node"),
            "debug_attempts": state.get("debug_attempts", 0),
            "review_cycles": state.get("review_cycles", 0),
        },
    )
    return {
        "current_phase": "FAILED",
        "events": [event],
    }


async def complete_project_node(state: ProjectState) -> dict:
    """
    Terminal success node — marks project COMPLETE and emits summary event.

    Persists local verification fields and deployment URLs to DB.
    """
    project_id = state["project_id"]
    local_url = state.get("local_url")
    verification_mode = state.get("verification_mode", "LOCAL")
    deployment_url = state.get("deployment_url")
    browser_test_results = state.get("browser_test_results")
    browser_status = state.get("browser_status")

    logger.info(
        "project=%s COMPLETE ✓ verification_mode=%s browser_status=%s local_url=%s deploy_url=%s",
        project_id, verification_mode, browser_status, local_url, deployment_url,
    )

    from app.db.session import async_session_factory
    from app.db.repositories.project import ProjectRepository
    from datetime import datetime, timezone

    fields = {key: state[key] for key in (
        "github_url", "deployment_url", "local_url", "verification_mode", "browser_test_results", "browser_status",
    ) if state.get(key) is not None}
    async with async_session_factory.begin() as db:
        await ProjectRepository(db).update(
            uuid.UUID(project_id), status=ProjectStatus.COMPLETE, current_phase="COMPLETE",
            completed_at=datetime.now(timezone.utc), **fields,
        )

    event = make_event(
        "phase_change", project_id,
        "Project COMPLETE",
        phase="COMPLETE",
        metadata={
            "deployment_url": deployment_url,
            "github_url": state.get("github_url"),
            "local_url": local_url,
            "verification_mode": verification_mode,
            "browser_status": browser_status,
            "total_review_cycles": state.get("review_cycles", 0),
            "total_debug_attempts": state.get("debug_attempts", 0),
            "total_files": (
                len(state.get("frontend_files") or []) +
                len(state.get("backend_files") or [])
            ),
        },
    )
    return {
        "current_phase": "COMPLETE",
        "browser_status": browser_status,
        "events": [event],
    }
