"""
Graph routing functions — all conditional edge logic lives here.

Architecture reference: Section 4.3 — Routing Functions

Design principles:
- All routing functions are PURE: they only read state, never mutate it.
- Every routing function has exhaustive returns — no implicit fall-through.
- Limits come from app.config so they can be adjusted at runtime without
  a code deployment.
"""

from __future__ import annotations

import logging
from typing import Literal

from app.config import get_settings
from app.orchestrator.state import ProjectState, ReviewState

logger = logging.getLogger(__name__)


# ─── LLM Preflight routing ─────────────────────────────────────────────────────

def route_after_preflight(
    state: ProjectState,
) -> Literal["available", "needs_approval", "fail"]:
    """
    Decision gate after the LLM preflight node.

    Routes based on preflight_llm_node output:
    - "available":       Model passed preflight → proceed to plan
    - "needs_approval":  USER_SELECTED model unavailable, alternatives exist
                         → interrupt at llm_approval_gate for user decision
    - "fail":            No models available (AUTO) or no alternatives
                         (USER_SELECTED) → terminal failure
    """
    phase = state.get("current_phase", "")

    if phase == "WAITING_FOR_LLM_APPROVAL":
        return "needs_approval"

    if phase == "FAILED":
        return "fail"

    # Default: preflight passed (current_phase still SUBMITTED or unchanged)
    return "available"


# ─── Planning routing ──────────────────────────────────────────────────────────

def route_after_plan(
    state: ProjectState,
) -> Literal["success", "fail"]:
    """
    Decision gate after the Spec Agent (plan node).
    If the agent fails or returns an error, route directly to fail_project.
    """
    if state.get("current_phase") == "FAILED" or state.get("error"):
        return "fail"
    return "success"


# ─── Review Council routing ────────────────────────────────────────────────────

def route_after_review(
    state: ProjectState,
) -> Literal["approve", "reject", "max_cycles"]:
    """
    Decision gate after Review Council runs consensus.

    Priority order:
    1. If review_cycles >= max → force proceed (prevent infinite loop)
    2. If consensus APPROVE → continue to testing
    3. Otherwise → REJECT → apply_feedback → re-review
    """
    settings = get_settings()
    max_cycles: int = settings.review_max_cycles

    decision = state.get("consensus_decision", "PENDING")
    if decision == "APPROVE":
        return "approve"
    if decision == "PENDING" or state["review_cycles"] >= max_cycles:
        return "max_cycles"

    logger.info(
        "project=%s review_cycle=%d consensus=REJECT score=%.1f",
        state["project_id"],
        state["review_cycles"],
        state.get("consensus_score") or 0.0,
    )
    return "reject"


# ─── Artifact validation routing ───────────────────────────────────────────────

MAX_REMEDIATION_CYCLES: int = 2


def route_after_validation(
    state: ProjectState,
) -> Literal["pass", "remediate", "needs_review"]:
    """
    Decision gate after ``validate_artifacts`` node.

    Priority order:
    1. If validation passed → proceed to review_council
    2. If remediation cycles are exhausted, request human review
    3. Otherwise → remediate → re-dispatch code agents
    """
    validation = state.get("validation_result")

    if not validation or "passed" not in validation:
        return "needs_review"
    if validation["passed"] is True:
        return "pass"

    # Check remediation cycle limit
    remediation_cycles = state.get("remediation_cycles", 0)
    if remediation_cycles >= MAX_REMEDIATION_CYCLES:
        logger.warning(
            "project=%s reached max remediation cycles (%d), manual review required",
            state["project_id"],
            MAX_REMEDIATION_CYCLES,
        )
        return "needs_review"

    logger.info(
        "project=%s validation FAILED (cycle %d/%d) — routing to remediation",
        state["project_id"],
        remediation_cycles,
        MAX_REMEDIATION_CYCLES,
    )
    return "remediate"


# ─── Testing / debug routing ───────────────────────────────────────────────────

def route_after_test(
    state: ProjectState,
) -> Literal["pass", "fail", "max_retries", "restart_verification"]:
    """
    Decision gate after QA test execution.

    Priority order:
    1. If tests passed AND verification_failure_phase is set
       → route back to start_app (restart verification pipeline)
    2. If tests passed (no verification failure pending)
       → continue to documentation
    3. If debug_attempts >= max → escalate (prevents infinite debug loop)
    4. Otherwise → debug → re-test
    """
    settings = get_settings()
    max_retries: int = settings.debug_max_attempts

    test_results = state.get("test_results")

    if test_results and test_results.get("passed"):
        # Check if we were debugging a verification failure
        # If so, re-run the verification pipeline instead of going to docs
        verification_failure = state.get("verification_failure_phase")
        if verification_failure:
            logger.info(
                "project=%s tests PASSED after %s failure — restarting verification",
                state["project_id"],
                verification_failure,
            )
            return "restart_verification"

        logger.info(
            "project=%s tests PASSED (passing=%d total=%d coverage=%.1f%%)",
            state["project_id"],
            test_results.get("passing", 0),
            test_results.get("total", 0),
            test_results.get("coverage_pct") or 0.0,
        )
        return "pass"

    if state["debug_attempts"] >= max_retries:
        logger.error(
            "project=%s exhausted debug retries (%d), escalating",
            state["project_id"],
            max_retries,
        )
        return "max_retries"

    logger.info(
        "project=%s tests FAILED attempt=%d/%d",
        state["project_id"],
        state["debug_attempts"],
        max_retries,
    )
    return "fail"


# ─── Post-deployment monitoring routing ───────────────────────────────────────

def route_after_monitoring(
    state: ProjectState,
) -> Literal["healthy", "unhealthy", "max_post_deploy_fixes"]:
    """
    Decision gate after post-deployment health check.

    Priority order:
    1. If healthy → COMPLETE
    2. If post_deploy_fix_attempts >= max → accept imperfect deploy
    3. Otherwise → post_deploy_debug → re-test → re-deploy
    """
    settings = get_settings()
    max_fixes: int = settings.post_deploy_max_fix_attempts

    if state.get("health_status") == "HEALTHY":
        logger.info(
            "project=%s deployment HEALTHY at %s",
            state["project_id"],
            state.get("deployment_url"),
        )
        return "healthy"

    if state["post_deploy_fix_attempts"] >= max_fixes:
        logger.warning(
            "project=%s exhausted post-deploy fix attempts (%d), accepting deploy",
            state["project_id"],
            max_fixes,
        )
        return "max_post_deploy_fixes"

    logger.info(
        "project=%s deployment UNHEALTHY, triggering post-deploy debug (attempt %d/%d)",
        state["project_id"],
        state["post_deploy_fix_attempts"] + 1,
        max_fixes,
    )
    return "unhealthy"


# ─── Local verification routing ───────────────────────────────────────────────

def route_delivery(
    state: ProjectState,
) -> Literal["local", "github"]:
    """
    Decision gate after local verification passes (browser tests pass).
    Routes to GitHub commit/push if configured, else directly to complete.

    The LOCAL verification always runs first (start → health → browser).
    This router handles the DELIVERY step after verification succeeds.
    """
    if state.get("github_enabled"):
        logger.info(
            "project=%s GitHub configured — routing to git_commit",
            state["project_id"],
        )
        return "github"

    logger.info(
        "project=%s no GitHub configured — routing to complete",
        state["project_id"],
    )
    return "local"


def route_after_commit(
    state: ProjectState,
) -> Literal["deploy", "complete", "fail"]:
    """
    Decision gate after git commit/push.
    If Vercel is configured, deploy. Otherwise complete immediately.
    """
    if state.get("error_node") == "git_commit":
        return "fail"
    if state.get("vercel_enabled"):
        logger.info(
            "project=%s Vercel configured — routing to deploy",
            state["project_id"],
        )
        return "deploy"

    logger.info(
        "project=%s no Vercel configured — routing to complete",
        state["project_id"],
    )
    return "complete"


def route_after_health_check(
    state: ProjectState,
) -> Literal["healthy", "app_failure", "infra_failure"]:
    """
    Decision gate after health check on locally-started application.

    HEALTH_PASS        → "healthy"       → browser_test
    HEALTH_APP_FAILURE → "app_failure"   → debug (app has a bug)
    HEALTH_INFRA_FAILURE → "infra_failure" → complete (UNVERIFIED)
    """
    startup_error = state.get("startup_error")
    if not startup_error:
        local_url = state.get("local_url")
        if local_url:
            logger.info(
                "project=%s health check passed at %s — routing to browser_test",
                state["project_id"], local_url,
            )
            return "healthy"

    # Determine classification from test_results metadata if available
    test_results = state.get("test_results") or {}
    execution_phase = test_results.get("execution_phase", "")

    # Container crashed or app didn't start = APP_FAILURE
    if "Container exited" in (startup_error or "") or execution_phase == "HEALTH_CHECK":
        logger.info(
            "project=%s health check APP_FAILURE: %s — routing to debug",
            state["project_id"], (startup_error or "")[:100],
        )
        return "app_failure"

    # Default to infra failure (network, Docker config issues)
    logger.info(
        "project=%s health check INFRA_FAILURE: %s — routing to complete (UNVERIFIED)",
        state["project_id"], (startup_error or "no local_url")[:100],
    )
    return "infra_failure"


def route_after_browser_test(
    state: ProjectState,
) -> Literal["pass", "app_failure", "infra_failure"]:
    """
    Decision gate after browser E2E verification.

    BROWSER_PASS         → "pass"          → delivery_router
    BROWSER_APP_FAILURE  → "app_failure"   → debug (generated app has a bug)
    BROWSER_INFRA_FAILURE → "infra_failure" → complete (UNVERIFIED)
    """
    browser_results = state.get("browser_test_results") or {}
    classification = browser_results.get("classification", "BROWSER_INFRA_FAILURE")

    if classification == "BROWSER_PASS" and browser_results.get("passed"):
        logger.info(
            "project=%s browser test PASSED (%d/%d tests)",
            state["project_id"],
            browser_results.get("passing_tests", 0),
            browser_results.get("total_tests", 0),
        )
        return "pass"

    if classification == "BROWSER_APP_FAILURE":
        logger.info(
            "project=%s browser test APP_FAILURE: %s — routing to debug",
            state["project_id"],
            browser_results.get("error", "unknown"),
        )
        return "app_failure"

    # BROWSER_INFRA_FAILURE (or unknown) — not the app's fault
    logger.info(
        "project=%s browser test INFRA_FAILURE: %s — routing to complete (UNVERIFIED)",
        state["project_id"],
        browser_results.get("error", "unknown"),
    )
    return "infra_failure"


# ─── Architecture inspection helpers ───────────────────────────────────────────

# Re-export from state.py — the canonical location for needs_backend.
# Lives in state.py so it can be imported without triggering the heavy
# orchestrator → graph → checkpoint import chain.
from app.orchestrator.state import needs_backend as _needs_backend


# ─── Code generation fan-out ───────────────────────────────────────────────────

def fan_out_code_gen(state: ProjectState) -> list:
    """
    Fan-out function: after Architect completes (or after apply_feedback),
    dispatch code-gen agents in PARALLEL using LangGraph Send() API.

    Returns a list of Send objects consumed by LangGraph's parallel
    branch executor.

    Architecture-aware: backend is only dispatched when the Architect Agent
    specified a backend framework.  Frontend is always dispatched.

    Only the fields required by code-gen agents are forwarded — accumulated
    events, debug_patches, and other heavy lists are stripped to avoid
    unbounded memory duplication across parallel branches.
    """
    from langgraph.constants import Send  # local import to avoid circular deps

    project_id = state["project_id"]
    needs_be = _needs_backend(state)

    logger.info(
        "project=%s fanning out to code-gen agents (parallel): frontend=%s backend=%s",
        project_id, True, needs_be,
    )

    # Only forward fields the code-gen agents need
    code_gen_state = {
        "project_id": project_id,
        "user_id": state.get("user_id", ""),
        "user_prompt": state["user_prompt"],
        "thread_id": state.get("thread_id", ""),
        "current_phase": state.get("current_phase", "CODING"),
        "spec": state.get("spec"),
        "architecture": state.get("architecture"),
        "api_contract": state.get("api_contract"),
        "file_tree": state.get("file_tree"),
        "review_findings": state.get("review_findings", []),
        "review_cycles": state.get("review_cycles", 0),
        # Code-gen outputs — start empty for each agent
        "frontend_files": [],
        "backend_files": [],
        # Minimal bookkeeping (no events, debug_patches, etc.)
        "active_task_ids": state.get("active_task_ids", {}),
    }

    sends = [Send("frontend", {**code_gen_state})]

    if needs_be:
        sends.append(Send("backend", {**code_gen_state}))

    return sends


# ─── Review Council fan-out ────────────────────────────────────────────────────

def fan_out_review_council(state: ReviewState) -> list:
    """
    Fan-out function: dispatch all 4 review agents in PARALLEL.
    Each agent runs with an isolated context copy — anti-sycophancy measure.

    Only the fields required by review agents are forwarded — events and
    other accumulated lists are stripped.

    Returns a list of Send objects.
    """
    from langgraph.constants import Send

    logger.info(
        "project=%s fanning out to review council (4 agents parallel, cycle=%d)",
        state["project_id"],
        state["review_cycles"],
    )

    # Only forward fields the review agents need
    review_state = {
        "project_id": state["project_id"],
        "user_prompt": state.get("user_prompt", ""),
        "spec": state.get("spec"),
        "architecture": state.get("architecture"),
        "api_contract": state.get("api_contract"),
        "frontend_files": state.get("frontend_files", []),
        "backend_files": state.get("backend_files", []),
        "review_cycles": state.get("review_cycles", 0),
        "active_task_ids": state.get("active_task_ids", {}),
        # Fresh accumulator for each agent — no pre-existing findings
        "review_findings": [],
        "consensus_decision": None,
        "consensus_score": None,
        "rejection_reason": None,
        # Empty events — each agent generates its own
        "events": [],
    }

    # Each agent receives its own copy so they can't see each other's output
    return [
        Send("reviewer_agent", {**review_state}),
        Send("qa_agent",       {**review_state}),
        Send("security_agent", {**review_state}),
        Send("devops_agent",   {**review_state}),
    ]


# ─── Human approval gate ───────────────────────────────────────────────────────

def route_human_approval(
    state: ProjectState,
) -> Literal["approved", "rejected"]:
    """
    Decision gate at the interrupt_before=["deploy"] human approval checkpoint.

    When the graph is resumed via the /api/v1/projects/{id}/approve endpoint,
    this function reads the human_approval_required flag set by the resume handler.
    - human_approval_required=False  → user approved → proceed to deploy
    - human_approval_required=True   → user rejected → mark failed
    """
    if state.get("human_approval_required", True):
        # Still waiting or explicitly rejected
        logger.info("project=%s deployment awaiting or rejected by human", state["project_id"])
        return "rejected"

    logger.info("project=%s deployment approved by human", state["project_id"])
    return "approved"


# ─── Error routing ─────────────────────────────────────────────────────────────

def route_on_error(
    state: ProjectState,
) -> Literal["recover", "fail"]:
    """
    Generic error gate: attempt recovery if error is transient,
    else hard-fail the project.

    Heuristic: if an error message is set but debug_attempts < max,
    attempt recovery. Otherwise, terminate.
    """
    settings = get_settings()
    if state.get("error") and state["debug_attempts"] < settings.debug_max_attempts:
        logger.warning(
            "project=%s transient error, attempting recovery: %s",
            state["project_id"],
            state["error"],
        )
        return "recover"
    return "fail"
