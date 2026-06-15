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

    if state["review_cycles"] >= max_cycles:
        logger.warning(
            "project=%s reached max review cycles (%d), forcing proceed",
            state["project_id"],
            max_cycles,
        )
        return "max_cycles"

    decision = state.get("consensus_decision", "PENDING")
    if decision == "APPROVE":
        return "approve"

    logger.info(
        "project=%s review_cycle=%d consensus=REJECT score=%.1f",
        state["project_id"],
        state["review_cycles"],
        state.get("consensus_score") or 0.0,
    )
    return "reject"


# ─── Testing / debug routing ───────────────────────────────────────────────────

def route_after_test(
    state: ProjectState,
) -> Literal["pass", "fail", "max_retries"]:
    """
    Decision gate after QA test execution.

    Priority order:
    1. If tests passed → continue to documentation
    2. If debug_attempts >= max → escalate (prevents infinite debug loop)
    3. Otherwise → debug → re-test
    """
    settings = get_settings()
    max_retries: int = settings.debug_max_attempts

    test_results = state.get("test_results")

    if test_results and test_results.get("passed"):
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


# ─── Code generation fan-out ───────────────────────────────────────────────────

def fan_out_code_gen(state: ProjectState) -> list:
    """
    Fan-out function: after Architect completes, dispatch Frontend and
    Backend agents to run in PARALLEL using LangGraph Send() API.

    Returns a list of Send objects consumed by LangGraph's parallel
    branch executor.
    """
    from langgraph.constants import Send  # local import to avoid circular deps

    logger.info(
        "project=%s fanning out to frontend + backend agents (parallel)",
        state["project_id"],
    )
    return [
        Send("frontend", {**state}),
        Send("backend",  {**state}),
    ]


# ─── Review Council fan-out ────────────────────────────────────────────────────

def fan_out_review_council(state: ReviewState) -> list:
    """
    Fan-out function: dispatch all 4 review agents in PARALLEL.
    Each agent runs with an isolated context copy — anti-sycophancy measure.

    Returns a list of Send objects.
    """
    from langgraph.constants import Send

    logger.info(
        "project=%s fanning out to review council (4 agents parallel, cycle=%d)",
        state["project_id"],
        state["review_cycles"],
    )

    # Each agent receives its own state copy so they can't see each other's output
    return [
        Send("reviewer_agent", {**state, "review_findings": []}),
        Send("qa_agent",       {**state, "review_findings": []}),
        Send("security_agent", {**state, "review_findings": []}),
        Send("devops_agent",   {**state, "review_findings": []}),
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
