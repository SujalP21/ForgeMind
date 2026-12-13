"""
Typed state definitions for the LangGraph orchestration layer.

Architecture reference: Section 4.1 — Graph State Definition

Design rules:
- All fields must be JSON-serialisable (PostgreSQL checkpoint storage).
- Parallel-accumulated fields use bounded reducers — not bare operator.add —
  so checkpoint payload cannot grow without limit across retry loops.
- UUIDs stored as str to avoid JSON serialisation issues.

Bounds rationale (worst-case project with max loops):
  Events:          3 review × (4 agents × 2 events) + 5 debug × 2 + delivery = ~50 events
                   capped at MAX_EVENTS (500) to accommodate burst + slack.
  Review findings: 4 agents × ~10 findings × 3 cycles = 120 max
                   capped at MAX_REVIEW_FINDINGS (200) per cycle merge.
  Debug patches:   5 loops × ~5 patches = 25 max; capped at MAX_DEBUG_PATCHES (50).
  Post-deploy:     2 fix cycles × ~5 issues = 10 max; capped at MAX_POST_DEPLOY_ISSUES (20).
  Frontend/Backend files: replaced each cycle — use last-write-wins, not accumulation.
"""

from __future__ import annotations

import operator
import uuid
from datetime import datetime
from typing import Annotated, Any, Literal, TypedDict

# ─── Retention caps ──────────────────────────────────────────────────────────
# All caps are intentionally large — they are safety nets, not target sizes.
MAX_EVENTS:           int = 500    # WebSocket event history per project run
MAX_REVIEW_FINDINGS:  int = 200    # Total findings across all agents & cycles
MAX_DEBUG_PATCHES:    int = 50     # Cumulative patches across all debug loops
MAX_POST_DEPLOY_ISSUES: int = 20   # Health check issues across monitor cycles
MAX_FILE_PATHS:       int = 500    # Generated file list per code agent


# ─── Bounded reducer factories ────────────────────────────────────────────────

def _capped_add(cap: int):
    """
    Returns a reducer that concatenates two lists but trims the result
    to the most-recent `cap` items when the cap is exceeded.
    Used for operator.add fields that could grow across multiple loop iterations.
    """
    def _reducer(left: list, right: list) -> list:
        combined = left + right
        if len(combined) > cap:
            # Keep the newest items — trim oldest
            combined = combined[-cap:]
        return combined
    return _reducer


def _replace_list(left: list, right: list) -> list:
    """
    Last-writer-wins list reducer.
    When right is non-empty it REPLACES left entirely.
    When right is empty it is treated as a no-op (preserves left).
    Used for frontend_files / backend_files which are regenerated from scratch
    each review cycle — we do NOT want cross-cycle accumulation.
    """
    return right if right else left

def _phase_reducer(left: str, right: str) -> str:
    """
    Reducer for current_phase.
    If any parallel branch reports FAILED, the phase becomes FAILED.
    Otherwise, last-writer-wins.
    """
    if left == "FAILED" or right == "FAILED":
        return "FAILED"
    return right if right is not None else left


def _dict_merge(
    left: dict[str, str] | None,
    right: dict[str, str] | None,
) -> dict[str, str]:
    """
    Merge two dictionaries safely.
    Used for active_task_ids to prevent InvalidUpdateError on parallel runs.
    """
    left = left or {}
    right = right or {}
    return {**left, **right}


# ─── Shared sub-types ─────────────────────────────────────────────────────────

class ReviewFindingDict(TypedDict):
    """A single structured finding from one Review Council agent."""
    id: str                              # uuid str
    agent_name: str                      # "reviewer" | "qa" | "security" | "devops"
    severity: str                        # "critical" | "high" | "medium" | "low" | "info"
    category: str | None                 # FindingCategory value
    file_path: str | None
    line_range: list[int] | None         # [start, end]
    description: str
    suggested_fix: str | None
    target_agent: str | None             # "frontend" | "backend" | "both"
    weighted_score: float                # pre-computed for consensus engine


class TestResult(TypedDict):
    """Structured test execution results from sandbox."""
    passed: bool
    total: int
    passing: int
    failing: int
    coverage_pct: float | None
    failures: list[dict]                 # [{test_name, error, file, line}]
    raw_output: str


class HealthCheckResult(TypedDict):
    """HTTP health check result from Post-Deploy Monitor."""
    url: str
    status_code: int | None
    response_ms: float | None
    error: str | None
    smoke_tests_passed: int
    smoke_tests_failed: int
    is_healthy: bool


class AgentEvent(TypedDict):
    """
    Structured event emitted to WebSocket subscribers.
    Matches the frontend WebSocket event schema.
    """
    event_type: str      # "phase_change" | "task_start" | "task_done" | "task_error" | "message"
    project_id: str
    phase: str | None
    task_type: str | None
    agent_name: str | None
    message: str
    metadata: dict       # arbitrary event-specific data
    timestamp: str       # ISO 8601


# ─── Main Orchestrator State ──────────────────────────────────────────────────

class ProjectState(TypedDict):
    """
    Complete state for the main orchestrator graph.
    Persisted to PostgreSQL via LangGraph AsyncPostgresSaver.

    Reducer annotations:
    - Annotated[list, operator.add]: fan-out accumulator — safe across parallel branches
    - Plain fields: last-writer-wins — safe for single-path updates
    """

    # ── Project Metadata ──────────────────────────────────────────────────────
    project_id: str                          # UUID str
    user_id: str                             # UUID str
    user_prompt: str                         # Raw user requirement
    thread_id: str                           # LangGraph thread ID (= project_id)

    # ── Phase Tracking ────────────────────────────────────────────────────────
    current_phase: Annotated[Literal[
        "SUBMITTED", "WAITING_FOR_LLM_APPROVAL",
        "PLANNING", "ARCHITECTING", "CODING",
        "VALIDATING", "REVIEWING", "REVISING", "TESTING", "DEBUGGING",
        "STARTING", "HEALTH_CHECKING", "BROWSER_TESTING",
        "DOCUMENTING", "COMMITTING", "DEPLOYING", "MONITORING",
        "COMPLETE", "FAILED", "CANCELLED", "NEEDS_REVIEW",
    ], _phase_reducer]

    # ── LLM Selection ─────────────────────────────────────────────────────────
    llm_provider: str | None                 # User-selected provider
    llm_model: str | None                    # User-selected model
    routing_mode: str                        # "auto" | "user_selected"
    llm_preflight_result: dict | None        # PreflightResult.to_dict()
    llm_approved_alternative: str | None     # Canonical ID of approved fallback

    # ── Planning Outputs ──────────────────────────────────────────────────────
    spec: dict | None                        # Structured spec (Spec Agent)
    architecture: dict | None               # Architecture design (Architect Agent)
    api_contract: dict | None               # API contract for FE/BE decoupling
    file_tree: dict | None                  # Generated file structure

    # ── Code Generation Outputs ───────────────────────────────────────────────
    # _replace_list: both parallel agents write independently; join_code sees
    # the final list per agent. No cross-cycle accumulation — each review cycle
    # the apply_feedback node resets these to [] and agents regenerate entirely.
    frontend_files: Annotated[list[str], _replace_list]   # Paths written by Frontend Agent
    backend_files: Annotated[list[str], _replace_list]    # Paths written by Backend Agent

    # ── Review Council Outputs ────────────────────────────────────────────────
    # Uses _replace_list (not _capped_add) so the review_council bridge node
    # can do a clean replacement of findings each cycle.
    # Internal accumulation within the ReviewState subgraph still uses
    # _capped_add(MAX_REVIEW_FINDINGS) — see ReviewState below.
    review_findings: Annotated[list[ReviewFindingDict], _replace_list]
    review_cycles: int                       # 0-indexed cycle counter (max 3)
    consensus_decision: Literal["APPROVE", "REJECT", "PENDING"] | None
    consensus_score: float | None
    rejection_reason: str | None             # Human-readable reason for REJECT

    # ── Artifact Validation ───────────────────────────────────────────────
    validation_result: dict | None           # ValidationResult.to_dict()
    remediation_cycles: int                  # 0-indexed remediation counter (max 2)

    # ── Testing / Debug Outputs ───────────────────────────────────────────────
    test_results: TestResult | None
    debug_attempts: int                      # 0-indexed attempt counter (max 5)
    debug_patches: Annotated[list[dict], _capped_add(MAX_DEBUG_PATCHES)]  # Capped patch log

    # ── Delivery Outputs ──────────────────────────────────────────────────────
    docs_generated: bool
    github_enabled: bool
    vercel_enabled: bool
    github_ref: str
    github_sha: str | None
    github_repo_id: int | None
    github_repo_name: str | None
    github_url: str | None
    deployment_url: str | None

    # ── Post-Deployment ───────────────────────────────────────────────────────
    health_status: Literal["HEALTHY", "UNHEALTHY", "PENDING"] | None
    post_deploy_issues: Annotated[list[dict], _capped_add(MAX_POST_DEPLOY_ISSUES)]  # Bounded
    post_deploy_fix_attempts: int            # 0-indexed (max 2)

    # ── Event Stream ──────────────────────────────────────────────────────────
    # Capped: events are the primary WebSocket payload; unlimited accumulation
    # across 5 debug loops × 3 review cycles would bloat every checkpoint.
    events: Annotated[list[AgentEvent], _capped_add(MAX_EVENTS)]

    # ── Error Handling ────────────────────────────────────────────────────────
    error: str | None
    error_node: str | None                   # Which node raised the error
    human_approval_required: bool            # Set True to trigger interrupt_before deploy

    # ── Task DB References ────────────────────────────────────────────────────
    # Task IDs created in the DB for each node — used for cost/audit tracking
    active_task_ids: Annotated[dict[str, str], _dict_merge]  # {node_name: task_id_str}

    # ── Local Verification ────────────────────────────────────────────────────
    local_url: str | None                        # http://localhost:<port>
    verification_mode: str | None                # "LOCAL" | "DEPLOYED" | None
    app_container_id: str | None                 # Running app container ID
    app_internal_port: int | None                # Internal port inside app container
    browser_test_results: dict | None            # BrowserTestResult dict
    startup_error: str | None                    # If app failed to start
    browser_status: str | None                   # PASSED | APP_FAILURE | INFRA_FAILURE | UNVERIFIED
    verification_failure_phase: str | None       # None | HEALTH_CHECK | BROWSER_TEST


# ─── Review Council Sub-State ─────────────────────────────────────────────────

class ReviewState(TypedDict):
    """
    State for the Review Council subgraph.
    Inherits project context; adds council-specific accumulators.
    """

    # Passed in from ProjectState
    project_id: str
    user_prompt: str
    spec: dict | None
    architecture: dict | None
    api_contract: dict | None
    frontend_files: list[str]
    backend_files: list[str]
    review_cycles: int
    active_task_ids: Annotated[dict[str, str], _dict_merge]

    # Accumulated across 4 parallel review agents — capped per-cycle
    review_findings: Annotated[list[ReviewFindingDict], _capped_add(MAX_REVIEW_FINDINGS)]

    reviewer_outcomes: Annotated[dict[str, str], _dict_merge]

    # Written by consensus engine
    consensus_decision: Literal["APPROVE", "REJECT", "PENDING"] | None
    consensus_score: float | None
    rejection_reason: str | None

    # Propagated back to ProjectState — bounded
    events: Annotated[list[AgentEvent], _capped_add(MAX_EVENTS)]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def make_event(
    event_type: str,
    project_id: str,
    message: str,
    *,
    phase: str | None = None,
    task_type: str | None = None,
    agent_name: str | None = None,
    metadata: dict | None = None,
) -> AgentEvent:
    """Factory for creating structured AgentEvent dicts."""
    return AgentEvent(
        event_type=event_type,
        project_id=project_id,
        phase=phase,
        task_type=task_type,
        agent_name=agent_name,
        message=message,
        metadata=metadata or {},
        timestamp=datetime.utcnow().isoformat() + "Z",
    )


def initial_project_state(
    project_id: str,
    user_id: str,
    user_prompt: str,
    *,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    routing_mode: str = "auto",
) -> ProjectState:
    """
    Build a fully-initialised ProjectState for a new project.
    Avoids KeyError in nodes that assume all fields exist.
    """
    return ProjectState(
        project_id=project_id,
        user_id=user_id,
        user_prompt=user_prompt,
        thread_id=project_id,
        current_phase="SUBMITTED",
        llm_provider=llm_provider,
        llm_model=llm_model,
        routing_mode=routing_mode,
        llm_preflight_result=None,
        llm_approved_alternative=None,
        spec=None,
        architecture=None,
        api_contract=None,
        file_tree=None,
        frontend_files=[],
        backend_files=[],
        review_findings=[],
        review_cycles=0,
        consensus_decision=None,
        consensus_score=None,
        rejection_reason=None,
        validation_result=None,
        remediation_cycles=0,
        test_results=None,
        debug_attempts=0,
        debug_patches=[],
        docs_generated=False,
        github_repo_name=None,
        github_url=None,
        deployment_url=None,
        health_status=None,
        post_deploy_issues=[],
        post_deploy_fix_attempts=0,
        events=[],
        error=None,
        error_node=None,
        human_approval_required=False,
        active_task_ids={},
        local_url=None,
        verification_mode=None,
        app_container_id=None,
        app_internal_port=None,
        browser_test_results=None,
        startup_error=None,
        browser_status=None,
        verification_failure_phase=None,
    )


# ─── Architecture inspection helpers ──────────────────────────────────────────

# Canonical set of values that mean "no backend needed".
# Used by a single helper so routing decisions are never scattered.
_NO_BACKEND_VALUES: frozenset[str] = frozenset({"", "none", "n/a"})


def needs_backend(state: ProjectState) -> bool:
    """
    Single source of truth for whether a project requires backend generation.

    Decision is based exclusively on ``architecture.backend_framework``
    produced by the Architect Agent.  No other field is consulted.

    Returns False when:
    - architecture is missing (defensive; should never happen post-architect)
    - backend_framework is absent, empty, "none", or "n/a"

    This function lives in state.py (not routing.py) so it can be imported
    without triggering the heavy orchestrator → graph → checkpoint import chain.
    """
    arch = state.get("architecture") or {}
    backend_fw = (arch.get("backend_framework") or "").strip().lower()
    return backend_fw not in _NO_BACKEND_VALUES
