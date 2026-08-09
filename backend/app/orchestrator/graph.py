"""
Main orchestrator graph — assembles all nodes, edges, and routing into
the compiled LangGraph StateGraph.

Architecture reference: Section 4.2 — Graph Definition, Section 4.3 — Routing

Complete execution flow:

    START
      │
      ▼
    [plan]  ──────────────────────────────────────────────► (Spec Agent)
      │
      ▼
    [architect]  ─────────────────────────────────────────► (Architect Agent)
      │
      ▼  fan_out_code_gen (Send API — parallel)
      ├──► [frontend]  ──────────────────────────────────► (Frontend Agent)
      └──► [backend]   ──────────────────────────────────► (Backend Agent)
                 └──────────────────────────────────────► [join_code] (barrier)
                                                                │
                                                                ▼
                                                  ★ [validate_artifacts]  ← (zero-LLM gate)
                                                                │
                                              ┌─────────────────┼──────────────────┐
                                         "pass"           "remediate"      "force_proceed"
                                              │                 │                  │
                                              │          [apply_feedback]           │
                                              │                 │                  │
                                              │                 └──► [code_agents] │
                                              │                        ↓           │
                                              │                   [join_code]      │
                                              │                        ↓           │
                                              │              [validate_artifacts]  │
                                              ├────────────────────────────────────┘
                                              ▼
                                    [review_council]  (subgraph)
                                         ├──► (Reviewer Agent)
                                         ├──► (QA Agent)
                                         ├──► (Security Agent)
                                         └──► (DevOps Agent)
                                              └──► (Consensus)
                                                │
                              ┌─────────────────┼──────────────┐
                         "approve"          "reject"     "max_cycles"
                              │                 │              │
                              │          [apply_feedback]      │
                              │                 │              │
                              │                 └──► [review_council]
                              │
                              ▼
                           [test]  ──────────────────────────► (Sandbox)
                              │
                ┌─────────────┼──────────────┐
            "pass"        "fail"         "max_retries"
                │             │                │
                │          [debug]             │
                │             │                ▼
                │             └──► [test]  [fail_project] ──► END
                │
                ▼
           [generate_docs]  ──────────────────────────────────────► (Docs Agent)
                │
                ▼
           [git_commit]  ─────────────────────────────────────────► (GitHub)
                │
                ▼
 interrupt_before=["deploy"] ──────────────────────────────────────────► (Human gate)
                │
                ▼
            [deploy]  ────────────────────────────────────────────► (Vercel)
                │
                ▼
            [monitor]  ─────────────────────────────────────────► (Health check)
                │
  ┌─────────────┼────────────────┐
"healthy"  "unhealthy"     "max_post_deploy_fixes"
      │         │                │
      ▼    [post_deploy_debug]   ▼
    END         │              END (accept)
                └──► [test] ──► [git_commit] ──► [deploy] ──► [monitor]

Human approval:
    The graph compiles with interrupt_before=["deploy"]. When the runner
    reaches the deploy node, it pauses. The REST API endpoint
    POST /api/v1/projects/{id}/approve resumes the graph with
    human_approval_required=False, allowing deploy to proceed.
    POST /api/v1/projects/{id}/reject sets the project to FAILED.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.orchestrator.checkpoint import get_checkpointer
from app.orchestrator.nodes import (
    apply_feedback_node,
    architect_agent_node,
    backend_agent_node,
    complete_project_node,
    debug_agent_node,
    deploy_node,
    docs_agent_node,
    fail_project_node,
    frontend_agent_node,
    git_commit_node,
    join_code_outputs_node,
    monitor_node,
    post_deploy_debug_node,
    review_council_node,
    spec_agent_node,
    test_execution_node,
    validate_artifacts_node,
)
from app.orchestrator.routing import (
    fan_out_code_gen,
    route_after_monitoring,
    route_after_review,
    route_after_test,
    route_after_plan,
    route_after_validation,
)
from app.orchestrator.state import ProjectState

logger = logging.getLogger(__name__)


def _build_graph_definition() -> StateGraph:
    """
    Construct the StateGraph with all nodes and edges.

    Separated from compilation so the graph definition can be
    inspected or exported without a live checkpointer connection.
    """
    builder = StateGraph(ProjectState)

    # ── TIER 1: Planning & Design ──────────────────────────────────────────────
    builder.add_node("plan",      spec_agent_node)
    builder.add_node("architect", architect_agent_node)

    # ── TIER 2: Code Generation (parallel) ────────────────────────────────────
    builder.add_node("frontend",  frontend_agent_node)
    builder.add_node("backend",   backend_agent_node)
    builder.add_node("join_code", join_code_outputs_node)

    # ── TIER 2.5: Artifact Validation (zero-LLM-cost gate) ────────────────────
    builder.add_node("validate_artifacts", validate_artifacts_node)

    # ── TIER 3: Review Council ─────────────────────────────────────────────────
    builder.add_node("review_council",  review_council_node)
    builder.add_node("apply_feedback",  apply_feedback_node)

    # ── TIER 2 (continued): Testing & Debug ───────────────────────────────────
    builder.add_node("test",  test_execution_node)
    builder.add_node("debug", debug_agent_node)

    # ── TIER 4: Delivery ───────────────────────────────────────────────────────
    builder.add_node("generate_docs", docs_agent_node)
    builder.add_node("git_commit",    git_commit_node)
    builder.add_node("deploy",        deploy_node)

    # ── TIER 5: Post-Deployment ────────────────────────────────────────────────
    builder.add_node("monitor",           monitor_node)
    builder.add_node("post_deploy_debug", post_deploy_debug_node)

    # ── Terminal Nodes ─────────────────────────────────────────────────────────
    builder.add_node("fail_project",     fail_project_node)
    builder.add_node("complete_project", complete_project_node)

    # ═══════════════════════════════════════════════════════════════════════════
    # EDGES — Execution flow
    # ═══════════════════════════════════════════════════════════════════════════

    # Planning pipeline (sequential)
    builder.add_edge(START,      "plan")
    builder.add_conditional_edges(
        "plan",
        route_after_plan,
        {
            "success": "architect",
            "fail":    "fail_project",
        },
    )

    # Architecture → parallel code generation fan-out
    # fan_out_code_gen returns [Send("frontend", state), Send("backend", state)]
    builder.add_conditional_edges("architect", fan_out_code_gen)

    # Both code agents → join barrier
    builder.add_edge("frontend",  "join_code")
    builder.add_edge("backend",   "join_code")

    # Joined code → Artifact Validation gate
    builder.add_edge("join_code", "validate_artifacts")

    # Validation decision gate (max 2 remediation cycles)
    builder.add_conditional_edges(
        "validate_artifacts",
        route_after_validation,
        {
            "pass":          "review_council",   # Valid → proceed to review
            "remediate":     "apply_feedback",   # Invalid → fix then re-validate
            "force_proceed": "review_council",   # Max remediation → force proceed
        },
    )

    # Review Council decision gate (max 3 cycles)
    builder.add_conditional_edges(
        "review_council",
        route_after_review,
        {
            "approve":    "test",           # APPROVE → run tests
            "reject":     "apply_feedback", # REJECT  → fix then re-review
            "max_cycles": "test",           # Forced proceed after 3 cycles
        },
    )

    # After feedback applied → re-run code agents via the SAME architecture-aware
    # fan-out used by architect. This ensures a single routing decision:
    # - Full-stack: dispatches both frontend + backend
    # - Frontend-only: dispatches frontend only
    # join_code already receives edges from frontend (and backend if dispatched),
    # so the fan-in works correctly in both cases.
    builder.add_conditional_edges("apply_feedback", fan_out_code_gen)

    # Test execution decision gate (max 5 debug loops)
    builder.add_conditional_edges(
        "test",
        route_after_test,
        {
            "pass":        "generate_docs",  # All tests pass → documentation
            "fail":        "debug",          # Tests fail → debug
            "max_retries": "fail_project",   # 5 attempts exhausted → FAIL
        },
    )

    # Debug → re-test (autonomous loop, LangGraph recursion_limit enforces cap)
    builder.add_edge("debug", "test")

    # Delivery pipeline (sequential)
    builder.add_edge("generate_docs", "git_commit")
    builder.add_edge("git_commit",    "deploy")

    # deploy → monitor (interrupt_before=["deploy"] is set at compile time)
    builder.add_edge("deploy", "monitor")

    # Post-deployment health check decision gate (max 2 fix cycles)
    builder.add_conditional_edges(
        "monitor",
        route_after_monitoring,
        {
            "healthy":               "complete_project",     # ✓ Live and healthy
            "unhealthy":             "post_deploy_debug",    # Issues → debug
            "max_post_deploy_fixes": "complete_project",     # Accept after 2 attempts
        },
    )

    # Post-deploy debug → re-test → (re-commit → re-deploy if patches applied)
    # Simple routing: re-test, and if pass, re-deploy path re-enters
    builder.add_edge("post_deploy_debug", "test")

    # Terminal edges
    builder.add_edge("fail_project",     END)
    builder.add_edge("complete_project", END)

    return builder


# ─── Compilation ───────────────────────────────────────────────────────────────

# Module-level singleton — populated on first call to build_graph()
_compiled_graph: Any | None = None


def build_graph(
    *,
    interrupt_before_deploy: bool = True,
    recursion_limit: int = 150,
) -> Any:
    """
    Build and compile the main orchestrator graph with PostgreSQL checkpointing.

    Args:
        interrupt_before_deploy: If True, graph pauses before the 'deploy' node
            for human approval. Set False in automated test environments.
        recursion_limit: Total node executions before LangGraph raises
            GraphRecursionError. 150 covers: 3 review cycles × (2 code agents +
            4 review agents) + 5 debug loops + delivery pipeline with slack.

    Returns:
        Compiled LangGraph graph (CompiledGraph)

    Side effects:
        Caches the compiled graph in the module-level _compiled_graph.
    """
    global _compiled_graph

    builder = _build_graph_definition()
    checkpointer = get_checkpointer()

    interrupt_nodes = ["deploy"] if interrupt_before_deploy else []

    _compiled_graph = builder.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_nodes,
    )

    # Store recursion_limit as a module-level default so run_project can
    # inject it into every invocation config.
    _compiled_graph._recursion_limit = recursion_limit  # type: ignore[attr-defined]

    logger.info(
        "Orchestrator graph compiled (interrupt_before=%s, recursion_limit=%d)",
        interrupt_nodes,
        recursion_limit,
    )
    return _compiled_graph


def get_graph() -> Any:
    """
    Return the compiled graph singleton.
    Raises RuntimeError if build_graph() has not been called yet.
    Used by FastAPI route handlers to invoke the graph.
    """
    if _compiled_graph is None:
        raise RuntimeError(
            "Orchestrator graph not compiled. "
            "Call build_graph() in the FastAPI lifespan."
        )
    return _compiled_graph


# ─── Graph invocation helpers ──────────────────────────────────────────────────

async def run_project(
    project_id: str,
    user_id: str,
    user_prompt: str,
    *,
    interrupt_before_deploy: bool = True,
) -> dict:
    """
    Launch a new project run through the orchestrator graph.

    Creates the initial state, invokes the graph, and returns the
    final state. The graph is checkpointed after every node so this
    call can be safely interrupted and resumed.

    Args:
        project_id: UUID str — used as the LangGraph thread_id.
        user_id: UUID str — owner of the project.
        user_prompt: Raw user requirement text.
        interrupt_before_deploy: Whether to pause for human approval.

    Returns:
        Final ProjectState dict (after graph reaches END or interrupt).
    """
    from app.orchestrator.checkpoint import make_graph_config
    from app.orchestrator.state import initial_project_state

    graph = get_graph()
    initial_state = initial_project_state(project_id, user_id, user_prompt)
    config = make_graph_config(
        project_id,
        interrupt_before_deploy=interrupt_before_deploy,
    )
    # Propagate the recursion limit stored at compile time
    config["recursion_limit"] = getattr(graph, "_recursion_limit", 150)

    logger.info("project=%s starting orchestrator run", project_id)

    final_state = await graph.ainvoke(initial_state, config=config)

    logger.info(
        "project=%s orchestrator run complete, phase=%s",
        project_id,
        final_state.get("current_phase"),
    )
    return final_state


async def resume_project(
    project_id: str,
    *,
    approved: bool,
) -> dict:
    """
    Resume a graph that was paused at the human approval checkpoint.

    Called by POST /api/v1/projects/{id}/approve (approved=True)
    or POST /api/v1/projects/{id}/reject (approved=False).

    Args:
        project_id: UUID str — identifies the paused thread.
        approved: True → allow deploy, False → mark FAILED.

    Returns:
        Updated ProjectState dict after resumption.
    """
    from app.orchestrator.checkpoint import make_graph_config, get_latest_state

    graph = get_graph()
    config = make_graph_config(project_id)

    # ─── Issue #6 guard: validate graph is actually paused at the deploy interrupt ───
    # Without this check, a caller could invoke resume_project on any project
    # that has never entered the approval interrupt, effectively re-running the
    # graph from an arbitrary checkpoint and skipping the review council.
    current_state = await get_latest_state(project_id)
    if current_state is None:
        raise ValueError(f"No checkpoint found for project {project_id}. Cannot resume.")

    current_phase = current_state.get("current_phase", "")
    if current_phase not in ("COMMITTING", "DEPLOYING"):
        raise ValueError(
            f"project={project_id} is in phase '{current_phase}', not paused at deploy "
            f"interrupt. Expected COMMITTING or DEPLOYING. Resume rejected to prevent "
            f"review council bypass."
        )
    # ─────────────────────────────────────────────────────────────────────────

    if approved:
        logger.info("project=%s deployment APPROVED by human, resuming", project_id)
        # Pass None as input to resume with current checkpoint state,
        # update human_approval_required=False so deploy_node proceeds
        final_state = await graph.ainvoke(
            {"human_approval_required": False},
            config=config,
        )
    else:
        logger.warning("project=%s deployment REJECTED by human", project_id)
        # Inject a failure into the checkpoint and end the run
        from app.orchestrator.nodes import _transition_project
        await _transition_project(project_id, ProjectStatus.FAILED)
        final_state = await graph.ainvoke(
            {
                "current_phase": "FAILED",
                "error": "Deployment rejected by human reviewer",
                "error_node": "human_approval",
            },
            config=config,
        )

    return final_state


async def stream_project_events(project_id: str):
    """
    Async generator that yields ProjectState snapshots after each node.

    Used by the WebSocket endpoint to stream real-time events:

        async for state in stream_project_events(project_id):
            events = state.get("events", [])
            for event in events:
                await websocket.send_json(event)

    Args:
        project_id: UUID str of a running or resuming project.

    Yields:
        Partial ProjectState dict after each node execution.

    Raises:
        ValueError: If no checkpoint exists for this project (i.e., the
            orchestrator hasn't started yet).
    """
    from app.orchestrator.checkpoint import make_graph_config, get_latest_state

    # Guard: verify a checkpoint exists before attempting to stream.
    # astream(None) only works when resuming from an existing checkpoint.
    # For a brand-new project, there's no checkpoint yet.
    existing_state = await get_latest_state(project_id)
    if existing_state is None:
        raise ValueError(
            f"No checkpoint found for project {project_id}. "
            f"The orchestrator must be running before streaming events."
        )

    graph = get_graph()
    config = make_graph_config(project_id)

    # Stream mode: yields state snapshots after each node execution
    async for chunk in graph.astream(None, config=config, stream_mode="values"):
        yield chunk


# ─── Exported imports ───────────────────────────────────────────────────────────
from app.db.enums import ProjectStatus   # noqa: E402 — avoid circular at module level
