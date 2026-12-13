"""
Review Council subgraph — parallel multi-agent code review with consensus engine.

Architecture reference: Section 3.7 — Agent Review Council, Section 4.4

Structure:
    START ──► [fan_out_review_council]
                ├──► reviewer_agent ──►╮
                ├──► qa_agent       ──►╮─► consensus ──► END
                ├──► security_agent ──►╯
                └──► devops_agent   ──►╯

Anti-sycophancy:
    Each of the 4 agents receives an isolated context copy.
    They cannot see each other's findings before the consensus engine runs.

Consensus algorithm (deterministic, not LLM):
    score = Σ (severity_weight × agent_authority) for each finding
    AUTO-REJECT if: any critical finding | any test failure | deploy blocker
    REJECT if score > consensus_reject_threshold (default 20)
    APPROVE otherwise
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.db.enums import FindingSeverity, TaskType, TaskStatus
from app.orchestrator.routing import fan_out_review_council
from app.orchestrator.state import AgentEvent, ReviewFindingDict, ReviewState, make_event

logger = logging.getLogger(__name__)

# ─── Consensus constants (architecture Section 3.7.5) ─────────────────────────

SEVERITY_WEIGHTS: dict[str, float] = {
    "critical": 10.0,
    "high":      5.0,
    "major":     5.0,   # alias
    "medium":    3.0,
    "minor":     1.0,
    "low":       1.0,
    "suggestion": 0.0,
    "info":      0.0,
}

AGENT_AUTHORITY: dict[str, float] = {
    "security": 1.5,   # Security findings weighted highest
    "qa":       1.2,   # Test failures matter a lot
    "devops":   1.1,   # Deployment blockers matter
    "reviewer": 1.0,   # Baseline
}

# ─── Individual review agent nodes ────────────────────────────────────────────

async def _run_review_agent(
    state: ReviewState,
    agent_name: str,
    task_type: TaskType,
    focus_areas: list[str],
) -> ReviewState:
    """
    Generic async review agent executor.

    Builds a focused prompt, calls the LLM via the agent service,
    parses structured findings, persists to DB, returns updated state.
    """
    settings = get_settings()
    project_id = state["project_id"]

    logger.info("project=%s agent=%s starting review (cycle=%d)",
                project_id, agent_name, state["review_cycles"])

    event_start = make_event(
        "task_start", project_id,
        f"{agent_name} starting code review",
        phase="REVIEWING",
        task_type=task_type.value,
        agent_name=agent_name,
    )

    findings: list[ReviewFindingDict] = []
    task_id = None
    error_msg: str | None = None

    try:
        # ── DB task record ────────────────────────────────────────────────────
        from app.db.session import async_session_factory
        from app.db.repositories.task import TaskRepository
        from app.db.repositories.agent import AgentRepository

        async with async_session_factory() as db:
            task_repo = TaskRepository(db)
            agent_repo = AgentRepository(db)

            agent_def = await agent_repo.get_by_name(agent_name)
            task = await task_repo.create(
                project_id=uuid.UUID(project_id),
                agent_id=agent_def.id if agent_def else None,
                task_type=task_type.value,
                status=TaskStatus.RUNNING.value,
                input_context={
                    "review_cycle": state["review_cycles"],
                    "focus_areas": focus_areas,
                    "frontend_files": state.get("frontend_files", []),
                    "backend_files": state.get("backend_files", []),
                },
            )
            await db.commit()
            task_id = str(task.id)

        # ── Call LLM agent ────────────────────────────────────────────────────
        from app.services.agent_runner import run_review_agent
        raw_findings = await run_review_agent(
            project_id=project_id,
            agent_name=agent_name,
            focus_areas=focus_areas,
            spec=state.get("spec"),
            architecture=state.get("architecture"),
            api_contract=state.get("api_contract"),
            frontend_files=state.get("frontend_files", []),
            backend_files=state.get("backend_files", []),
            prior_findings=[],   # isolation — no cross-agent visibility
        )

        # ── Normalise to ReviewFindingDict ────────────────────────────────────
        for rf in raw_findings:
            severity = rf.get("severity", "low").lower()
            weight = SEVERITY_WEIGHTS.get(severity, 0.0)
            authority = AGENT_AUTHORITY.get(agent_name, 1.0)
            findings.append(ReviewFindingDict(
                id=str(uuid.uuid4()),
                agent_name=agent_name,
                severity=severity,
                category=rf.get("category"),
                file_path=rf.get("file_path") or rf.get("file"),
                line_range=rf.get("line_range"),
                description=rf.get("description", ""),
                suggested_fix=rf.get("suggested_fix") or rf.get("remediation"),
                target_agent=rf.get("target_agent"),
                weighted_score=weight * authority,
            ))

        # ── Persist findings to DB ────────────────────────────────────────────
        from app.db.repositories.review import ReviewFindingRepository
        async with async_session_factory() as db:
            review_repo = ReviewFindingRepository(db)
            task_repo   = TaskRepository(db)

            for f in findings:
                await review_repo.create(
                    project_id=uuid.UUID(project_id),
                    task_id=uuid.UUID(task_id),
                    agent_name=f["agent_name"],
                    cycle=state["review_cycles"],
                    severity=f["severity"],
                    category=f.get("category"),
                    file_path=f.get("file_path"),
                    line_range=f.get("line_range"),
                    description=f["description"],
                    suggested_fix=f.get("suggested_fix"),
                    target_agent=f.get("target_agent"),
                )
            await task_repo.complete(uuid.UUID(task_id), {
                "findings_count": len(findings),
                "cycle": state["review_cycles"],
            })
            await db.commit()

    except Exception as exc:
        error_msg = str(exc)
        if task_id:
            async with async_session_factory.begin() as db:
                await TaskRepository(db).fail(uuid.UUID(task_id), error_msg)
        logger.exception("project=%s agent=%s review failed: %s",
                         project_id, agent_name, exc)

    event_done = make_event(
        "task_done" if not error_msg else "task_error",
        project_id,
        f"{agent_name} completed review: {len(findings)} findings"
        if not error_msg else f"{agent_name} review failed: {error_msg}",
        phase="REVIEWING",
        task_type=task_type.value,
        agent_name=agent_name,
        metadata={"findings_count": len(findings), "cycle": state["review_cycles"]},
    )

    return {
        "reviewer_outcomes": {agent_name: "failed" if error_msg else "complete"},
        "review_findings": findings,
        "events": [event_start, event_done],
    }


async def reviewer_agent_node(state: ReviewState) -> ReviewState:
    """Code quality, architecture adherence, spec conformance."""
    return await _run_review_agent(
        state, "reviewer", TaskType.CODE_REVIEW,
        focus_areas=[
            "code_quality", "spec_adherence", "architecture_adherence",
            "best_practices", "api_contract_compliance", "maintainability",
        ],
    )


async def qa_agent_node(state: ReviewState) -> ReviewState:
    """Test coverage, edge cases, integration point validation."""
    return await _run_review_agent(
        state, "qa", TaskType.QA_REVIEW,
        focus_areas=[
            "test_coverage", "edge_cases", "test_quality",
            "integration_points", "execution_results",
        ],
    )


async def security_agent_node(state: ReviewState) -> ReviewState:
    """OWASP Top 10, dependency safety, secret exposure, CORS."""
    return await _run_review_agent(
        state, "security", TaskType.SECURITY_REVIEW,
        focus_areas=[
            "owasp_top10", "dependency_vulnerabilities", "secret_exposure",
            "input_validation", "cors_policy", "authentication_flaws",
        ],
    )


async def devops_agent_node(state: ReviewState) -> ReviewState:
    """Deployment readiness, env config, build pipeline, Dockerfile."""
    return await _run_review_agent(
        state, "devops", TaskType.DEVOPS_REVIEW,
        focus_areas=[
            "deployment_config", "environment_variables", "build_pipeline",
            "docker_compatibility", "performance_basics", "gitignore_completeness",
        ],
    )


# ─── Consensus Engine (deterministic) ─────────────────────────────────────────

def evaluate_review(findings: list[dict], outcomes: dict[str, str], threshold: float):
    # ── Score computation ─────────────────────────────────────────────────────
    total_score: float = sum(SEVERITY_WEIGHTS.get(f["severity"], 0) * AGENT_AUTHORITY[f["agent_name"]] for f in findings)

    # ── Auto-reject checks ────────────────────────────────────────────────────
    has_critical = any(f["severity"] == "critical" for f in findings)
    has_test_failure = any(
        f.get("category") in ("test_failure", "test_coverage")
        and f["severity"] in ("critical", "high")
        for f in findings
    )
    has_deploy_blocker = any(
        f["agent_name"] == "devops"
        and f["severity"] in ("critical", "high", "major")
        for f in findings
    )

    missing = sorted(name for name in AGENT_AUTHORITY if outcomes.get(name) != "complete")
    if missing:
        decision, reason = "PENDING", "Review incomplete: " + ", ".join(missing)
    elif has_critical:
        decision, reason = "REJECT", "Critical severity finding detected"
    elif has_test_failure:
        decision, reason = "REJECT", "Critical test failure detected"
    elif has_deploy_blocker:
        decision, reason = "REJECT", "Deployment blocker detected by DevOps agent"
    elif total_score > threshold:
        decision = "REJECT"
        reason = f"Weighted score {total_score:.1f} exceeds threshold {threshold}"
    else:
        decision, reason = "APPROVE", "All checks passed"

    return decision, reason, total_score


async def consensus_node(state: ReviewState) -> ReviewState:
    """
    Deterministic consensus engine — aggregates findings from all 4 agents.

    Algorithm (architecture Section 3.7.5):
    1. Compute weighted score for every finding.
    2. Auto-REJECT on: any critical | any test_failure | any deploy blocker.
    3. REJECT if total_score > threshold (default 20).
    4. APPROVE otherwise.
    """
    settings   = get_settings()
    threshold  = settings.consensus_reject_threshold
    project_id = state["project_id"]
    findings   = state.get("review_findings", [])

    logger.info(
        "project=%s consensus engine running on %d findings (cycle=%d)",
        project_id, len(findings), state["review_cycles"],
    )

    decision, reason, total_score = evaluate_review(findings, state.get("reviewer_outcomes", {}), threshold)

    logger.info(
        "project=%s consensus=%s score=%.1f threshold=%.1f cycle=%d reason=%s",
        project_id, decision, total_score, threshold,
        state["review_cycles"], reason,
    )

    # ── Persist consensus result to DB ────────────────────────────────────────
    try:
        from app.db.session import async_session_factory
        from app.db.repositories.project import ProjectRepository
        from app.db.enums import ProjectStatus

        async with async_session_factory() as db:
            repo = ProjectRepository(db)
            new_status = (
                ProjectStatus.REVIEWING if decision != "APPROVE"
                else ProjectStatus.TESTING
            )
            await repo.transition(uuid.UUID(project_id), new_status)
            await repo.increment_review_cycles(uuid.UUID(project_id))
            await db.commit()
    except Exception as exc:
        logger.exception("project=%s consensus DB update failed: %s", project_id, exc)

    event = make_event(
        "message", project_id,
        f"Review Council consensus: {decision} (score={total_score:.1f})",
        phase="REVIEWING",
        agent_name="consensus",
        metadata={
            "decision": decision,
            "score": total_score,
            "threshold": threshold,
            "reason": reason,
            "cycle": state["review_cycles"],
            "findings_count": len(findings),
            "critical_count": sum(1 for f in findings if f["severity"] == "critical"),
            "high_count": sum(1 for f in findings if f["severity"] == "high"),
        },
    )

    return {
        "consensus_decision": decision,
        "consensus_score": total_score,
        "rejection_reason": reason if decision != "APPROVE" else None,
        "events": [event],
    }


# ─── Subgraph assembly ─────────────────────────────────────────────────────────

def build_review_council_subgraph(checkpointer=None) -> Any:
    """
    Build and compile the Review Council as a LangGraph subgraph.

    Args:
        checkpointer: Optional AsyncPostgresSaver for state persistence.
                      When provided, the subgraph state survives process crashes
                      during the review phase (the most expensive phase, with
                      4 parallel LLM calls).

    Execution flow:
        START
          │ (fan_out: all 4 agents run in parallel)
          ├──► reviewer_agent
          ├──► qa_agent
          ├──► security_agent
          └──► devops_agent
                    └──► consensus (aggregates all findings)
                           └──► END
    """
    builder = StateGraph(ReviewState)

    # ── Nodes ─────────────────────────────────────────────────────────────────
    builder.add_node("reviewer_agent", reviewer_agent_node)
    builder.add_node("qa_agent",       qa_agent_node)
    builder.add_node("security_agent", security_agent_node)
    builder.add_node("devops_agent",   devops_agent_node)
    builder.add_node("consensus",      consensus_node)

    # ── Edges ─────────────────────────────────────────────────────────────────
    # Fan-out from START → all 4 agents in parallel
    builder.add_conditional_edges(START, fan_out_review_council)

    # Each agent flows into consensus (fan-in — LangGraph waits for all)
    builder.add_edge("reviewer_agent", "consensus")
    builder.add_edge("qa_agent",       "consensus")
    builder.add_edge("security_agent", "consensus")
    builder.add_edge("devops_agent",   "consensus")

    # Consensus → end of subgraph
    builder.add_edge("consensus", END)

    return builder.compile(checkpointer=checkpointer)

