"""Tests for the consensus engine (deterministic, no LLM needed)."""

import pytest
from app.orchestrator.routing import route_after_validation
from app.orchestrator.review_council import AGENT_AUTHORITY, evaluate_review


def consensus_engine(findings):
    decision, _, score = evaluate_review(
        [dict(f, agent_name=f["agent"]) for f in findings],
        {name: "complete" for name in AGENT_AUTHORITY}, 20,
    )
    return {"decision": decision, "score": score}


def test_reviewer_offline_requires_manual_review():
    outcomes = {name: "complete" for name in AGENT_AUTHORITY}
    outcomes["security"] = "failed"
    decision, reason, _ = evaluate_review([], outcomes, 20)
    assert decision == "PENDING" and "security" in reason


class TestConsensusEngine:
    def test_approve_on_low_score(self):
        """Low-severity findings should result in APPROVE."""
        findings = [
            {"agent": "reviewer", "severity": "low", "description": "minor style issue"},
            {"agent": "qa", "severity": "low", "description": "could add more tests"},
        ]
        result = consensus_engine(findings)
        assert result["decision"] == "APPROVE"
        assert result["score"] <= 20

    def test_reject_on_high_score(self):
        """Many high/critical findings should result in REJECT."""
        findings = [
            {"agent": "security", "severity": "critical", "description": "SQL injection"},
            {"agent": "security", "severity": "critical", "description": "XSS vulnerability"},
            {"agent": "reviewer", "severity": "high", "description": "spec mismatch"},
        ]
        result = consensus_engine(findings)
        assert result["decision"] == "REJECT"
        assert result["score"] > 20

    def test_empty_findings_approves(self):
        """No findings should result in APPROVE with score 0."""
        result = consensus_engine([])
        assert result["decision"] == "APPROVE"
        assert result["score"] == 0.0

    def test_security_agent_authority_weight(self):
        """Security agent findings should carry 1.2x authority weight."""
        security_finding = [{"agent": "security", "severity": "high", "description": "issue"}]
        reviewer_finding = [{"agent": "reviewer", "severity": "high", "description": "issue"}]
        sec_result = consensus_engine(security_finding)
        rev_result = consensus_engine(reviewer_finding)
        assert sec_result["score"] > rev_result["score"]


@pytest.mark.parametrize(("result", "cycles", "route"), [
    (None, 0, "needs_review"),
    ({}, 0, "needs_review"),
    ({"passed": False}, 1, "remediate"),
    ({"passed": False}, 2, "needs_review"),
    ({"passed": True}, 2, "pass"),
])
def test_validation_requires_an_explicit_success(result, cycles, route):
    state = {"project_id": "fixture", "validation_result": result, "remediation_cycles": cycles}
    assert route_after_validation(state) == route
