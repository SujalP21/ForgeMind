"""Tests for the consensus engine (deterministic, no LLM needed)."""

import pytest
from app.orchestrator.review_council import consensus_engine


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
