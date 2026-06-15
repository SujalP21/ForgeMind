"""
QA Agent — Tier 3: Review Council

Evaluates test coverage, test quality, edge cases, and integration point validation.

Architecture reference: Section 3.8
"""

from __future__ import annotations

import json
import logging
from typing import ClassVar

from pydantic import BaseModel, Field

from app.agents.base import AgentInput, AgentOutput, BaseAgent
from app.db.enums import AgentRole, AgentTier, MemoryType

logger = logging.getLogger(__name__)


# ─── Input / Output Schemas ──────────────────────────────────────────────────

class QAInput(AgentInput):
    """Input schema for the QA Agent."""
    focus_areas: list[str] = Field(default_factory=list)
    spec: dict | None = None
    architecture: dict | None = None
    api_contract: dict | None = None
    frontend_files: list[str] = Field(default_factory=list)
    backend_files: list[str] = Field(default_factory=list)
    prior_findings: list[dict] = Field(default_factory=list)


class QAFinding(BaseModel):
    """A single QA finding."""
    severity: str = "medium"
    category: str = "test_coverage"
    file_path: str = ""
    line_range: list[int] = Field(default_factory=list)
    description: str = ""
    suggested_fix: str = ""
    target_agent: str = "both"
    test_type: str = "unit"      # unit|integration|e2e|edge_case


class QAOutput(AgentOutput):
    """Output schema for the QA Agent."""
    findings: list[dict] = Field(default_factory=list)
    summary: str = ""
    recommendation: str = "approve"
    coverage_assessment: str = ""
    missing_test_areas: list[str] = Field(default_factory=list)


# ─── Agent Implementation ────────────────────────────────────────────────────

class QAAgent(BaseAgent[QAInput, QAOutput]):
    """
    Tier 3: Review — QA Agent

    Evaluates test coverage, test quality, edge case handling,
    and integration point validation.
    """

    name: ClassVar[str] = "qa"
    role: ClassVar[AgentRole] = AgentRole.QA_REVIEW
    tier: ClassVar[AgentTier] = AgentTier.REVIEW
    input_schema: ClassVar[type] = QAInput
    output_schema: ClassVar[type] = QAOutput

    def get_temperature(self) -> float:
        return 0.1

    def get_max_tokens(self) -> int:
        return 8192

    def get_memory_types(self) -> list[str]:
        return ["code_pattern", "bug_fix"]

    def get_memory_query(self, input_data: QAInput) -> str:
        return f"Test coverage patterns and common bugs for: {', '.join(input_data.focus_areas[:5])}"

    async def execute(self, input_data: QAInput) -> QAOutput:
        memory_context = self.format_memory_context()

        prior = ""
        if input_data.prior_findings:
            prior = f"\n## Prior Findings\n{json.dumps(input_data.prior_findings[:20], indent=2)}\n"

        user_prompt = f"""## QA Review Request

## Focus Areas
{json.dumps(input_data.focus_areas, indent=2) if input_data.focus_areas else "General test coverage analysis"}

## Specification
{json.dumps(input_data.spec, indent=2) if input_data.spec else "Not provided"}

## API Contract
{json.dumps(input_data.api_contract, indent=2) if input_data.api_contract else "Not provided"}

## Frontend Files
{json.dumps(input_data.frontend_files[:50])}

## Backend Files
{json.dumps(input_data.backend_files[:50])}
{prior}
{memory_context}

Evaluate test coverage and quality. Focus on:
- Missing test coverage for critical paths
- Edge cases not handled (empty inputs, boundary values, error states)
- Test quality (are tests meaningful, not trivially passing?)
- Integration point validation (do frontend API calls match backend endpoints?)

Return findings as JSON with the same structure as the Reviewer Agent."""

        response = await self.call_llm(prompt=user_prompt, expect_json=True)
        raw = self.parse_json(response.content)

        findings = raw.get("findings", [])
        validated = []
        for f in findings[:50]:
            try:
                validated.append(QAFinding.model_validate(f).model_dump())
            except Exception:
                validated.append(f)

        output = QAOutput(
            findings=validated,
            summary=raw.get("summary", ""),
            recommendation=raw.get("recommendation", "approve"),
            coverage_assessment=raw.get("coverage_assessment", ""),
            missing_test_areas=raw.get("missing_test_areas", []),
        )

        if validated:
            bug_patterns = [f for f in validated if f.get("severity") in ("critical", "high")]
            if bug_patterns:
                await self.store_memory(
                    content=json.dumps(bug_patterns[:3]),
                    memory_type=MemoryType.BUG_FIX.value,
                )

        logger.info("qa: %d findings, recommendation=%s", len(validated), output.recommendation)
        return output
