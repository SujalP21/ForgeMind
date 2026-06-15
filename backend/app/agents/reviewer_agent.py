"""
Reviewer Agent — Tier 3: Review Council

Evaluates generated code for quality, architecture adherence, spec conformance,
best practices, and maintainability.

Architecture reference: Section 3.7
"""

from __future__ import annotations

import json
import logging
from typing import ClassVar

from pydantic import BaseModel, Field

from app.agents.base import AgentInput, AgentOutput, BaseAgent, AgentContext
from app.agents.prompts import get_prompt
from app.db.enums import AgentRole, AgentTier, MemoryType

logger = logging.getLogger(__name__)


# ─── Input / Output Schemas ──────────────────────────────────────────────────

class ReviewerInput(AgentInput):
    """Input schema for the Reviewer Agent."""
    focus_areas: list[str] = Field(default_factory=list)
    spec: dict | None = None
    architecture: dict | None = None
    api_contract: dict | None = None
    frontend_files: list[str] = Field(default_factory=list)
    backend_files: list[str] = Field(default_factory=list)
    prior_findings: list[dict] = Field(default_factory=list)


class ReviewFinding(BaseModel):
    """A single finding from the review."""
    severity: str = "medium"
    category: str = "code_quality"
    file_path: str = ""
    line_range: list[int] = Field(default_factory=list)
    description: str = ""
    suggested_fix: str = ""
    target_agent: str = "both"


class ReviewerOutput(AgentOutput):
    """Output schema for the Reviewer Agent."""
    findings: list[dict] = Field(default_factory=list)
    summary: str = ""
    recommendation: str = "approve"


# ─── Agent Implementation ────────────────────────────────────────────────────

class ReviewerAgent(BaseAgent[ReviewerInput, ReviewerOutput]):
    """
    Tier 3: Review — Reviewer Agent

    Reviews code quality, architecture adherence, and spec conformance.
    Part of the Review Council — runs in parallel with QA, Security, DevOps agents.
    """

    name: ClassVar[str] = "reviewer"
    role: ClassVar[AgentRole] = AgentRole.CODE_REVIEW
    tier: ClassVar[AgentTier] = AgentTier.REVIEW
    input_schema: ClassVar[type] = ReviewerInput
    output_schema: ClassVar[type] = ReviewerOutput

    def get_temperature(self) -> float:
        return 0.1

    def get_max_tokens(self) -> int:
        return 8192

    def get_memory_types(self) -> list[str]:
        return ["review_finding"]

    def get_memory_query(self, input_data: ReviewerInput) -> str:
        focus = ", ".join(input_data.focus_areas[:5]) if input_data.focus_areas else "general code review"
        return f"Code review findings for: {focus}"

    async def execute(self, input_data: ReviewerInput) -> ReviewerOutput:
        memory_context = self.format_memory_context()

        prior = ""
        if input_data.prior_findings:
            prior = f"\n## Prior Findings (already reported — focus on NEW issues)\n{json.dumps(input_data.prior_findings[:20], indent=2)}\n"

        user_prompt = f"""## Code Review Request

## Focus Areas
{json.dumps(input_data.focus_areas, indent=2) if input_data.focus_areas else "General code quality review"}

## Specification
{json.dumps(input_data.spec, indent=2) if input_data.spec else "Not provided"}

## Architecture
{json.dumps(input_data.architecture, indent=2) if input_data.architecture else "Not provided"}

## API Contract
{json.dumps(input_data.api_contract, indent=2) if input_data.api_contract else "Not provided"}

## Frontend Files
{json.dumps(input_data.frontend_files[:50])}

## Backend Files
{json.dumps(input_data.backend_files[:50])}
{prior}
{memory_context}

Perform a thorough code review. Return findings as defined in your system prompt."""

        response = await self.call_llm(prompt=user_prompt, expect_json=True)
        raw = self.parse_json(response.content)

        findings = raw.get("findings", [])
        validated = []
        for f in findings[:50]:
            try:
                validated.append(ReviewFinding.model_validate(f).model_dump())
            except Exception:
                validated.append(f)

        output = ReviewerOutput(
            findings=validated,
            summary=raw.get("summary", ""),
            recommendation=raw.get("recommendation", "approve"),
        )

        if validated:
            critical = [f for f in validated if f.get("severity") in ("critical", "high")]
            if critical:
                await self.store_memory(
                    content=json.dumps(critical[:5]),
                    memory_type=MemoryType.REVIEW_FINDING.value,
                )

        logger.info(
            "reviewer: %d findings, recommendation=%s",
            len(validated), output.recommendation,
        )
        return output
