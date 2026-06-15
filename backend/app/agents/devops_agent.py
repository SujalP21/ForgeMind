"""
DevOps Agent — Tier 3: Review Council

Reviews deployment readiness, configuration, environment variables,
build pipeline, Docker compatibility, and performance red flags.

Architecture reference: Section 3.10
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

class DevOpsInput(AgentInput):
    """Input schema for the DevOps Agent."""
    focus_areas: list[str] = Field(default_factory=list)
    spec: dict | None = None
    architecture: dict | None = None
    api_contract: dict | None = None
    frontend_files: list[str] = Field(default_factory=list)
    backend_files: list[str] = Field(default_factory=list)
    prior_findings: list[dict] = Field(default_factory=list)


class DevOpsFinding(BaseModel):
    """A single DevOps finding."""
    severity: str = "medium"
    category: str = "deployment"
    file_path: str = ""
    line_range: list[int] = Field(default_factory=list)
    description: str = ""
    suggested_fix: str = ""
    target_agent: str = "both"
    deploy_impact: str = ""        # blocks_deploy|degrades_performance|best_practice


class DevOpsOutput(AgentOutput):
    """Output schema for the DevOps Agent."""
    findings: list[dict] = Field(default_factory=list)
    summary: str = ""
    recommendation: str = "approve"
    deploy_readiness: str = "ready"      # ready|needs_fixes|blocked
    missing_configs: list[str] = Field(default_factory=list)
    env_vars_needed: list[str] = Field(default_factory=list)


# ─── Agent Implementation ────────────────────────────────────────────────────

class DevOpsAgent(BaseAgent[DevOpsInput, DevOpsOutput]):
    """
    Tier 3: Review — DevOps Agent

    Reviews deployment config, env vars, build pipeline, .gitignore, performance.
    Part of the Review Council.
    """

    name: ClassVar[str] = "devops"
    role: ClassVar[AgentRole] = AgentRole.DEVOPS_REVIEW
    tier: ClassVar[AgentTier] = AgentTier.REVIEW
    input_schema: ClassVar[type] = DevOpsInput
    output_schema: ClassVar[type] = DevOpsOutput

    def get_temperature(self) -> float:
        return 0.1

    def get_max_tokens(self) -> int:
        return 6144

    def get_memory_types(self) -> list[str]:
        return ["deploy_config", "architecture_pattern"]

    def get_memory_query(self, input_data: DevOpsInput) -> str:
        return "Deployment configuration, Docker, Vercel, environment variables"

    async def execute(self, input_data: DevOpsInput) -> DevOpsOutput:
        memory_context = self.format_memory_context()

        prior = ""
        if input_data.prior_findings:
            prior = f"\n## Prior Findings\n{json.dumps(input_data.prior_findings[:20], indent=2)}\n"

        user_prompt = f"""## DevOps Review Request

## Architecture
{json.dumps(input_data.architecture, indent=2) if input_data.architecture else "Not provided"}

## Frontend Files
{json.dumps(input_data.frontend_files[:50])}

## Backend Files
{json.dumps(input_data.backend_files[:50])}
{prior}
{memory_context}

Evaluate deployment readiness. Focus on:
- Deployment configuration (package.json scripts, vercel.json)
- Environment variables (documented? no hardcoded values?)
- Build pipeline readiness (start, dev, build, test scripts)
- Docker compatibility
- .gitignore completeness (node_modules, .env, etc.)
- Performance red flags (N+1 queries, missing caching, large bundles)
- Missing health check endpoint

Return findings as JSON. Include deploy_readiness assessment."""

        response = await self.call_llm(prompt=user_prompt, expect_json=True)
        raw = self.parse_json(response.content)

        findings = raw.get("findings", [])
        validated = []
        for f in findings[:50]:
            try:
                validated.append(DevOpsFinding.model_validate(f).model_dump())
            except Exception:
                validated.append(f)

        output = DevOpsOutput(
            findings=validated,
            summary=raw.get("summary", ""),
            recommendation=raw.get("recommendation", "approve"),
            deploy_readiness=raw.get("deploy_readiness", "ready"),
            missing_configs=raw.get("missing_configs", []),
            env_vars_needed=raw.get("env_vars_needed", []),
        )

        if validated:
            deploy_blockers = [f for f in validated if f.get("severity") in ("critical", "high")]
            if deploy_blockers:
                await self.store_memory(
                    content=json.dumps(deploy_blockers[:3]),
                    memory_type=MemoryType.DEPLOY_CONFIG.value,
                )

        logger.info("devops: %d findings, readiness=%s", len(validated), output.deploy_readiness)
        return output
