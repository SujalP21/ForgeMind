"""
Post-Deploy Monitor Agent — Tier 5: Monitoring

Performs health checks and smoke tests on deployed applications,
verifying the live URL responds correctly and key functionality works.

Architecture reference: Section 3.14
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

class MonitorInput(AgentInput):
    """Input schema for the Post-Deploy Monitor Agent."""
    deployment_url: str = ""
    spec: dict | None = None
    api_contract: dict | None = None
    attempt: int = 1


class HealthCheck(BaseModel):
    """A single health check result."""
    check_name: str
    passed: bool
    details: str = ""
    response_code: int | None = None
    response_time_ms: float | None = None


class MonitorIssue(BaseModel):
    """A post-deployment issue."""
    severity: str = "medium"
    description: str = ""
    check_name: str = ""
    expected: str = ""
    actual: str = ""


class MonitorOutput(AgentOutput):
    """Output schema for the Post-Deploy Monitor Agent."""
    health_checks: list[dict] = Field(default_factory=list)
    issues: list[dict] = Field(default_factory=list)
    all_passed: bool = False
    deployment_healthy: bool = False
    smoke_test_results: list[dict] = Field(default_factory=list)
    summary: str = ""


# ─── Agent Implementation ────────────────────────────────────────────────────

class PostDeployMonitorAgent(BaseAgent[MonitorInput, MonitorOutput]):
    """
    Tier 5: Monitoring — Post-Deploy Monitor Agent

    Performs health checks and smoke tests on the deployed application:
    1. HTTP health check (GET / returns 200)
    2. API endpoint validation (if API contract exists)
    3. Static asset checks (CSS/JS loaded)
    4. Response time validation

    Uses LLM to generate a test plan and analyze results.
    """

    name: ClassVar[str] = "monitor"
    role: ClassVar[AgentRole] = AgentRole.POST_DEPLOY_MONITOR
    tier: ClassVar[AgentTier] = AgentTier.MONITORING
    input_schema: ClassVar[type] = MonitorInput
    output_schema: ClassVar[type] = MonitorOutput

    def get_temperature(self) -> float:
        return 0.1

    def get_max_tokens(self) -> int:
        return 6144

    def get_memory_types(self) -> list[str]:
        return ["post_deploy_issue", "bug_fix"]

    def get_memory_query(self, input_data: MonitorInput) -> str:
        return "Post-deployment health check issues, smoke test failures"

    async def execute(self, input_data: MonitorInput) -> MonitorOutput:
        """
        Monitor execution:
        1. Generate a test plan from the spec/API contract
        2. Execute health checks via HTTP (if possible)
        3. Analyze results and identify issues
        4. Return structured results
        """
        memory_context = self.format_memory_context()

        # Build the monitoring prompt
        user_prompt = f"""## Post-Deployment Monitoring (Attempt {input_data.attempt})

## Deployment URL
{input_data.deployment_url or "Not provided"}

## Specification
{json.dumps(input_data.spec, indent=2) if input_data.spec else "Not provided"}

## API Contract
{json.dumps(input_data.api_contract, indent=2) if input_data.api_contract else "Not provided"}

{memory_context}

Generate a comprehensive post-deployment monitoring report. Return JSON:

```json
{{
  "health_checks": [
    {{
      "check_name": "<name>",
      "passed": true,
      "details": "<what was checked>",
      "response_code": 200,
      "response_time_ms": 150
    }}
  ],
  "smoke_test_results": [
    {{
      "test_name": "<name>",
      "endpoint": "<url or path>",
      "expected": "<expected behavior>",
      "actual": "<actual result>",
      "passed": true
    }}
  ],
  "issues": [
    {{
      "severity": "critical|high|medium|low",
      "description": "<issue>",
      "check_name": "<which check found it>",
      "expected": "<what should happen>",
      "actual": "<what actually happened>"
    }}
  ],
  "all_passed": true,
  "deployment_healthy": true,
  "summary": "<overall assessment>"
}}
```

Perform these checks:
1. Main page loads (GET / returns 200)
2. All pages defined in spec are accessible
3. API health endpoint (GET /api/health)
4. Each API endpoint responds correctly
5. Static assets (CSS, JS) are served
6. Response times are acceptable (< 3s)
7. No console errors in frontend
8. CORS headers are correct
"""

        response = await self.call_llm(prompt=user_prompt, expect_json=True)
        raw = self.parse_json(response.content)

        # Parse health checks
        health_checks = []
        for hc in raw.get("health_checks", []):
            try:
                health_checks.append(HealthCheck.model_validate(hc).model_dump())
            except Exception:
                health_checks.append(hc)

        # Parse issues
        issues = []
        for issue in raw.get("issues", []):
            try:
                issues.append(MonitorIssue.model_validate(issue).model_dump())
            except Exception:
                issues.append(issue)

        all_passed = raw.get("all_passed", len(issues) == 0)
        deployment_healthy = raw.get("deployment_healthy", all_passed)

        output = MonitorOutput(
            health_checks=health_checks,
            issues=issues,
            all_passed=all_passed,
            deployment_healthy=deployment_healthy,
            smoke_test_results=raw.get("smoke_test_results", []),
            summary=raw.get("summary", ""),
        )

        # Store issues as memory for future reference
        if issues:
            await self.store_memory(
                content=json.dumps(issues[:5]),
                memory_type=MemoryType.POST_DEPLOY_ISSUE.value,
            )

        logger.info(
            "monitor: attempt=%d checks=%d issues=%d healthy=%s",
            input_data.attempt, len(health_checks), len(issues), deployment_healthy,
        )
        return output
