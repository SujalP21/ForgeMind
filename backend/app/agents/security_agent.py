"""
Security Agent — Tier 3: Review Council

Scans generated code for OWASP Top 10 vulnerabilities, secrets exposure,
input validation gaps, CORS issues, and dependency risks.

Architecture reference: Section 3.9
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

class SecurityInput(AgentInput):
    """Input schema for the Security Agent."""
    focus_areas: list[str] = Field(default_factory=list)
    spec: dict | None = None
    architecture: dict | None = None
    api_contract: dict | None = None
    frontend_files: list[str] = Field(default_factory=list)
    backend_files: list[str] = Field(default_factory=list)
    prior_findings: list[dict] = Field(default_factory=list)


class SecurityFinding(BaseModel):
    """A single security finding."""
    severity: str = "medium"
    category: str = "security"
    file_path: str = ""
    line_range: list[int] = Field(default_factory=list)
    description: str = ""
    suggested_fix: str = ""
    target_agent: str = "both"
    owasp_category: str = ""       # A01:2021, A02:2021, etc.
    cwe_id: str = ""               # CWE-79, CWE-89, etc.


class SecurityOutput(AgentOutput):
    """Output schema for the Security Agent."""
    findings: list[dict] = Field(default_factory=list)
    summary: str = ""
    recommendation: str = "approve"
    risk_level: str = "low"          # low|medium|high|critical
    owasp_coverage: list[str] = Field(default_factory=list)


# ─── Agent Implementation ────────────────────────────────────────────────────

class SecurityAgent(BaseAgent[SecurityInput, SecurityOutput]):
    """
    Tier 3: Review — Security Agent

    Scans code for OWASP Top 10 vulnerabilities, secrets, input validation gaps.
    Part of the Review Council.
    """

    name: ClassVar[str] = "security"
    role: ClassVar[AgentRole] = AgentRole.SECURITY_REVIEW
    tier: ClassVar[AgentTier] = AgentTier.REVIEW
    input_schema: ClassVar[type] = SecurityInput
    output_schema: ClassVar[type] = SecurityOutput

    def get_temperature(self) -> float:
        return 0.05  # Maximum precision for security analysis

    def get_max_tokens(self) -> int:
        return 8192

    def get_memory_types(self) -> list[str]:
        return ["review_finding"]

    def get_memory_query(self, input_data: SecurityInput) -> str:
        return "Security vulnerabilities, OWASP issues, XSS, injection, CSRF patterns"

    async def execute(self, input_data: SecurityInput) -> SecurityOutput:
        memory_context = self.format_memory_context()

        prior = ""
        if input_data.prior_findings:
            prior = f"\n## Prior Findings\n{json.dumps(input_data.prior_findings[:20], indent=2)}\n"

        user_prompt = f"""## Security Review Request

## Focus Areas
{json.dumps(input_data.focus_areas, indent=2) if input_data.focus_areas else "Full OWASP Top 10 scan"}

## API Contract
{json.dumps(input_data.api_contract, indent=2) if input_data.api_contract else "Not provided"}

## Frontend Files
{json.dumps(input_data.frontend_files[:50])}

## Backend Files
{json.dumps(input_data.backend_files[:50])}
{prior}
{memory_context}

Scan ALL code files for security vulnerabilities. Focus on:
1. A01:2021 Broken Access Control
2. A02:2021 Cryptographic Failures
3. A03:2021 Injection (SQL, NoSQL, OS, LDAP, XSS)
4. A04:2021 Insecure Design
5. A05:2021 Security Misconfiguration
6. A06:2021 Vulnerable Components
7. A07:2021 Auth Failures
8. A08:2021 Software Integrity Failures
9. A09:2021 Logging Failures
10. A10:2021 SSRF

Also check:
- Hardcoded secrets, API keys, tokens in source code
- Missing input validation / sanitisation
- CORS policy issues
- Missing Content-Security-Policy headers
- Insecure cookie configuration

Return findings as JSON. Include owasp_category and cwe_id where applicable."""

        response = await self.call_llm(prompt=user_prompt, expect_json=True)
        raw = self.parse_json(response.content)

        findings = raw.get("findings", [])
        validated = []
        for f in findings[:50]:
            try:
                validated.append(SecurityFinding.model_validate(f).model_dump())
            except Exception:
                validated.append(f)

        # Determine overall risk level
        severities = [f.get("severity", "low") for f in validated]
        if "critical" in severities:
            risk_level = "critical"
        elif "high" in severities:
            risk_level = "high"
        elif "medium" in severities:
            risk_level = "medium"
        else:
            risk_level = "low"

        output = SecurityOutput(
            findings=validated,
            summary=raw.get("summary", ""),
            recommendation=raw.get("recommendation", "approve"),
            risk_level=risk_level,
            owasp_coverage=raw.get("owasp_coverage", []),
        )

        if validated:
            critical = [f for f in validated if f.get("severity") in ("critical", "high")]
            if critical:
                await self.store_memory(
                    content=json.dumps(critical[:5]),
                    memory_type=MemoryType.REVIEW_FINDING.value,
                )

        logger.info("security: %d findings, risk=%s, recommendation=%s",
                     len(validated), risk_level, output.recommendation)
        return output
