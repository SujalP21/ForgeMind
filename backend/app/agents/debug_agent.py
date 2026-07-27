"""
Debug Agent — Tier 2: Code Generation

Fixes failing tests and compilation errors by analyzing test output
and producing targeted file patches.

Architecture reference: Section 3.11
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

class DebugInput(AgentInput):
    """Input schema for the Debug Agent."""
    test_failures: list[dict] = Field(default_factory=list)
    raw_output: str = ""  # Full stdout+stderr from the failed command
    execution_phase: str = "TEST"  # "INSTALL" | "TEST" | "BUILD"
    frontend_files: list[str] = Field(default_factory=list)
    backend_files: list[str] = Field(default_factory=list)
    api_contract: dict | None = None
    attempt: int = 1
    post_deploy_issues: list[dict] = Field(default_factory=list)


class FilePatch(BaseModel):
    """A file patch produced by the Debug Agent."""
    file_path: str
    description: str = ""
    content: str  # Complete new file content


class DebugOutput(AgentOutput):
    """Output schema for the Debug Agent."""
    patches: list[dict] = Field(default_factory=list)
    analysis: str = ""
    confidence: str = "medium"     # high|medium|low
    root_causes: list[str] = Field(default_factory=list)


# ─── Agent Implementation ────────────────────────────────────────────────────

class DebugAgent(BaseAgent[DebugInput, DebugOutput]):
    """
    Tier 2: Code Generation — Debug Agent

    Analyzes test failures and compilation errors, produces targeted
    file patches to fix issues. Used in both the debug loop (max 5 cycles)
    and post-deployment debug loop (max 2 cycles).
    """

    name: ClassVar[str] = "debug"
    role: ClassVar[AgentRole] = AgentRole.DEBUG_FIX
    tier: ClassVar[AgentTier] = AgentTier.CODE_GEN
    input_schema: ClassVar[type] = DebugInput
    output_schema: ClassVar[type] = DebugOutput

    def get_temperature(self) -> float:
        return 0.1  # Precise fixes

    def get_max_tokens(self) -> int:
        return 16384  # Patches can be long (full file rewrites)

    def get_memory_types(self) -> list[str]:
        return ["bug_fix", "code_pattern"]

    def get_memory_query(self, input_data: DebugInput) -> str:
        # Summarise the failure types for semantic search
        failure_types = set()
        for f in input_data.test_failures[:5]:
            if isinstance(f, dict):
                failure_types.add(f.get("test_name", f.get("error", ""))[:100])
        for issue in input_data.post_deploy_issues[:3]:
            if isinstance(issue, dict):
                failure_types.add(issue.get("description", "")[:100])
        return f"Bug fix patterns for: {'; '.join(failure_types)}"

    async def execute(self, input_data: DebugInput) -> DebugOutput:
        memory_context = self.format_memory_context()

        post_deploy = ""
        if input_data.post_deploy_issues:
            post_deploy = f"\n## Post-Deployment Issues\n{json.dumps(input_data.post_deploy_issues[:10], indent=2)}\n"

        # Include raw command output so the LLM sees actual errors even when
        # the structured failure list is sparse or empty.
        raw_section = ""
        if input_data.raw_output:
            # Truncate to last 8000 chars — errors are usually at the tail
            trimmed = input_data.raw_output[-8000:]
            raw_section = f"\n## Raw {input_data.execution_phase} Output\n```\n{trimmed}\n```\n"

        # Phase-specific guidance
        phase = input_data.execution_phase
        phase_guidance = {
            "INSTALL": (
                "The failure occurred during DEPENDENCY INSTALLATION (e.g. npm install, pip install). "
                "Common causes: invalid package names, version conflicts, missing or malformed "
                "manifest files (package.json, requirements.txt). Fix the manifest file."
            ),
            "TEST": (
                "The failure occurred during TEST EXECUTION. "
                "Analyze the test output and fix the source code or test files."
            ),
            "BUILD": (
                "The failure occurred during the PRODUCTION BUILD (e.g. npm run build, webpack). "
                "Common causes: TypeScript errors, import issues, missing modules. "
                "Fix the source code so the build succeeds."
            ),
        }.get(phase, "Analyze the failures below.")

        user_prompt = f"""## Debug Request (Attempt {input_data.attempt})

## Execution Phase
**{phase}** — {phase_guidance}

## Failures
{json.dumps(input_data.test_failures[:20], indent=2)}
{raw_section}
## API Contract
{json.dumps(input_data.api_contract, indent=2) if input_data.api_contract else "Not provided"}

## Frontend Files
{json.dumps(input_data.frontend_files[:50])}

## Backend Files
{json.dumps(input_data.backend_files[:50])}
{post_deploy}
{memory_context}

Analyze the {phase} failures and raw output above. For each failure:
1. Identify the root cause
2. Determine which file(s) need to be modified
3. Produce a complete new file content (not a diff)

Return patches as JSON as defined in your system prompt.
Include root_cause analysis and confidence level."""

        response = await self.call_llm(prompt=user_prompt, expect_json=True)
        raw = self.parse_json(response.content)

        patches = raw.get("patches", [])
        validated = []
        for p in patches[:20]:  # Cap at 20 patches
            try:
                validated.append(FilePatch.model_validate(p).model_dump())
            except Exception:
                validated.append(p)

        output = DebugOutput(
            patches=validated,
            analysis=raw.get("analysis", ""),
            confidence=raw.get("confidence", "medium"),
            root_causes=raw.get("root_causes", []),
        )

        # Write patched files to workspace
        for patch in validated:
            file_path = patch.get("file_path", "")
            content = patch.get("content", "")
            if file_path and content:
                await self.write_file(file_path, content)

        # Store successful fixes as bug_fix memory
        if validated and input_data.attempt > 1:
            # Only store after successful retry — indicates a real fix
            fix_summary = {
                "failures": [f.get("test_name", "") for f in input_data.test_failures[:5]],
                "fixes": [p.get("description", "") for p in validated[:5]],
                "attempt": input_data.attempt,
            }
            await self.store_memory(
                content=json.dumps(fix_summary),
                memory_type=MemoryType.BUG_FIX.value,
            )

        logger.info(
            "debug: attempt=%d patches=%d confidence=%s",
            input_data.attempt, len(validated), output.confidence,
        )
        return output
