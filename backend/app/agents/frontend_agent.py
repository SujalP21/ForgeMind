"""
Frontend Agent — Tier 2: Code Generation

Generates all frontend/client-side code from the architecture blueprint,
file tree, and API contract.

Architecture reference: Section 3.5

Input:  architecture, api_contract, file_tree + review findings (on revision cycles)
Output: Generated frontend files written to workspace
"""

from __future__ import annotations

import json
import logging
from typing import ClassVar

from pydantic import BaseModel, Field

from app.agents.base import AgentInput, AgentOutput, BaseAgent
from app.agents.prompts import FRONTEND_USER_PROMPT
from app.db.enums import AgentRole, AgentTier, MemoryType

logger = logging.getLogger(__name__)


# ─── Input / Output Schemas ──────────────────────────────────────────────────

class FrontendAgentInput(AgentInput):
    """Input schema for the Frontend Agent."""
    architecture: dict | None = Field(
        default=None,
        description="Architecture design from Architect Agent",
    )
    api_contract: dict | None = Field(
        default=None,
        description="API contract for frontend-backend decoupling",
    )
    file_tree: dict | None = Field(
        default=None,
        description="File tree with files assigned to 'frontend' agent",
    )
    review_findings: list[dict] = Field(
        default_factory=list,
        description="Review findings from previous cycle (empty on first pass)",
    )


class GeneratedFile(BaseModel):
    """A single generated file from the agent."""
    path: str
    content: str
    language: str = "html"
    description: str = ""


class FrontendSummary(BaseModel):
    """Summary of frontend generation."""
    total_files: int = 0
    components_implemented: list[str] = Field(default_factory=list)
    api_integrations: list[str] = Field(default_factory=list)
    notes: str = ""


class FrontendLLMOutput(BaseModel):
    """Validated LLM response structure."""
    files: list[GeneratedFile] = Field(default_factory=list)
    summary: FrontendSummary = Field(default_factory=FrontendSummary)


class FrontendAgentOutput(AgentOutput):
    """Output schema for the Frontend Agent."""
    files_written: list[str] = Field(default_factory=list)
    total_files: int = 0
    components_implemented: list[str] = Field(default_factory=list)
    api_integrations: list[str] = Field(default_factory=list)


# ─── Agent Implementation ────────────────────────────────────────────────────

class FrontendAgent(BaseAgent[FrontendAgentInput, FrontendAgentOutput]):
    """
    Tier 2: Code Generation — Frontend Agent

    Generates ALL frontend files based on the architecture blueprint.
    Runs in PARALLEL with BackendAgent (via LangGraph Send API).

    On revision cycles, receives review findings and regenerates files
    with targeted fixes applied.

    Memory integration:
    - Retrieves similar past code patterns
    - Stores generated code patterns for future projects

    Observability:
    - Tracks file count, component count, API integration count
    """

    name: ClassVar[str] = "frontend"
    role: ClassVar[AgentRole] = AgentRole.FRONTEND_CODE_GEN
    tier: ClassVar[AgentTier] = AgentTier.CODE_GEN
    input_schema: ClassVar[type] = FrontendAgentInput
    output_schema: ClassVar[type] = FrontendAgentOutput

    def get_temperature(self) -> float:
        # Code gen needs precision
        return 0.1

    def get_max_tokens(self) -> int:
        # Frontend can produce many files
        return 32768

    def get_memory_types(self) -> list[str]:
        return ["code_pattern"]

    def get_memory_query(self, input_data: FrontendAgentInput) -> str:
        arch = input_data.architecture or {}
        desc = arch.get("description", "")
        framework = arch.get("frontend_framework", "vanilla_js")
        return f"Frontend {framework} code patterns: {desc}"

    async def execute(self, input_data: FrontendAgentInput) -> FrontendAgentOutput:
        """
        Core execution:
        1. Filter file tree for frontend-assigned files
        2. Format prompt with architecture + API contract + findings
        3. Call LLM with structured JSON output
        4. Parse, validate, and write all files to workspace
        5. Return list of written file paths
        """
        architecture = input_data.architecture or {}
        api_contract = input_data.api_contract or {}
        file_tree = input_data.file_tree or {}

        # 1. Identify frontend files from file tree
        frontend_files_expected = [
            f for f in file_tree.get("files", [])
            if f.get("agent") == "frontend"
        ]
        logger.info(
            "agent=frontend project=%s expecting %d files from file tree",
            input_data.project_id, len(frontend_files_expected),
        )

        # 2. Format prompt
        memory_context = self.format_memory_context()
        review_findings = self.format_review_findings(
            input_data.review_findings, "frontend",
        )

        user_prompt = FRONTEND_USER_PROMPT.format(
            architecture_json=json.dumps(architecture, indent=2),
            file_tree_json=json.dumps(file_tree, indent=2),
            api_contract_json=json.dumps(api_contract, indent=2),
            review_findings=review_findings,
            memory_context=memory_context,
        )

        # 3. Call LLM
        response = await self.call_llm(
            prompt=user_prompt,
            expect_json=True,
        )

        # 4. Parse and validate
        raw = self.parse_json(response.content)
        if isinstance(raw, list):
            raise ValueError("Frontend Agent returned an array instead of an object")

        validated = FrontendLLMOutput.model_validate(raw)

        if not validated.files:
            raise ValueError("Frontend Agent produced no files")

        # Determine whether this is a frontend-only project.
        # When there is no backend, files go directly at the project root
        # so that package.json sits where the sandbox executes npm commands
        # (/tmp/projects/<project_id>/).
        # For full-stack projects, files go under src/frontend/ to avoid
        # collisions with backend files.
        _no_backend = {"", "none", "n/a", "null"}
        backend_fw = (architecture.get("backend_framework") or "").strip().lower()
        is_frontend_only = backend_fw in _no_backend

        # 5. Write files to workspace
        files_written: list[str] = []
        for gen_file in validated.files:
            path = gen_file.path

            # Normalise: strip any existing frontend directory prefix so we
            # start from a bare relative path.  The LLM/Architect may return
            # "app.js", "frontend/app.js", or "src/frontend/app.js".
            if path.startswith("src/frontend/"):
                path = path[len("src/frontend/"):]
            elif path.startswith("frontend/"):
                path = path[len("frontend/"):]

            if is_frontend_only:
                # Frontend-only: files live at the project root.
                pass  # path is already bare
            else:
                # Full-stack: namespace under src/frontend/ to avoid
                # collisions with backend files.
                if not path.startswith("public/"):
                    path = f"src/frontend/{path}"

            await self.write_file(path, gen_file.content)
            files_written.append(path)

        logger.info(
            "agent=frontend project=%s wrote %d files, %d components, %d API integrations",
            input_data.project_id,
            len(files_written),
            len(validated.summary.components_implemented),
            len(validated.summary.api_integrations),
        )

        return FrontendAgentOutput(
            success=True,
            files_written=files_written,
            total_files=len(files_written),
            components_implemented=validated.summary.components_implemented,
            api_integrations=validated.summary.api_integrations,
        )

    async def post_execute(
        self,
        input_data: FrontendAgentInput,
        output: FrontendAgentOutput | None,
    ) -> None:
        """Store generated frontend patterns as code_pattern memory."""
        if output and output.success and output.files_written:
            # Store a summary, not the full code (to keep memory entries manageable)
            await self.store_memory(
                content=json.dumps({
                    "agent": "frontend",
                    "files_written": output.files_written,
                    "components": output.components_implemented,
                    "api_integrations": output.api_integrations,
                }),
                memory_type=MemoryType.CODE_PATTERN,
                metadata={
                    "total_files": output.total_files,
                    "framework": (input_data.architecture or {}).get(
                        "frontend_framework", "vanilla_js"
                    ),
                },
            )
