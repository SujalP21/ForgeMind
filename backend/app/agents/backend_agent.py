"""
Backend Agent — Tier 2: Code Generation

Generates all server-side code from the architecture blueprint,
file tree, API contract, and data models.

Architecture reference: Section 3.6

Input:  architecture, api_contract, file_tree, data_models + review findings
Output: Generated backend files written to workspace
"""

from __future__ import annotations

import json
import logging
from typing import ClassVar

from pydantic import BaseModel, Field

from app.agents.base import AgentInput, AgentOutput, BaseAgent
from app.agents.prompts import BACKEND_USER_PROMPT
from app.db.enums import AgentRole, AgentTier, MemoryType

logger = logging.getLogger(__name__)


# ─── Input / Output Schemas ──────────────────────────────────────────────────

class BackendAgentInput(AgentInput):
    """Input schema for the Backend Agent."""
    architecture: dict | None = Field(
        default=None,
        description="Architecture design from Architect Agent",
    )
    api_contract: dict | None = Field(
        default=None,
        description="API contract defining all endpoints",
    )
    file_tree: dict | None = Field(
        default=None,
        description="File tree with files assigned to 'backend' agent",
    )
    data_models: list[dict] = Field(
        default_factory=list,
        description="Data model definitions (schemas, relationships)",
    )
    review_findings: list[dict] = Field(
        default_factory=list,
        description="Review findings from previous cycle (empty on first pass)",
    )


class GeneratedFile(BaseModel):
    """A single generated file from the agent."""
    path: str
    content: str
    language: str = "javascript"
    description: str = ""


class BackendSummary(BaseModel):
    """Summary of backend generation."""
    total_files: int = 0
    endpoints_implemented: list[str] = Field(default_factory=list)
    models_implemented: list[str] = Field(default_factory=list)
    middleware_used: list[str] = Field(default_factory=list)
    notes: str = ""


class BackendLLMOutput(BaseModel):
    """Validated LLM response structure."""
    files: list[GeneratedFile] = Field(default_factory=list)
    summary: BackendSummary = Field(default_factory=BackendSummary)


class BackendAgentOutput(AgentOutput):
    """Output schema for the Backend Agent."""
    files_written: list[str] = Field(default_factory=list)
    total_files: int = 0
    endpoints_implemented: list[str] = Field(default_factory=list)
    models_implemented: list[str] = Field(default_factory=list)
    middleware_used: list[str] = Field(default_factory=list)


# ─── Agent Implementation ────────────────────────────────────────────────────

class BackendAgent(BaseAgent[BackendAgentInput, BackendAgentOutput]):
    """
    Tier 2: Code Generation — Backend Agent

    Generates ALL server-side files based on the architecture blueprint.
    Runs in PARALLEL with FrontendAgent (via LangGraph Send API).

    On revision cycles, receives review findings and regenerates files
    with targeted fixes applied.

    Key behaviors:
    - Implements ALL API endpoints matching the contract exactly
    - Generates Express.js server, route handlers, middleware, data models
    - Includes input validation, error handling, CORS configuration
    - Produces package.json with pinned dependency versions
    - Ensures a health check endpoint: GET /api/health

    Memory integration:
    - Retrieves similar past backend code patterns
    - Stores generated patterns for future projects

    Observability:
    - Tracks file count, endpoint count, model count, middleware used
    """

    name: ClassVar[str] = "backend"
    role: ClassVar[AgentRole] = AgentRole.BACKEND_CODE_GEN
    tier: ClassVar[AgentTier] = AgentTier.CODE_GEN
    input_schema: ClassVar[type] = BackendAgentInput
    output_schema: ClassVar[type] = BackendAgentOutput

    def get_temperature(self) -> float:
        # Backend code needs high precision
        return 0.1

    def get_max_tokens(self) -> int:
        # Backend can produce many files
        return 32768

    def get_memory_types(self) -> list[str]:
        return ["code_pattern"]

    def get_memory_query(self, input_data: BackendAgentInput) -> str:
        arch = input_data.architecture or {}
        desc = arch.get("description", "")
        framework = arch.get("backend_framework", "express")
        db = arch.get("database", "none")
        return f"Backend {framework} code patterns with {db}: {desc}"

    async def execute(self, input_data: BackendAgentInput) -> BackendAgentOutput:
        """
        Core execution:
        1. Filter file tree for backend-assigned files
        2. Format prompt with architecture + API contract + data models + findings
        3. Call LLM with structured JSON output
        4. Parse, validate, and write all files to workspace
        5. Return list of written file paths
        """
        architecture = input_data.architecture or {}
        api_contract = input_data.api_contract or {}
        file_tree = input_data.file_tree or {}
        data_models = input_data.data_models or []

        # 1. Identify backend files from file tree
        backend_files_expected = [
            f for f in file_tree.get("files", [])
            if f.get("agent") == "backend"
        ]
        logger.info(
            "agent=backend project=%s expecting %d files from file tree",
            input_data.project_id, len(backend_files_expected),
        )

        # 2. Format prompt
        memory_context = self.format_memory_context()
        review_findings = self.format_review_findings(
            input_data.review_findings, "backend",
        )

        user_prompt = BACKEND_USER_PROMPT.format(
            architecture_json=json.dumps(architecture, indent=2),
            file_tree_json=json.dumps(file_tree, indent=2),
            api_contract_json=json.dumps(api_contract, indent=2),
            data_models_json=json.dumps(data_models, indent=2),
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
            raise ValueError("Backend Agent returned an array instead of an object")

        validated = BackendLLMOutput.model_validate(raw)

        if not validated.files:
            raise ValueError("Backend Agent produced no files")

        # 5. Write files to workspace
        files_written: list[str] = []
        for gen_file in validated.files:
            path = gen_file.path
            # Normalise path — ensure it starts with src/backend/ if not already
            if (
                not path.startswith("src/")
                and not path.startswith("package.json")
                and not path.startswith(".")
            ):
                path = f"src/backend/{path}"

            await self.write_file(path, gen_file.content)
            files_written.append(path)

        # Verify health check endpoint is present
        health_check_present = any(
            "health" in ep.lower()
            for ep in validated.summary.endpoints_implemented
        )
        if not health_check_present:
            logger.warning(
                "agent=backend project=%s health check endpoint not reported in summary",
                input_data.project_id,
            )

        logger.info(
            "agent=backend project=%s wrote %d files, %d endpoints, %d models",
            input_data.project_id,
            len(files_written),
            len(validated.summary.endpoints_implemented),
            len(validated.summary.models_implemented),
        )

        return BackendAgentOutput(
            success=True,
            files_written=files_written,
            total_files=len(files_written),
            endpoints_implemented=validated.summary.endpoints_implemented,
            models_implemented=validated.summary.models_implemented,
            middleware_used=validated.summary.middleware_used,
        )

    async def post_execute(
        self,
        input_data: BackendAgentInput,
        output: BackendAgentOutput | None,
    ) -> None:
        """Store generated backend patterns as code_pattern memory."""
        if output and output.success and output.files_written:
            await self.store_memory(
                content=json.dumps({
                    "agent": "backend",
                    "files_written": output.files_written,
                    "endpoints": output.endpoints_implemented,
                    "models": output.models_implemented,
                    "middleware": output.middleware_used,
                }),
                memory_type=MemoryType.CODE_PATTERN,
                metadata={
                    "total_files": output.total_files,
                    "framework": (input_data.architecture or {}).get(
                        "backend_framework", "express"
                    ),
                    "database": (input_data.architecture or {}).get(
                        "database", "none"
                    ),
                },
            )
