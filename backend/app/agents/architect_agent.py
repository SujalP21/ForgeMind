"""
Architect Agent — Tier 1: Planning

Designs system architecture, file tree, API contracts, and data models
from the Spec Agent's structured specification.

Architecture reference: Section 3.4

Input:  spec/requirements.json (from Spec Agent) + similar past architectures from memory
Output: architecture dict, api_contract dict, file_tree dict, data_models
"""

from __future__ import annotations

import json
import logging
from typing import ClassVar

from pydantic import BaseModel, Field

from app.agents.base import AgentInput, AgentOutput, BaseAgent
from app.agents.prompts import ARCHITECT_USER_PROMPT, get_prompt
from app.db.enums import AgentRole, AgentTier, MemoryType

logger = logging.getLogger(__name__)


# ─── Input / Output Schemas ──────────────────────────────────────────────────

class ArchitectAgentInput(AgentInput):
    """Input schema for the Architect Agent."""
    spec: dict = Field(
        ...,
        description="Structured spec from Spec Agent",
    )


class KeyDecision(BaseModel):
    """An architectural decision record."""
    decision: str
    rationale: str


class ArchitectureDesign(BaseModel):
    """Top-level architecture design."""
    pattern: str = "component_based"
    description: str = ""
    frontend_framework: str = "vanilla_js"
    backend_framework: str = "express"
    database: str = "none"
    state_management: str = ""
    key_decisions: list[KeyDecision] = Field(default_factory=list)


class FileEntry(BaseModel):
    """A single file in the project file tree."""
    path: str
    type: str = "frontend"
    description: str = ""
    agent: str = "frontend"


class FileTree(BaseModel):
    """Complete file tree for the project."""
    files: list[FileEntry] = Field(default_factory=list)


class EndpointContract(BaseModel):
    """A single API endpoint contract."""
    method: str
    path: str
    description: str = ""
    request_headers: dict = Field(default_factory=dict)
    request_body: dict = Field(default_factory=dict)
    response_body: dict = Field(default_factory=dict)
    status_codes: dict = Field(default_factory=dict)
    auth_required: bool = False


class ApiContract(BaseModel):
    """Complete API contract."""
    base_url: str = "/api"
    endpoints: list[EndpointContract] = Field(default_factory=list)


class DataModelField(BaseModel):
    """A field in a data model."""
    name: str
    type: str
    required: bool = True


class DataModel(BaseModel):
    """A data model definition."""
    name: str
    fields: list[DataModelField] = Field(default_factory=list)
    relationships: list[str] = Field(default_factory=list)


class ComponentEntry(BaseModel):
    """A component in the component map."""
    name: str
    file: str
    description: str = ""


class ComponentMap(BaseModel):
    """Frontend and backend component mapping."""
    frontend_components: list[ComponentEntry] = Field(default_factory=list)
    backend_modules: list[ComponentEntry] = Field(default_factory=list)


class ArchitectOutput(BaseModel):
    """Full architect output (validated against LLM response)."""
    architecture: ArchitectureDesign = Field(default_factory=ArchitectureDesign)
    file_tree: FileTree = Field(default_factory=FileTree)
    api_contract: ApiContract = Field(default_factory=ApiContract)
    data_models: list[DataModel] = Field(default_factory=list)
    component_map: ComponentMap = Field(default_factory=ComponentMap)


class ArchitectAgentOutput(AgentOutput):
    """Output schema for the Architect Agent (wraps ArchitectOutput for framework)."""
    architecture: dict = Field(default_factory=dict)
    api_contract: dict = Field(default_factory=dict)
    file_tree: dict = Field(default_factory=dict)
    data_models: list[dict] = Field(default_factory=list)
    files_planned: int = 0
    endpoints_planned: int = 0


# ─── Agent Implementation ────────────────────────────────────────────────────

class ArchitectAgent(BaseAgent[ArchitectAgentInput, ArchitectAgentOutput]):
    """
    Tier 1: Planning — Architect Agent

    Receives a structured spec and produces:
    1. Architecture design (patterns, frameworks, key decisions)
    2. Exhaustive file tree (every file both code agents must create)
    3. API contract (precise endpoint definitions for FE/BE decoupling)
    4. Data model definitions

    Memory integration:
    - Retrieves similar past architecture patterns
    - Stores the architecture as an architecture_pattern memory

    Observability:
    - Tracks file count, endpoint count, model count via telemetry
    """

    name: ClassVar[str] = "architect"
    role: ClassVar[AgentRole] = AgentRole.ARCHITECTURE_DESIGN
    tier: ClassVar[AgentTier] = AgentTier.PLANNING
    input_schema: ClassVar[type] = ArchitectAgentInput
    output_schema: ClassVar[type] = ArchitectAgentOutput

    def get_temperature(self) -> float:
        # Architecture needs creative but grounded reasoning
        return 0.15

    def get_max_tokens(self) -> int:
        # Architecture output can be very detailed
        return 32768

    def get_memory_types(self) -> list[str]:
        return ["architecture_pattern", "spec_template"]

    def get_memory_query(self, input_data: ArchitectAgentInput) -> str:
        # Use project description from spec as search query
        desc = input_data.spec.get("project_description", "")
        name = input_data.spec.get("project_name", "")
        features = [
            f.get("name", "")
            for f in input_data.spec.get("features", [])[:5]
        ]
        return f"{name}: {desc}. Features: {', '.join(features)}"

    async def execute(self, input_data: ArchitectAgentInput) -> ArchitectAgentOutput:
        """
        Core execution:
        1. Format prompt with spec + memory context
        2. Call LLM with structured JSON output
        3. Parse and validate the architecture
        4. Write architecture files to workspace
        5. Return structured output
        """
        # 1. Build prompt
        memory_context = self.format_memory_context()
        user_prompt = ARCHITECT_USER_PROMPT.format(
            spec_json=json.dumps(input_data.spec, indent=2),
            memory_context=memory_context,
        )

        # 2. Call LLM
        response = await self.call_llm(
            prompt=user_prompt,
            expect_json=True,
        )

        # 3. Parse and validate
        raw = self.parse_json(response.content)
        if isinstance(raw, list):
            raise ValueError("Architect Agent returned an array instead of an object")

        validated = ArchitectOutput.model_validate(raw)

        # 4. Write architecture files to workspace
        architecture_dict = validated.architecture.model_dump()
        api_contract_dict = validated.api_contract.model_dump()
        file_tree_dict = validated.file_tree.model_dump()
        data_models_list = [m.model_dump() for m in validated.data_models]

        await self.write_file(
            "spec/architecture.json",
            json.dumps(architecture_dict, indent=2),
        )
        await self.write_file(
            "spec/api_contract.json",
            json.dumps(api_contract_dict, indent=2),
        )
        await self.write_file(
            "spec/file_tree.json",
            json.dumps(file_tree_dict, indent=2),
        )
        await self.write_file(
            "spec/data_models.json",
            json.dumps(data_models_list, indent=2),
        )
        await self.write_file(
            "spec/architecture.md",
            self._generate_architecture_md(validated),
        )

        files_planned = len(validated.file_tree.files)
        endpoints_planned = len(validated.api_contract.endpoints)

        logger.info(
            "agent=architect project=%s designed: %d files, %d endpoints, %d models",
            input_data.project_id,
            files_planned,
            endpoints_planned,
            len(validated.data_models),
        )

        # 5. Return structured output
        return ArchitectAgentOutput(
            success=True,
            architecture=architecture_dict,
            api_contract=api_contract_dict,
            file_tree=file_tree_dict,
            data_models=data_models_list,
            files_planned=files_planned,
            endpoints_planned=endpoints_planned,
        )

    async def post_execute(
        self,
        input_data: ArchitectAgentInput,
        output: ArchitectAgentOutput | None,
    ) -> None:
        """Store the architecture as a memory entry for future projects."""
        if output and output.success and output.architecture:
            summary = json.dumps({
                "architecture": output.architecture,
                "api_contract": output.api_contract,
                "files_planned": output.files_planned,
                "endpoints_planned": output.endpoints_planned,
            }, indent=2)
            await self.store_memory(
                content=summary,
                memory_type=MemoryType.ARCHITECTURE_PATTERN,
                metadata={
                    "files_planned": output.files_planned,
                    "endpoints_planned": output.endpoints_planned,
                    "pattern": output.architecture.get("pattern", ""),
                },
            )

    # ─── Internal helpers ────────────────────────────────────────────────────

    def _generate_architecture_md(self, arch: ArchitectOutput) -> str:
        """Generate a human-readable architecture document."""
        d = arch.architecture
        lines = [
            "# System Architecture",
            "",
            f"> {d.description}",
            "",
            f"**Pattern:** {d.pattern}",
            f"**Frontend:** {d.frontend_framework}",
            f"**Backend:** {d.backend_framework}",
            f"**Database:** {d.database}",
            "",
        ]

        if d.key_decisions:
            lines.append("## Key Decisions")
            lines.append("")
            for dec in d.key_decisions:
                lines.append(f"- **{dec.decision}** — {dec.rationale}")
            lines.append("")

        lines.append("## File Tree")
        lines.append("")
        lines.append("| Path | Type | Agent | Description |")
        lines.append("|------|------|-------|-------------|")
        for f in arch.file_tree.files:
            lines.append(f"| `{f.path}` | {f.type} | {f.agent} | {f.description} |")
        lines.append("")

        if arch.api_contract.endpoints:
            lines.append("## API Contract")
            lines.append("")
            lines.append("| Method | Path | Description | Auth |")
            lines.append("|--------|------|-------------|------|")
            for ep in arch.api_contract.endpoints:
                auth = "✓" if ep.auth_required else "—"
                lines.append(
                    f"| {ep.method} | `{ep.path}` | {ep.description} | {auth} |"
                )
            lines.append("")

        if arch.data_models:
            lines.append("## Data Models")
            lines.append("")
            for model in arch.data_models:
                lines.append(f"### {model.name}")
                lines.append("")
                lines.append("| Field | Type | Required |")
                lines.append("|-------|------|----------|")
                for field in model.fields:
                    req = "✓" if field.required else "—"
                    lines.append(f"| {field.name} | {field.type} | {req} |")
                lines.append("")

        return "\n".join(lines)
