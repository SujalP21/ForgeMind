"""
Spec Agent — Tier 1: Planning

Translates natural language user prompts into structured technical specifications.

Architecture reference: Section 3.3

Input:  User's natural language prompt + similar past specs from memory
Output: Structured spec dict (project_name, features, pages, api_endpoints, etc.)
"""

from __future__ import annotations

import json
import logging
from typing import ClassVar

import uuid
from pydantic import BaseModel, Field, AliasChoices, AliasPath

from app.agents.base import AgentInput, AgentOutput, BaseAgent, AgentContext
from app.agents.prompts import SPEC_USER_PROMPT, get_prompt
from app.db.enums import AgentRole, AgentTier, MemoryType

logger = logging.getLogger(__name__)


# ─── Input / Output Schemas ──────────────────────────────────────────────────

class SpecAgentInput(AgentInput):
    """Input schema for the Spec Agent."""
    user_prompt: str = Field(
        ...,
        min_length=10,
        max_length=50000,
        description="User's natural language requirement",
    )


class FeatureSpec(BaseModel):
    """A single feature in the specification."""
    # We auto-generate an internal ID since the LLM typically omits it
    id: str = Field(default_factory=lambda: f"F{uuid.uuid4().hex[:4].upper()}")
    name: str
    description: str
    priority: str = "must_have"
    acceptance_criteria: list[str] = Field(default_factory=list)


class PageSpec(BaseModel):
    """A page/route in the specification."""
    name: str
    route: str
    description: str
    features: list[str] = Field(default_factory=list)


class ApiEndpointSpec(BaseModel):
    """An API endpoint in the specification."""
    method: str
    path: str
    description: str
    request_body: dict = Field(default_factory=dict)
    response_body: dict = Field(default_factory=dict)
    related_features: list[str] = Field(default_factory=list)


class TechStackSpec(BaseModel):
    """Technology stack specification."""
    frontend: list[str] = Field(default_factory=lambda: ["HTML", "CSS", "JavaScript"])
    backend: list[str] = Field(default_factory=lambda: ["Node.js", "Express"])
    database: str = "none"
    deployment: str = "Vercel"


class NonFunctionalRequirements(BaseModel):
    """Non-functional requirements."""
    performance: str = ""
    security: str = ""
    accessibility: str = ""


class AssumptionSpec(BaseModel):
    """An assumption made by the agent."""
    assumption: str


class SpecOutput(BaseModel):
    """Structured specification produced by the Spec Agent."""
    project_name: str = Field(
        validation_alias=AliasChoices(
            "project_name",
            AliasPath("project", "name"),
            AliasPath("project", "project_name"),
            "name"
        )
    )
    project_description: str = Field(
        validation_alias=AliasChoices(
            "project_description",
            AliasPath("project", "description"),
            AliasPath("project", "project_description"),
            "description"
        )
    )
    tech_stack: TechStackSpec = Field(default_factory=TechStackSpec)
    features: list[FeatureSpec] = Field(default_factory=list)
    pages: list[PageSpec] = Field(default_factory=list)
    api_endpoints: list[ApiEndpointSpec] = Field(default_factory=list)
    non_functional_requirements: NonFunctionalRequirements = Field(
        default_factory=NonFunctionalRequirements,
    )
    assumptions: list[AssumptionSpec] = Field(default_factory=list)
    out_of_scope: list[str] = Field(default_factory=list)


class SpecAgentOutput(AgentOutput):
    """Output schema for the Spec Agent (wraps SpecOutput for the framework)."""
    spec: dict = Field(default_factory=dict)
    features_count: int = 0
    pages_count: int = 0
    endpoints_count: int = 0


# ─── Agent Implementation ────────────────────────────────────────────────────

class SpecAgent(BaseAgent[SpecAgentInput, SpecAgentOutput]):
    """
    Tier 1: Planning — Spec Agent

    Converts a user's natural language prompt into a structured, validated
    technical specification that the Architect Agent consumes.

    Memory integration:
    - Retrieves similar past project specs from pgvector
    - Stores the generated spec as a spec_template memory for future projects

    Observability:
    - All LLM calls tracked via BaseAgent.call_llm() telemetry
    - Logs feature count, page count, and endpoint count
    """

    name: ClassVar[str] = "spec"
    role: ClassVar[AgentRole] = AgentRole.SPEC_GENERATION
    tier: ClassVar[AgentTier] = AgentTier.PLANNING
    input_schema: ClassVar[type] = SpecAgentInput
    output_schema: ClassVar[type] = SpecAgentOutput

    def get_temperature(self) -> float:
        # Spec generation needs reasoning — slightly higher temp for creativity
        return 0.2

    def get_max_tokens(self) -> int:
        # Specs can be detailed
        return 16384

    def get_memory_types(self) -> list[str]:
        return ["spec_template"]

    def get_memory_query(self, input_data: SpecAgentInput) -> str:
        # Use the user prompt itself as the semantic search query
        return input_data.user_prompt[:500]

    async def execute(self, input_data: SpecAgentInput) -> SpecAgentOutput:
        """
        Core execution:
        1. Format prompt with user requirement + memory context
        2. Call LLM with structured JSON output
        3. Parse and validate the spec
        4. Write spec files to workspace
        5. Return structured output
        """
        # 1. Build prompt
        memory_context = self.format_memory_context()
        user_prompt = SPEC_USER_PROMPT.format(
            user_prompt=input_data.user_prompt,
            memory_context=memory_context,
        )

        # 2. Call LLM
        response = await self.call_llm(
            prompt=user_prompt,
            expect_json=True,
        )

        # 3. Parse and validate
        raw_spec = self.parse_json(response.content)
        if isinstance(raw_spec, list):
            raise ValueError("Spec Agent returned an array instead of an object")

        # Validate through Pydantic (lenient — allow extra fields)
        logger.error("RAW JSON OUTPUT: %s", json.dumps(raw_spec, indent=2))
        validated = SpecOutput.model_validate(raw_spec)
        spec_dict = validated.model_dump()

        # 4. Write spec files to workspace
        await self.write_file(
            "spec/requirements.json",
            json.dumps(spec_dict, indent=2),
        )
        await self.write_file(
            "spec/functional_spec.md",
            self._generate_markdown_spec(validated),
        )

        logger.info(
            "agent=spec project=%s generated spec: %d features, %d pages, %d endpoints",
            input_data.project_id,
            len(validated.features),
            len(validated.pages),
            len(validated.api_endpoints),
        )

        # 5. Return structured output
        return SpecAgentOutput(
            success=True,
            spec=spec_dict,
            features_count=len(validated.features),
            pages_count=len(validated.pages),
            endpoints_count=len(validated.api_endpoints),
        )

    async def post_execute(
        self,
        input_data: SpecAgentInput,
        output: SpecAgentOutput | None,
    ) -> None:
        """Store the generated spec as a memory entry for future projects."""
        if output and output.success and output.spec:
            await self.store_memory(
                content=json.dumps(output.spec, indent=2),
                memory_type=MemoryType.SPEC_TEMPLATE,
                metadata={
                    "project_name": output.spec.get("project_name", ""),
                    "features_count": output.features_count,
                    "pages_count": output.pages_count,
                    "endpoints_count": output.endpoints_count,
                },
            )

    # ─── Internal helpers ────────────────────────────────────────────────────

    def _generate_markdown_spec(self, spec: SpecOutput) -> str:
        """Generate a human-readable markdown specification document."""
        lines = [
            f"# {spec.project_name}",
            "",
            f"> {spec.project_description}",
            "",
            "## Tech Stack",
            f"- **Frontend:** {', '.join(spec.tech_stack.frontend)}",
            f"- **Backend:** {', '.join(spec.tech_stack.backend)}",
            f"- **Database:** {spec.tech_stack.database}",
            f"- **Deployment:** {spec.tech_stack.deployment}",
            "",
            "## Features",
            "",
        ]

        for feat in spec.features:
            lines.append(f"### {feat.id}: {feat.name} [{feat.priority}]")
            lines.append(f"{feat.description}")
            if feat.acceptance_criteria:
                lines.append("\n**Acceptance Criteria:**")
                for ac in feat.acceptance_criteria:
                    lines.append(f"- [ ] {ac}")
            lines.append("")

        if spec.pages:
            lines.append("## Pages")
            lines.append("")
            for page in spec.pages:
                lines.append(f"### {page.name} (`{page.route}`)")
                lines.append(f"{page.description}")
                if page.features:
                    lines.append(f"Features: {', '.join(page.features)}")
                lines.append("")

        if spec.api_endpoints:
            lines.append("## API Endpoints")
            lines.append("")
            lines.append("| Method | Path | Description |")
            lines.append("|--------|------|-------------|")
            for ep in spec.api_endpoints:
                lines.append(f"| {ep.method} | `{ep.path}` | {ep.description} |")
            lines.append("")

        if spec.assumptions:
            lines.append("## Assumptions")
            for a in spec.assumptions:
                lines.append(f"- {a.assumption}")
            lines.append("")

        if spec.out_of_scope:
            lines.append("## Out of Scope")
            for o in spec.out_of_scope:
                lines.append(f"- {o}")
            lines.append("")

        nfr = spec.non_functional_requirements
        if nfr.performance or nfr.security or nfr.accessibility:
            lines.append("## Non-Functional Requirements")
            if nfr.performance:
                lines.append(f"- **Performance:** {nfr.performance}")
            if nfr.security:
                lines.append(f"- **Security:** {nfr.security}")
            if nfr.accessibility:
                lines.append(f"- **Accessibility:** {nfr.accessibility}")
            lines.append("")

        return "\n".join(lines)
