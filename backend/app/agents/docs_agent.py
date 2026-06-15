"""
Docs Agent — Tier 4: Delivery

Generates README, API documentation, and inline code comments.

Architecture reference: Section 3.12
"""

from __future__ import annotations

import json
import logging
from typing import ClassVar

from pydantic import Field

from app.agents.base import AgentInput, AgentOutput, BaseAgent
from app.db.enums import AgentRole, AgentTier, MemoryType

logger = logging.getLogger(__name__)


# ─── Input / Output Schemas ──────────────────────────────────────────────────

class DocsInput(AgentInput):
    """Input schema for the Docs Agent."""
    spec: dict | None = None
    api_contract: dict | None = None
    frontend_files: list[str] = Field(default_factory=list)
    backend_files: list[str] = Field(default_factory=list)


class DocsOutput(AgentOutput):
    """Output schema for the Docs Agent."""
    files_written: list[str] = Field(default_factory=list)
    readme_generated: bool = False
    api_docs_generated: bool = False
    summary: str = ""


# ─── Agent Implementation ────────────────────────────────────────────────────

class DocsAgent(BaseAgent[DocsInput, DocsOutput]):
    """
    Tier 4: Delivery — Docs Agent

    Generates project documentation:
    - README.md with setup instructions, feature list, tech stack
    - API.md with endpoint documentation
    - CONTRIBUTING.md (if applicable)
    """

    name: ClassVar[str] = "docs"
    role: ClassVar[AgentRole] = AgentRole.DOC_GENERATION
    tier: ClassVar[AgentTier] = AgentTier.DELIVERY
    input_schema: ClassVar[type] = DocsInput
    output_schema: ClassVar[type] = DocsOutput

    def get_temperature(self) -> float:
        return 0.3  # Slightly creative for well-written docs

    def get_max_tokens(self) -> int:
        return 12288

    def get_memory_types(self) -> list[str]:
        return ["spec_template"]

    def get_memory_query(self, input_data: DocsInput) -> str:
        project_name = ""
        if input_data.spec:
            project_name = input_data.spec.get("project_name", "")
        return f"Documentation templates for: {project_name}"

    async def execute(self, input_data: DocsInput) -> DocsOutput:
        memory_context = self.format_memory_context()

        user_prompt = f"""## Documentation Generation Request

## Specification
{json.dumps(input_data.spec, indent=2) if input_data.spec else "Not provided"}

## API Contract
{json.dumps(input_data.api_contract, indent=2) if input_data.api_contract else "Not provided"}

## Frontend Files
{json.dumps(input_data.frontend_files[:50])}

## Backend Files
{json.dumps(input_data.backend_files[:50])}

{memory_context}

Generate comprehensive project documentation. Return a JSON object:

```json
{{
  "files": [
    {{
      "path": "<relative/path>",
      "content": "<complete file content>",
      "type": "readme|api_docs|contributing|changelog"
    }}
  ],
  "summary": "<brief description of what was documented>"
}}
```

Required files:
1. README.md — project name, description, features, tech stack, setup instructions, usage, API overview
2. API.md — all endpoints with method, path, request/response examples (if API exists)

Rules:
- Use clear markdown formatting with badges, headers, code blocks
- Include installation steps (npm install, npm start)
- Document all environment variables needed
- Add example API calls with curl or fetch
"""

        response = await self.call_llm(prompt=user_prompt, expect_json=True)
        raw = self.parse_json(response.content)

        files_written: list[str] = []
        readme_generated = False
        api_docs_generated = False

        for file_entry in raw.get("files", []):
            path = file_entry.get("path", "")
            content = file_entry.get("content", "")
            if path and content:
                await self.write_file(path, content)
                files_written.append(path)
                if "readme" in path.lower():
                    readme_generated = True
                if "api" in path.lower():
                    api_docs_generated = True

        output = DocsOutput(
            files_written=files_written,
            readme_generated=readme_generated,
            api_docs_generated=api_docs_generated,
            summary=raw.get("summary", f"Generated {len(files_written)} documentation files"),
        )

        logger.info("docs: generated %d files (readme=%s, api=%s)",
                     len(files_written), readme_generated, api_docs_generated)
        return output
