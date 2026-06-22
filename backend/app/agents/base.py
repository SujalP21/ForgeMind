"""
BaseAgent — production-ready abstract base for all 13 platform agents.

Architecture reference: Sections 3.x (Agent Roles), 2.2 (Registry), 2.8 (LLM Gateway)

Every agent inherits this class to get:
- Async execution lifecycle (pre_execute → execute → post_execute)
- Dependency injection via AgentContext dataclass
- Memory retrieval (pgvector semantic search) and memory storage
- LLM routing with model preference / fallback from Agent Registry
- Automatic retries with exponential backoff
- Telemetry (structured logging, cost recording)
- Artifact persistence (file writing to project workspace)
- Structured output parsing (JSON extraction from LLM responses)
- Project context and task context threading
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import get_settings
from app.db.enums import AgentRole, AgentTier, MemoryType

logger = logging.getLogger(__name__)


# ─── Pydantic schemas for agent I/O ──────────────────────────────────────────

class AgentInput(BaseModel):
    """Base input schema — every agent subclass defines its own."""
    project_id: str
    class Config:
        extra = "allow"


class AgentOutput(BaseModel):
    """Base output schema — every agent subclass defines its own."""
    success: bool = True
    error: str | None = None
    class Config:
        extra = "allow"


InputT = TypeVar("InputT", bound=AgentInput)
OutputT = TypeVar("OutputT", bound=AgentOutput)


# ─── Agent execution context (dependency injection) ──────────────────────────

@dataclass
class AgentContext:
    """
    Injected into every agent invocation by the AgentRunner.
    Holds all external dependencies so agents are testable in isolation.
    """
    project_id: str
    task_id: str | None = None

    # External dependencies — injected by AgentRunner
    llm_gateway: Any = None          # LLMGateway instance
    memory_service: Any = None       # MemoryService instance
    db_session_factory: Any = None   # async_session_factory callable

    # Agent Registry metadata (loaded from DB)
    system_prompt: str = ""
    model_preference: str = ""
    model_fallback: str = ""
    prompt_version: int = 1

    # Workspace path for file I/O
    workspace_path: str = ""

    # Memory results injected before execution
    memory_context: list[dict] = field(default_factory=list)

    # Accumulated telemetry for this invocation
    llm_calls: list[dict] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cost_usd: float = 0.0
    started_at: float = 0.0
    finished_at: float = 0.0


# ─── LLM response wrapper ───────────────────────────────────────────────────

@dataclass
class LLMResponse:
    """Standardised LLM response from the gateway."""
    content: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    raw: dict = field(default_factory=dict)


# ─── Base Agent ──────────────────────────────────────────────────────────────

# ── Coroutine-local agent context ─────────────────────────────────────────────
# Uses contextvars so concurrent coroutines sharing the same singleton agent
# instance get isolated AgentContext values (H-2 fix for fan-out safety).
_agent_context_var: contextvars.ContextVar[AgentContext] = contextvars.ContextVar(
    "agent_context",
)


class BaseAgent(ABC, Generic[InputT, OutputT]):
    """
    Abstract base class for all platform agents.

    Subclasses MUST define:
    - name: str                        — unique agent identifier
    - role: AgentRole                  — the agent's functional role
    - execute(input_data) -> output    — core agent logic

    Subclasses SHOULD override:
    - input_schema / output_schema     — Pydantic models for validation
    - pre_execute()        — setup/enrichment before core logic
    - post_execute()       — teardown / memory storage after core logic
    - get_temperature()    — LLM sampling temperature
    - get_max_tokens()     — LLM max output tokens
    """

    # ── Class-level identity (set by each subclass) ──────────────────────────
    name: ClassVar[str] = ""
    role: ClassVar[AgentRole] = AgentRole.SPEC_GENERATION
    tier: ClassVar[AgentTier] = AgentTier.CODE_GEN

    # ── I/O schema types (set by each subclass) ──────────────────────────────
    input_schema: ClassVar[type[AgentInput]] = AgentInput
    output_schema: ClassVar[type[AgentOutput]] = AgentOutput

    # ── Retry configuration ──────────────────────────────────────────────────
    MAX_RETRIES: ClassVar[int] = 3
    RETRY_BASE_DELAY: ClassVar[float] = 2.0     # seconds
    RETRY_MAX_DELAY: ClassVar[float] = 30.0     # seconds

    def __init__(self) -> None:
        """Agents are stateless singletons — all per-run state is in AgentContext via contextvars."""
        pass

    @property
    def ctx(self) -> AgentContext:
        try:
            return _agent_context_var.get()
        except LookupError:
            raise RuntimeError(f"{self.name}: AgentContext not set. Use run() entry point.")

    # ─── Primary entry point (called by AgentRunner) ─────────────────────────

    async def run(self, context: AgentContext, raw_input: dict) -> dict:
        """
        Full lifecycle execution:
        1. Validate input
        2. Enrich with memory
        3. Pre-execute hook
        4. Execute with retries
        5. Post-execute hook
        6. Validate output
        7. Return result dict

        Returns the output as a plain dict (not Pydantic model) for JSON serialisation.
        """
        # Use contextvars token so this coroutine gets its own isolated context.
        # Other coroutines sharing this singleton agent instance are unaffected.
        ctx_token = _agent_context_var.set(context)
        context.started_at = time.monotonic()

        try:
            # 1. Validate input
            try:
                validated_input = self.input_schema.model_validate(raw_input)
            except ValidationError as exc:
                logger.error(
                    "agent=%s project=%s input validation failed: %s",
                    self.name, context.project_id, exc,
                )
                return self._error_output(f"Input validation failed: {exc}")

            # 2. Enrich with memory
            try:
                context.memory_context = await self._retrieve_memory(validated_input)
            except Exception as exc:
                logger.warning(
                    "agent=%s project=%s memory retrieval failed (non-fatal): %s",
                    self.name, context.project_id, exc,
                )
                context.memory_context = []

            # 3. Pre-execute hook
            try:
                await self.pre_execute(validated_input)
            except Exception as exc:
                logger.error(
                    "agent=%s project=%s pre_execute failed: %s",
                    self.name, context.project_id, exc,
                )
                return self._error_output(f"Pre-execute failed: {exc}")

            # 4. Execute with retries
            result: OutputT | None = None
            last_error: Exception | None = None

            for attempt in range(1, self.MAX_RETRIES + 1):
                try:
                    logger.info(
                        "agent=%s project=%s attempt=%d/%d starting",
                        self.name, context.project_id, attempt, self.MAX_RETRIES,
                    )
                    result = await self.execute(validated_input)
                    last_error = None
                    break  # success
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "agent=%s project=%s attempt=%d/%d failed: %s",
                        self.name, context.project_id, attempt, self.MAX_RETRIES, exc,
                    )
                    if attempt < self.MAX_RETRIES:
                        delay = min(
                            self.RETRY_BASE_DELAY * (2 ** (attempt - 1)),
                            self.RETRY_MAX_DELAY,
                        )
                        logger.info(
                            "agent=%s retrying in %.1fs...", self.name, delay,
                        )
                        await asyncio.sleep(delay)

            if last_error is not None:
                logger.error(
                    "agent=%s project=%s all %d attempts exhausted: %s",
                    self.name, context.project_id, self.MAX_RETRIES, last_error,
                )
                return self._error_output(
                    f"Agent {self.name} failed after {self.MAX_RETRIES} attempts: {last_error}"
                )

            # 5. Post-execute hook
            try:
                await self.post_execute(validated_input, result)
            except Exception as exc:
                logger.warning(
                    "agent=%s project=%s post_execute failed (non-fatal): %s",
                    self.name, context.project_id, exc,
                )

            context.finished_at = time.monotonic()
            elapsed = context.finished_at - context.started_at

            logger.info(
                "agent=%s project=%s completed in %.2fs (tokens: %d prompt, %d completion, $%.6f)",
                self.name, context.project_id, elapsed,
                context.total_prompt_tokens, context.total_completion_tokens,
                context.total_cost_usd,
            )

            # 6. Return serialised result
            return result.model_dump() if result else self._error_output("No result produced")

        finally:
            # Reset contextvars token — ensures isolation even on early returns
            _agent_context_var.reset(ctx_token)

    # ─── Abstract method: core logic ─────────────────────────────────────────

    @abstractmethod
    async def execute(self, input_data: InputT) -> OutputT:
        """
        Core agent logic. Subclasses implement this.

        Has access to:
        - self.ctx           — AgentContext with all dependencies
        - self.call_llm()    — LLM invocation with routing + telemetry
        - self.write_file()  — Write artifact to workspace
        - self.read_file()   — Read file from workspace
        - self.parse_json()  — Extract JSON from LLM response
        """
        ...

    # ─── Hooks for subclasses ────────────────────────────────────────────────

    async def pre_execute(self, input_data: InputT) -> None:
        """Optional setup before execute(). Override in subclass."""
        pass

    async def post_execute(self, input_data: InputT, output: OutputT | None) -> None:
        """Optional teardown after execute(). Override to store memories."""
        pass

    def get_memory_types(self) -> list[str]:
        """Memory types this agent searches. Override per agent."""
        from app.services.memory_service import AGENT_MEMORY_TYPES
        return AGENT_MEMORY_TYPES.get(self.name, [])

    def get_memory_query(self, input_data: InputT) -> str:
        """Semantic search query for memory retrieval. Override for custom queries."""
        return f"{self.name} agent task for project {input_data.project_id}"

    def get_temperature(self) -> float:
        """LLM sampling temperature. Override per agent."""
        return 0.1

    def get_max_tokens(self) -> int:
        """LLM max output tokens. Override per agent."""
        return 8192

    # ─── LLM invocation (with routing + telemetry) ───────────────────────────

    async def call_llm(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        expect_json: bool = False,
    ) -> LLMResponse:
        """
        Call the LLM via the gateway with automatic model routing, fallback,
        and telemetry recording.

        Args:
            prompt: The user/agent prompt.
            system_prompt: Overrides the agent's registered system prompt.
            temperature: Overrides get_temperature().
            max_tokens: Overrides get_max_tokens().
            model: Overrides the agent's preferred model.
            expect_json: If True, appends JSON-mode instructions.

        Returns:
            LLMResponse with content, usage, cost.
        """
        ctx = self.ctx
        gateway = ctx.llm_gateway
        if gateway is None:
            raise RuntimeError(f"{self.name}: LLM gateway not injected in AgentContext")

        resolved_system = system_prompt or ctx.system_prompt
        resolved_model = model or ctx.model_preference
        resolved_temp = temperature if temperature is not None else self.get_temperature()
        resolved_max = max_tokens or self.get_max_tokens()

        if expect_json:
            resolved_system += (
                "\n\nIMPORTANT: You MUST respond with valid JSON only. "
                "Do not include markdown fences, explanations, or text outside the JSON object."
            )

        raw = await gateway.generate(
            prompt=prompt,
            system_prompt=resolved_system,
            model=resolved_model,
            temperature=resolved_temp,
            max_tokens=resolved_max,
            fallback_model=ctx.model_fallback,
        )

        response = LLMResponse(
            content=raw.get("content", ""),
            model=raw.get("model", resolved_model),
            provider=raw.get("provider", "unknown"),
            prompt_tokens=raw.get("prompt_tokens", 0),
            completion_tokens=raw.get("completion_tokens", 0),
            cost_usd=raw.get("cost_usd", 0.0),
            raw=raw,
        )

        # Accumulate telemetry
        ctx.total_prompt_tokens += response.prompt_tokens
        ctx.total_completion_tokens += response.completion_tokens
        ctx.total_cost_usd += response.cost_usd
        ctx.llm_calls.append({
            "model": response.model,
            "provider": response.provider,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "cost_usd": response.cost_usd,
        })

        logger.debug(
            "agent=%s project=%s llm_call model=%s tokens=%d+%d cost=$%.6f",
            self.name, ctx.project_id,
            response.model, response.prompt_tokens,
            response.completion_tokens, response.cost_usd,
        )

        return response

    # ─── Structured output parsing ───────────────────────────────────────────

    def parse_json(self, text: str) -> dict | list:
        """
        Extract JSON from LLM response text.

        Handles common LLM output patterns:
        1. Raw JSON string
        2. JSON wrapped in ```json ... ``` fences
        3. JSON embedded in surrounding text
        """
        # Strip markdown fences
        cleaned = text.strip()
        fence_pattern = re.compile(
            r"```(?:json)?\s*\n?(.*?)\n?\s*```",
            re.DOTALL,
        )
        match = fence_pattern.search(cleaned)
        if match:
            cleaned = match.group(1).strip()

        # Try direct parse
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Try to find first { or [ and last } or ]
        for start_char, end_char in [("{", "}"), ("[", "]")]:
            start_idx = cleaned.find(start_char)
            end_idx = cleaned.rfind(end_char)
            if start_idx != -1 and end_idx > start_idx:
                try:
                    return json.loads(cleaned[start_idx : end_idx + 1])
                except json.JSONDecodeError:
                    continue

        raise ValueError(f"Could not extract JSON from LLM response:\n{text[:500]}")

    def parse_structured_output(
        self,
        text: str,
        schema: type[BaseModel],
    ) -> BaseModel:
        """Parse LLM text into a Pydantic model. Raises ValidationError on failure."""
        raw = self.parse_json(text)
        if isinstance(raw, list):
            raise ValueError(
                f"Expected JSON object for {schema.__name__}, got array"
            )
        return schema.model_validate(raw)

    # ─── File I/O helpers ────────────────────────────────────────────────────

    async def write_file(self, relative_path: str, content: str) -> str:
        """
        Write content to the project workspace.
        Creates parent directories automatically.

        Returns the full absolute path written.
        """
        workspace = Path(self.ctx.workspace_path)
        full_path = workspace / relative_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding="utf-8")

        logger.debug(
            "agent=%s project=%s wrote file: %s (%d bytes)",
            self.name, self.ctx.project_id, relative_path, len(content),
        )
        return str(full_path)

    async def read_file(self, relative_path: str) -> str | None:
        """Read a file from the project workspace. Returns None if not found."""
        workspace = Path(self.ctx.workspace_path)
        full_path = workspace / relative_path
        if full_path.exists():
            return full_path.read_text(encoding="utf-8")
        return None

    async def list_workspace_files(self, pattern: str = "**/*") -> list[str]:
        """List files in workspace matching a glob pattern."""
        workspace = Path(self.ctx.workspace_path)
        if not workspace.exists():
            return []
        return [
            str(p.relative_to(workspace))
            for p in workspace.glob(pattern)
            if p.is_file()
        ]

    # ─── Memory helpers ──────────────────────────────────────────────────────

    async def _retrieve_memory(self, input_data: InputT) -> list[dict]:
        """Retrieve relevant memories from pgvector for context injection."""
        memory = self.ctx.memory_service
        if memory is None:
            return []

        memory_types = self.get_memory_types()
        if not memory_types:
            return []

        query = self.get_memory_query(input_data)
        settings = get_settings()

        try:
            results = await memory.enrich_agent_context(
                agent_name=self.name,
                task_description=query,
                project_context={"project_id": self.ctx.project_id},
                top_k=settings.memory_top_k,
            )
            logger.info(
                "agent=%s project=%s retrieved %d memory entries",
                self.name, self.ctx.project_id, len(results),
            )
            return results
        except Exception as exc:
            logger.warning(
                "agent=%s memory retrieval failed: %s", self.name, exc,
            )
            return []

    async def store_memory(
        self,
        content: str,
        memory_type: MemoryType,
        metadata: dict | None = None,
    ) -> str | None:
        """Store a new memory in pgvector for future agent context enrichment."""
        memory = self.ctx.memory_service
        if memory is None:
            return None

        try:
            memory_id = await memory.store_memory(
                content=content,
                memory_type=memory_type.value,
                project_id=self.ctx.project_id,
                agent_id=self.name,
                metadata=metadata,
            )
            logger.info(
                "agent=%s project=%s stored memory type=%s id=%s",
                self.name, self.ctx.project_id, memory_type.value, memory_id,
            )
            return memory_id
        except Exception as exc:
            logger.warning(
                "agent=%s memory storage failed (non-fatal): %s", self.name, exc,
            )
            return None

    # ─── Context formatting helpers ──────────────────────────────────────────

    def format_memory_context(self) -> str:
        """Format retrieved memories into a prompt-injectable string."""
        memories = self.ctx.memory_context
        if not memories:
            return ""

        sections = []
        for i, mem in enumerate(memories, 1):
            content = mem.get("content", "")
            mem_type = mem.get("memory_type", "unknown")
            similarity = mem.get("similarity", 0.0)
            sections.append(
                f"--- Memory {i} (type={mem_type}, relevance={similarity:.2f}) ---\n"
                f"{content}\n"
            )
        return (
            "\n\n## Relevant Past Context (from memory)\n"
            + "\n".join(sections)
        )

    def format_review_findings(self, findings: list[dict], target: str) -> str:
        """Format review findings into a prompt-injectable string for revision cycles."""
        relevant = [
            f for f in findings
            if f.get("target_agent") in (target, "both")
        ]
        if not relevant:
            return ""

        lines = [f"\n\n## Review Feedback ({len(relevant)} findings to address)\n"]
        for i, f in enumerate(relevant, 1):
            severity = f.get("severity", "unknown")
            desc = f.get("description", "")
            fix = f.get("suggested_fix", "")
            file_path = f.get("file_path", "")
            lines.append(
                f"{i}. [{severity.upper()}] {desc}"
                + (f"\n   File: {file_path}" if file_path else "")
                + (f"\n   Suggested fix: {fix}" if fix else "")
            )
        return "\n".join(lines)

    # ─── Internal helpers ────────────────────────────────────────────────────

    def _error_output(self, error_msg: str) -> dict:
        """Create a standardised error output dict."""
        return self.output_schema(
            success=False,
            error=error_msg,
        ).model_dump()
