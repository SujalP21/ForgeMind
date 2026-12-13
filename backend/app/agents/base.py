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
    prompt_version: int = 1

    # Capability-based routing (new architecture)
    required_capabilities: set[str] = field(default_factory=lambda: {"chat", "structured_output"})
    routing_mode: str = "auto"
    preferred_tier: str = ""

    # Project-level LLM selection (propagated from ProjectState)
    # When routing_mode is "user_selected", ALL agents in the project
    # use this model. Individual agents must NOT silently switch.
    llm_provider: str | None = None
    llm_model: str | None = None

    # Legacy model routing (deprecated — preserved for backward compat)
    model_preference: str = ""
    model_fallback: str = ""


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

    # ── Capability requirements (set by each subclass) ───────────────────────
    # Agents declare WHAT they need, not WHICH model to use.
    REQUIRED_CAPABILITIES: ClassVar[set[str]] = {"chat", "structured_output"}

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
        resolved_temp = temperature if temperature is not None else self.get_temperature()
        resolved_max = max_tokens or self.get_max_tokens()

        if expect_json:
            resolved_system += (
                "\n\nIMPORTANT: You MUST respond with valid JSON only. "
                "Do not include markdown fences, explanations, or text outside the JSON object."
            )

        # Build capability-based routing params
        from app.llm_gateway.capabilities import ModelCapability, RoutingMode, ModelTier

        caps = set()
        for c in ctx.required_capabilities:
            try:
                caps.add(ModelCapability(c))
            except ValueError:
                pass
        if not caps:
            caps = {ModelCapability.CHAT}

        routing_mode = RoutingMode.AUTO
        try:
            routing_mode = RoutingMode(ctx.routing_mode)
        except ValueError:
            pass

        preferred_tier = None
        if ctx.preferred_tier:
            try:
                preferred_tier = ModelTier(ctx.preferred_tier)
            except ValueError:
                pass

        # Only pass preferred_model when the caller explicitly specified one.
        # Legacy model_preference from DB is NOT forwarded here — it would
        # silently override AUTO routing and recreate the old hardcoded behavior.
        explicit_preferred_model = model or None

        # Project-level model selection override:
        # In USER_SELECTED mode, the project-level model is authoritative.
        # All agents inherit it unless the caller explicitly overrides.
        if (
            routing_mode == RoutingMode.USER_SELECTED
            and ctx.llm_model
        ):
            explicit_preferred_model = ctx.llm_model

        raw = await gateway.generate(
            prompt=prompt,
            system_prompt=resolved_system,
            required_capabilities=caps,
            routing_mode=routing_mode,
            preferred_tier=preferred_tier,
            preferred_model=explicit_preferred_model,
            preferred_provider=ctx.llm_provider if routing_mode == RoutingMode.USER_SELECTED else None,
            temperature=resolved_temp,
            max_tokens=resolved_max,
            agent_name=self.name,
            phase=ctx.task_id or "",
        )

        response = LLMResponse(
            content=raw.get("content", ""),
            model=raw.get("model", "unknown"),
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

        Robust against common LLM output patterns:
        1. Raw JSON string
        2. JSON wrapped in ```json ... ``` or ``` ... ``` fences
        3. JSON embedded in surrounding prose ("Here is the result: {...}")
        4. Multiple code fences (picks the largest JSON block)
        5. Truncated/incomplete JSON (attempts bracket repair)
        6. JSON with trailing commas
        7. JSON with // or /* */ comments
        8. Control characters in strings

        Raises:
            ValueError: If no valid JSON can be extracted after all strategies.
        """
        if not text or not text.strip():
            raise ValueError("Cannot extract JSON from empty LLM response")

        strategies_tried: list[str] = []

        # ── Strategy 1: Direct parse (fastest path) ──────────────────────
        cleaned = text.strip()
        result = self._try_parse(cleaned)
        if result is not None:
            return result
        strategies_tried.append("direct_parse")

        # ── Strategy 2: Extract from code fences ─────────────────────────
        # Match ```json ... ```, ``` ... ```, ```JSON ... ```, etc.
        fence_pattern = re.compile(
            r"```(?:json|JSON|Json)?\s*\n(.*?)\n\s*```",
            re.DOTALL,
        )
        fence_matches = fence_pattern.findall(cleaned)
        if fence_matches:
            # Try each fence match, prefer the largest valid JSON
            best_result = None
            best_size = 0
            for fence_content in fence_matches:
                parsed = self._try_parse(fence_content.strip())
                if parsed is not None and len(fence_content) > best_size:
                    best_result = parsed
                    best_size = len(fence_content)
            if best_result is not None:
                return best_result
        strategies_tried.append("fence_extract")

        # ── Strategy 3: Bracket-depth extraction ─────────────────────────
        # Find the outermost balanced { ... } or [ ... ] using depth counting
        # This handles prose before/after JSON and nested brackets correctly
        for open_char, close_char in [("{", "}"), ("[", "]")]:
            result = self._extract_balanced(cleaned, open_char, close_char)
            if result is not None:
                return result
        strategies_tried.append("bracket_depth")

        # ── Strategy 4: Sanitize and retry ───────────────────────────────
        # Remove common LLM artifacts: comments, trailing commas, control chars
        sanitized = self._sanitize_json_text(cleaned)
        if sanitized != cleaned:
            result = self._try_parse(sanitized)
            if result is not None:
                return result
            # Also try bracket extraction on sanitized text
            for open_char, close_char in [("{", "}"), ("[", "]")]:
                result = self._extract_balanced(sanitized, open_char, close_char)
                if result is not None:
                    return result
        strategies_tried.append("sanitize")

        # ── Strategy 5: Truncation repair ────────────────────────────────
        # If the JSON is truncated (missing closing brackets/quotes),
        # attempt to repair it by closing open structures
        for open_char, close_char in [("{", "}"), ("[", "]")]:
            start_idx = cleaned.find(open_char)
            if start_idx != -1:
                repaired = self._repair_truncated_json(cleaned[start_idx:])
                if repaired is not None:
                    result = self._try_parse(repaired)
                    if result is not None:
                        logger.warning(
                            "agent=%s parse_json: recovered via truncation repair",
                            self.name,
                        )
                        return result
        strategies_tried.append("truncation_repair")

        # ── Strategy 6: Line-by-line scan ────────────────────────────────
        # Last resort: scan each line for standalone JSON objects
        for line in cleaned.split("\n"):
            line = line.strip()
            if line.startswith(("{", "[")) and line.endswith(("}", "]")):
                result = self._try_parse(line)
                if result is not None:
                    return result
        strategies_tried.append("line_scan")

        # ── All strategies exhausted ─────────────────────────────────────
        # Provide diagnostic info in the error
        preview = text[:300].replace('\n', '\\n')
        suffix = text[-200:].replace('\n', '\\n') if len(text) > 300 else ""
        raise ValueError(
            f"Could not extract JSON from LLM response "
            f"(tried: {', '.join(strategies_tried)}, "
            f"length={len(text)}):\n"
            f"START: {preview}\n"
            f"END: {suffix}"
        )

    @staticmethod
    def _try_parse(text: str) -> dict | list | None:
        """Try to parse text as JSON, returning None on failure."""
        try:
            result = json.loads(text)
            if isinstance(result, (dict, list)):
                return result
            return None
        except (json.JSONDecodeError, ValueError):
            return None

    @staticmethod
    def _extract_balanced(text: str, open_char: str, close_char: str) -> dict | list | None:
        """
        Extract the outermost balanced JSON structure using depth counting.

        Unlike find/rfind, this correctly handles:
        - Nested brackets within the JSON
        - Brackets inside string literals
        - Prose with brackets after the JSON
        """
        start_idx = text.find(open_char)
        if start_idx == -1:
            return None

        depth = 0
        in_string = False
        escape_next = False

        for i in range(start_idx, len(text)):
            ch = text[i]

            if escape_next:
                escape_next = False
                continue

            if ch == '\\' and in_string:
                escape_next = True
                continue

            if ch == '"' and not escape_next:
                in_string = not in_string
                continue

            if in_string:
                continue

            if ch == open_char:
                depth += 1
            elif ch == close_char:
                depth -= 1
                if depth == 0:
                    candidate = text[start_idx:i + 1]
                    try:
                        result = json.loads(candidate)
                        if isinstance(result, (dict, list)):
                            return result
                    except json.JSONDecodeError:
                        # This balanced block isn't valid JSON.
                        # Continue searching for the next opening bracket
                        next_start = text.find(open_char, i + 1)
                        if next_start == -1:
                            return None
                        # Recurse on the remaining text
                        return BaseAgent._extract_balanced(
                            text[next_start:], open_char, close_char
                        )

        return None

    @staticmethod
    def _sanitize_json_text(text: str) -> str:
        """
        Remove common LLM artifacts that break JSON parsing:
        - Single-line comments (// ...) — only outside string values
        - Block comments (/* ... */) — only outside string values
        - Trailing commas before } or ]
        - Control characters (except standard whitespace)

        SAFETY: This method is string-aware — content inside JSON string
        values (URLs, code, file paths) is never modified.
        """
        # ── Phase 1: String-aware comment removal ────────────────────────
        # Walk the text character-by-character, only removing comments
        # that appear outside of JSON string literals.
        result_chars: list[str] = []
        i = 0
        in_string = False
        escape_next = False

        while i < len(text):
            ch = text[i]

            if escape_next:
                escape_next = False
                result_chars.append(ch)
                i += 1
                continue

            if in_string:
                if ch == '\\':
                    escape_next = True
                    result_chars.append(ch)
                    i += 1
                    continue
                if ch == '"':
                    in_string = False
                result_chars.append(ch)
                i += 1
                continue

            # Outside string
            if ch == '"':
                in_string = True
                result_chars.append(ch)
                i += 1
                continue

            # Check for single-line comment //
            if ch == '/' and i + 1 < len(text) and text[i + 1] == '/':
                # Skip to end of line
                while i < len(text) and text[i] != '\n':
                    i += 1
                continue

            # Check for block comment /* ... */
            if ch == '/' and i + 1 < len(text) and text[i + 1] == '*':
                end = text.find('*/', i + 2)
                if end != -1:
                    i = end + 2
                else:
                    i = len(text)  # Unclosed block comment — skip rest
                continue

            result_chars.append(ch)
            i += 1

        text = ''.join(result_chars)

        # ── Phase 2: Trailing commas (safe — only structural) ────────────
        text = re.sub(r',\s*([}\]])', r'\1', text)

        # ── Phase 3: Control characters (safe — never in valid JSON) ─────
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

        return text

    @staticmethod
    def _repair_truncated_json(text: str) -> str | None:
        """
        Attempt to repair truncated JSON by closing unclosed brackets and strings.

        This handles the common case where the LLM's response was cut off
        due to max_tokens, producing something like:
            {"files": [{"path": "app.js", "content": "..."},{"path": "index.h
        """
        if not text:
            return None

        # Track open structures
        open_stack: list[str] = []
        in_string = False
        escape_next = False
        last_complete_pos = 0

        for i, ch in enumerate(text):
            if escape_next:
                escape_next = False
                continue

            if ch == '\\' and in_string:
                escape_next = True
                continue

            if ch == '"':
                in_string = not in_string
                continue

            if in_string:
                continue

            if ch in ('{', '['):
                open_stack.append('}' if ch == '{' else ']')
            elif ch in ('}', ']'):
                if open_stack and open_stack[-1] == ch:
                    open_stack.pop()
                    if not open_stack:
                        last_complete_pos = i + 1

        if not open_stack:
            # Already balanced — no repair needed
            return None

        # Truncate to a reasonable boundary:
        # Find the last comma or complete value before the truncation point
        repair = text.rstrip()

        # If we're inside a string, close it
        if in_string:
            repair += '"'

        # Close remaining open structures
        # First, try to end cleanly at the last comma
        # Remove any trailing partial key-value pair
        # e.g. '{"key": "val", "partial_k' → '{"key": "val"'
        partial_patterns = [
            (r',\s*"[^"]*$', ''),              # trailing partial key (unclosed quote)
            (r',\s*"[^"]*"\s*$', ''),           # trailing complete key without colon/value
            (r',\s*"[^"]*":\s*$', ''),          # trailing key with colon, no value
            (r',\s*"[^"]*":\s*"[^"]*$', '"'),   # trailing partial string value
            (r',\s*$', ''),                     # trailing comma
        ]
        for pattern, replacement in partial_patterns:
            repaired = re.sub(pattern, replacement, repair)
            if repaired != repair:
                repair = repaired
                break

        # Close all open brackets
        for closer in reversed(open_stack):
            repair += closer

        return repair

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
        from app.services.workspace import artifact_path
        full_path = artifact_path(self.ctx.workspace_path, relative_path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding="utf-8")

        logger.debug(
            "agent=%s project=%s wrote file: %s (%d bytes)",
            self.name, self.ctx.project_id, relative_path, len(content),
        )
        return str(full_path)

    async def read_file(self, relative_path: str) -> str | None:
        """Read a file from the project workspace. Returns None if not found."""
        from app.services.workspace import artifact_path
        full_path = artifact_path(self.ctx.workspace_path, relative_path)
        if full_path.exists():
            return full_path.read_text(encoding="utf-8")
        return None

    async def list_workspace_files(self, pattern: str = "**/*") -> list[str]:
        """List files in workspace matching a glob pattern."""
        workspace = Path(self.ctx.workspace_path)
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            raise ValueError("File listing must stay inside the workspace")
        if not workspace.exists():
            return []
        return [
            str(p.relative_to(workspace))
            for p in workspace.glob(pattern)
            if p.resolve().is_relative_to(workspace.resolve()) and p.is_file()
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
