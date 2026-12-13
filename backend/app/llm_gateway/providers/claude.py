"""
Claude provider — Anthropic SDK integration.

Architecture reference: Section 2.8 — LLM Gateway

Supports all Claude chat models via the anthropic SDK.
SDK: anthropic (AsyncAnthropic)

Features:
- Async generation via client.messages.create()
- System prompt as top-level parameter (not in messages list)
- Token usage from response.usage
- Extended thinking support (future)
- Streaming via client.messages.stream()
"""

from __future__ import annotations

import logging
from typing import AsyncIterator

from app.config import get_settings
from app.llm_gateway.providers import (
    BaseProvider,
    ProviderResponse,
    StreamChunk,
    ProviderError,
    RateLimitError,
    AuthenticationError,
    ModelNotFoundError,
    ContentFilterError,
    ContextLengthError,
)

logger = logging.getLogger(__name__)


# ─── Model name normalisation ────────────────────────────────────────────────

_MODEL_ALIASES: dict[str, str] = {
    "claude-sonnet-4": "claude-sonnet-4-20250514",
    "claude-sonnet": "claude-sonnet-4-20250514",
    "claude-haiku": "claude-haiku-4-20250514",
    "claude-opus-4": "claude-opus-4-20250514",
    "claude-3.5-sonnet": "claude-3-5-sonnet-20241022",
}


def _resolve_model(model: str) -> str:
    """Resolve a short model name to a full Anthropic model ID."""
    return _MODEL_ALIASES.get(model, model)


class ClaudeProvider(BaseProvider):
    """
    Anthropic Claude provider via the anthropic SDK.

    Requires: pip install anthropic
    Env var:  ANTHROPIC_API_KEY
    """

    PROVIDER_NAME = "anthropic"
    PROVIDER_DISPLAY_NAME = "Anthropic"

    def __init__(self) -> None:
        settings = get_settings()
        self._api_key = settings.anthropic_api_key

        if not self._api_key:
            logger.warning("ClaudeProvider: ANTHROPIC_API_KEY not set — provider will fail on use")
            self._client = None
            return

        try:
            import anthropic
            self._client = anthropic.AsyncAnthropic(api_key=self._api_key)
            logger.info("ClaudeProvider: initialised with anthropic SDK")
        except ImportError:
            logger.error(
                "ClaudeProvider: anthropic package not installed. "
                "Install with: pip install anthropic"
            )
            self._client = None

    def is_configured(self) -> bool:
        return bool(self._api_key) and self._client is not None

    def _default_model(self) -> str:
        return "claude-haiku"

    def get_default_model(self, capability: str) -> str:
        return self._default_model()

    # ─── Core generation ─────────────────────────────────────────────────────

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        model: str = "",
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> ProviderResponse:
        """Call Claude API and return standardised response."""
        if self._client is None:
            raise ProviderError(
                "Claude client not initialised (missing API key or SDK)",
                provider="anthropic", model=model,
            )

        resolved = _resolve_model(model)

        # Build messages — Claude requires messages list format
        messages = [{"role": "user", "content": prompt}]

        try:
            kwargs: dict = {
                "model": resolved,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            # Claude takes system as a top-level param, not in messages
            if system_prompt:
                kwargs["system"] = system_prompt

            response = await self._client.messages.create(**kwargs)
        except Exception as exc:
            raise self._classify_error(exc, model) from exc

        # Extract content — Claude returns content blocks
        content = ""
        if response.content:
            text_blocks = [
                block.text for block in response.content
                if hasattr(block, "text")
            ]
            content = "\n".join(text_blocks)

        # Extract token counts
        prompt_tokens = 0
        completion_tokens = 0
        if response.usage:
            prompt_tokens = response.usage.input_tokens or 0
            completion_tokens = response.usage.output_tokens or 0

        # Map stop_reason
        finish_reason = "stop"
        if response.stop_reason == "max_tokens":
            finish_reason = "length"
        elif response.stop_reason == "end_turn":
            finish_reason = "stop"

        return ProviderResponse(
            content=content,
            model=model,
            provider="anthropic",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
            raw={"stop_reason": response.stop_reason, "resolved_model": resolved},
        )

    # ─── Structured (JSON) generation ────────────────────────────────────────

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str = "",
        model: str = "",
        temperature: float = 0.1,
        max_tokens: int = 8192,
        response_schema: type | None = None,
    ) -> ProviderResponse:
        """
        Claude doesn't have native JSON mode, but we can instruct it via
        system prompt and use prefilled assistant response to force JSON.
        """
        json_instructions = (
            "\n\nYou MUST respond with valid JSON only. "
            "Do not include markdown fences, explanations, or text outside the JSON object."
        )
        if response_schema and hasattr(response_schema, "model_json_schema"):
            schema = response_schema.model_json_schema()
            json_instructions += f"\n\nResponse must conform to this JSON schema:\n{schema}"

        enhanced_system = (system_prompt or "") + json_instructions

        return await self.generate(
            prompt=prompt,
            system_prompt=enhanced_system,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    # ─── Streaming ───────────────────────────────────────────────────────────

    async def stream(
        self,
        prompt: str,
        system_prompt: str = "",
        model: str = "",
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> AsyncIterator[StreamChunk]:
        """Stream response from Claude using the messages.stream() API."""
        if self._client is None:
            raise ProviderError(
                "Claude client not initialised",
                provider="anthropic", model=model,
            )

        resolved = _resolve_model(model)
        messages = [{"role": "user", "content": prompt}]

        kwargs: dict = {
            "model": resolved,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        try:
            async with self._client.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    yield StreamChunk(
                        content=text,
                        model=model,
                        provider="anthropic",
                        is_final=False,
                    )

                # Get final message for token counts
                final_message = await stream.get_final_message()
                p_tokens = 0
                c_tokens = 0
                if final_message.usage:
                    p_tokens = final_message.usage.input_tokens or 0
                    c_tokens = final_message.usage.output_tokens or 0

                yield StreamChunk(
                    content="",
                    model=model,
                    provider="anthropic",
                    is_final=True,
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                )
        except Exception as exc:
            raise self._classify_error(exc, model) from exc

    # ─── Error classification ────────────────────────────────────────────────

    def _classify_error(self, exc: Exception, model: str) -> ProviderError:
        """Convert Anthropic SDK exceptions into typed ProviderError subclasses.

        Uses the anthropic SDK's typed exception hierarchy for reliable
        classification instead of string-matching on class names.
        """
        msg = str(exc)

        try:
            import anthropic as _anthropic

            # ── Typed exception matching (preferred) ─────────────────────
            if isinstance(exc, _anthropic.RateLimitError):
                retry_after = None
                if hasattr(exc, "response") and hasattr(exc.response, "headers"):
                    retry_after_str = exc.response.headers.get("retry-after")
                    if retry_after_str:
                        try:
                            retry_after = float(retry_after_str)
                        except ValueError:
                            pass
                return RateLimitError(msg, provider="anthropic", model=model, retry_after=retry_after)

            if isinstance(exc, _anthropic.AuthenticationError):
                return AuthenticationError(msg, provider="anthropic", model=model)

            if isinstance(exc, _anthropic.PermissionDeniedError):
                return AuthenticationError(msg, provider="anthropic", model=model)

            if isinstance(exc, _anthropic.NotFoundError):
                return ModelNotFoundError(msg, provider="anthropic", model=model)

            if isinstance(exc, _anthropic.BadRequestError):
                msg_lower = msg.lower()
                if "context" in msg_lower or "token" in msg_lower:
                    return ContextLengthError(msg, provider="anthropic", model=model)
                if "safety" in msg_lower or "content" in msg_lower:
                    return ContentFilterError(msg, provider="anthropic", model=model)
                # All other 400s — non-retryable
                return ProviderError(msg, provider="anthropic", model=model, retryable=False)

            # 5xx server errors — retryable
            if isinstance(exc, _anthropic.InternalServerError):
                return ProviderError(msg, provider="anthropic", model=model, retryable=True)

            # Overloaded (529) — retryable
            if isinstance(exc, _anthropic.APIStatusError):
                status = exc.status_code
                retryable = status == 429 or status >= 500
                return ProviderError(msg, provider="anthropic", model=model, retryable=retryable)

        except ImportError:
            pass  # Fall through to string-based matching

        # ── Fallback: string-based matching (SDK not importable) ─────────
        exc_type = type(exc).__name__

        if "RateLimitError" in exc_type or "429" in msg:
            return RateLimitError(msg, provider="anthropic", model=model)
        if "AuthenticationError" in exc_type or "401" in msg or "api_key" in msg.lower():
            return AuthenticationError(msg, provider="anthropic", model=model)
        if "NotFoundError" in exc_type or "404" in msg:
            return ModelNotFoundError(msg, provider="anthropic", model=model)
        if "PermissionDeniedError" in exc_type or "403" in msg:
            return AuthenticationError(msg, provider="anthropic", model=model)
        if "BadRequestError" in exc_type or "400" in msg:
            return ProviderError(msg, provider="anthropic", model=model, retryable=False)

        return ProviderError(msg, provider="anthropic", model=model, retryable=True)

