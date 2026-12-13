"""
OpenAI-compatible provider — works with OpenAI, Groq, Together, Ollama, etc.

Architecture reference: Section 2.8 — LLM Gateway

Supports all OpenAI chat models via the chat completions API.
SDK: openai (AsyncOpenAI)

Features:
- Async generation via client.chat.completions.create()
- Native JSON mode (response_format={"type": "json_object"})
- Embeddings via client.embeddings.create()
- Streaming via stream=True
- Custom base_url for local models (Ollama, vLLM, etc.)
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
    "gpt-4o": "gpt-4o",
    "gpt-4o-mini": "gpt-4o-mini",
    "gpt-4-turbo": "gpt-4-turbo",
}


def _resolve_model(model: str) -> str:
    return _MODEL_ALIASES.get(model, model)


class OpenAICompatProvider(BaseProvider):
    """
    OpenAI-compatible provider.

    Works with any API that implements the OpenAI chat completions interface:
    - OpenAI (GPT-4o, GPT-4o-mini)
    - Groq (Llama, Mixtral)
    - Together AI
    - Ollama (local)
    - vLLM (local)
    - LM Studio (local)

    Requires: pip install openai
    Env var:  OPENAI_API_KEY

    For local models, set base_url (e.g., "http://localhost:11434/v1" for Ollama).
    """

    PROVIDER_NAME = "openai"
    PROVIDER_DISPLAY_NAME = "OpenAI"

    def __init__(self, base_url: str | None = None, api_key: str | None = None) -> None:
        settings = get_settings()
        self._api_key = api_key or settings.openai_api_key
        self._base_url = base_url

        # For local models, an API key may not be required
        self._is_local = bool(base_url)
        if not self._api_key and not base_url:
            logger.warning("OpenAICompatProvider: OPENAI_API_KEY not set and no base_url — provider may fail")

        try:
            import openai
            kwargs: dict = {}
            if self._api_key:
                kwargs["api_key"] = self._api_key
            if self._base_url:
                kwargs["base_url"] = self._base_url
            # Local models don't need a real API key
            if self._base_url and not self._api_key:
                kwargs["api_key"] = "not-needed"

            self._client = openai.AsyncOpenAI(**kwargs)
            target = base_url or "api.openai.com"
            logger.info("OpenAICompatProvider: initialised for %s", target)
        except ImportError:
            logger.error(
                "OpenAICompatProvider: openai package not installed. "
                "Install with: pip install openai"
            )
            self._client = None

    def is_configured(self) -> bool:
        """OpenAI is configured if API key is set or using local base_url."""
        return bool(self._api_key) or self._is_local

    def _default_model(self) -> str:
        return "gpt-4o-mini"

    def get_default_model(self, capability: str) -> str:
        if capability == "embeddings":
            return "text-embedding-3-small"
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
        """Call OpenAI-compatible API and return standardised response."""
        if self._client is None:
            raise ProviderError(
                "OpenAI client not initialised (missing SDK)",
                provider="openai", model=model,
            )

        resolved = _resolve_model(model)

        # Build messages
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = await self._client.chat.completions.create(
                model=resolved,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            raise self._classify_error(exc, model) from exc

        # Extract content
        content = ""
        finish_reason = "stop"
        if response.choices:
            choice = response.choices[0]
            content = choice.message.content or ""
            finish_reason = choice.finish_reason or "stop"

        # Extract token counts
        prompt_tokens = 0
        completion_tokens = 0
        if response.usage:
            prompt_tokens = response.usage.prompt_tokens or 0
            completion_tokens = response.usage.completion_tokens or 0

        return ProviderResponse(
            content=content,
            model=model,
            provider="openai",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
            raw={"id": response.id, "resolved_model": resolved},
        )

    # ─── Structured (JSON mode) generation ───────────────────────────────────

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
        OpenAI native JSON mode using response_format={"type": "json_object"}.
        """
        if self._client is None:
            raise ProviderError(
                "OpenAI client not initialised",
                provider="openai", model=model,
            )

        resolved = _resolve_model(model)

        # Must include "JSON" in the prompt/system for json_object mode
        json_instructions = (
            "\n\nYou MUST respond with valid JSON only. "
            "Do not include markdown fences, explanations, or text outside the JSON object."
        )
        if response_schema and hasattr(response_schema, "model_json_schema"):
            schema = response_schema.model_json_schema()
            json_instructions += f"\n\nResponse must conform to this JSON schema:\n{schema}"

        enhanced_system = (system_prompt or "") + json_instructions

        messages: list[dict] = []
        if enhanced_system:
            messages.append({"role": "system", "content": enhanced_system})
        messages.append({"role": "user", "content": prompt})

        try:
            response = await self._client.chat.completions.create(
                model=resolved,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            raise self._classify_error(exc, model) from exc

        content = ""
        finish_reason = "stop"
        if response.choices:
            choice = response.choices[0]
            content = choice.message.content or ""
            finish_reason = choice.finish_reason or "stop"

        prompt_tokens = 0
        completion_tokens = 0
        if response.usage:
            prompt_tokens = response.usage.prompt_tokens or 0
            completion_tokens = response.usage.completion_tokens or 0

        return ProviderResponse(
            content=content,
            model=model,
            provider="openai",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
        )

    # ─── Embedding ───────────────────────────────────────────────────────────

    async def embed(
        self,
        text: str,
        model: str = "text-embedding-3-small",
    ) -> list[float]:
        """Generate embedding vector using OpenAI embeddings API (1536-dim)."""
        if self._client is None:
            raise ProviderError(
                "OpenAI client not initialised",
                provider="openai", model=model,
            )

        try:
            response = await self._client.embeddings.create(
                model=model,
                input=text,
            )
            if response.data:
                return response.data[0].embedding
            return []
        except Exception as exc:
            raise self._classify_error(exc, model) from exc

    # ─── Streaming ───────────────────────────────────────────────────────────

    async def stream(
        self,
        prompt: str,
        system_prompt: str = "",
        model: str = "",
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> AsyncIterator[StreamChunk]:
        """Stream response using OpenAI streaming API."""
        if self._client is None:
            raise ProviderError(
                "OpenAI client not initialised",
                provider="openai", model=model,
            )

        resolved = _resolve_model(model)

        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            stream_response = await self._client.chat.completions.create(
                model=resolved,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )

            async for chunk in stream_response:
                text = ""
                if chunk.choices and chunk.choices[0].delta:
                    text = chunk.choices[0].delta.content or ""

                p_tokens = 0
                c_tokens = 0
                is_final = False

                # Usage appears in the final chunk when stream_options includes usage
                if chunk.usage:
                    p_tokens = chunk.usage.prompt_tokens or 0
                    c_tokens = chunk.usage.completion_tokens or 0
                    is_final = True

                if text or is_final:
                    yield StreamChunk(
                        content=text,
                        model=model,
                        provider="openai",
                        is_final=is_final,
                        prompt_tokens=p_tokens,
                        completion_tokens=c_tokens,
                    )
        except Exception as exc:
            raise self._classify_error(exc, model) from exc

    # ─── Error classification ────────────────────────────────────────────────

    def _classify_error(self, exc: Exception, model: str) -> ProviderError:
        """Convert OpenAI SDK exceptions into typed ProviderError subclasses.

        Uses the openai SDK's typed exception hierarchy for reliable
        classification instead of string-matching on class names.
        """
        msg = str(exc)

        try:
            import openai as _openai

            # ── Typed exception matching (preferred) ─────────────────────
            if isinstance(exc, _openai.RateLimitError):
                retry_after = None
                if hasattr(exc, "response") and hasattr(exc.response, "headers"):
                    retry_after_str = exc.response.headers.get("retry-after")
                    if retry_after_str:
                        try:
                            retry_after = float(retry_after_str)
                        except ValueError:
                            pass
                return RateLimitError(msg, provider="openai", model=model, retry_after=retry_after)

            if isinstance(exc, _openai.AuthenticationError):
                return AuthenticationError(msg, provider="openai", model=model)

            if isinstance(exc, _openai.PermissionDeniedError):
                return AuthenticationError(msg, provider="openai", model=model)

            if isinstance(exc, _openai.NotFoundError):
                return ModelNotFoundError(msg, provider="openai", model=model)

            if isinstance(exc, _openai.BadRequestError):
                msg_lower = msg.lower()
                if "context_length" in msg_lower or "maximum context" in msg_lower:
                    return ContextLengthError(msg, provider="openai", model=model)
                if "content_filter" in msg_lower or "content_policy" in msg_lower:
                    return ContentFilterError(msg, provider="openai", model=model)
                # All other 400s (invalid max_tokens, malformed request, etc.)
                return ProviderError(msg, provider="openai", model=model, retryable=False)

            # 5xx server errors — retryable
            if isinstance(exc, _openai.InternalServerError):
                return ProviderError(msg, provider="openai", model=model, retryable=True)

            # Any other API error — check status code
            if isinstance(exc, _openai.APIStatusError):
                status = exc.status_code
                # Only 429 and 5xx are retryable
                retryable = status == 429 or status >= 500
                return ProviderError(msg, provider="openai", model=model, retryable=retryable)

        except ImportError:
            pass  # Fall through to string-based matching

        # ── Fallback: string-based matching (SDK not importable) ─────────
        exc_type = type(exc).__name__

        if "RateLimitError" in exc_type or "429" in msg:
            return RateLimitError(msg, provider="openai", model=model)
        if "AuthenticationError" in exc_type or "401" in msg:
            return AuthenticationError(msg, provider="openai", model=model)
        if "NotFoundError" in exc_type or "404" in msg:
            return ModelNotFoundError(msg, provider="openai", model=model)
        if "PermissionDeniedError" in exc_type or "403" in msg:
            return AuthenticationError(msg, provider="openai", model=model)
        if "BadRequestError" in exc_type or "400" in msg:
            return ProviderError(msg, provider="openai", model=model, retryable=False)

        return ProviderError(msg, provider="openai", model=model, retryable=True)
