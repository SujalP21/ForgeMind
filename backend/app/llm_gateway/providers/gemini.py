"""
Gemini provider — Google Generative AI SDK integration.

Architecture reference: Section 2.8 — LLM Gateway

Supports all Gemini chat models via the google-genai SDK.
SDK: google-genai (google.genai)

Features:
- Async generation via client.aio.models.generate_content()
- Native JSON mode via response_mime_type="application/json"
- Token usage extraction from usage_metadata
- Streaming via generate_content_stream()
- Safety settings configuration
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

# Maps short names used in agent_definitions to full Gemini model IDs
_MODEL_ALIASES: dict[str, str] = {
    "gemini-2.5-pro": "gemini-2.5-pro",
    "gemini-2.5-flash": "gemini-2.5-flash",
    "gemini-2.0-flash": "gemini-2.0-flash",
    "gemini-1.5-pro": "gemini-1.5-pro",
    "gemini-1.5-flash": "gemini-1.5-flash",
}


def _resolve_model(model: str) -> str:
    """Resolve a short model name to a full Gemini model ID."""
    return _MODEL_ALIASES.get(model, model)


class GeminiProvider(BaseProvider):
    """
    Google Gemini provider via the google-genai SDK.

    Requires: pip install google-genai
    Env var:  GOOGLE_API_KEY
    """

    PROVIDER_NAME = "google"
    PROVIDER_DISPLAY_NAME = "Google Gemini"

    def __init__(self) -> None:
        settings = get_settings()
        self._api_key = settings.google_api_key

        if not self._api_key:
            logger.warning("GeminiProvider: GOOGLE_API_KEY not set — provider will fail on use")
            self._client = None
            return

        try:
            from google import genai
            self._client = genai.Client(api_key=self._api_key)
            logger.info("GeminiProvider: initialised with google-genai SDK")
        except ImportError:
            logger.error(
                "GeminiProvider: google-genai package not installed. "
                "Install with: pip install google-genai"
            )
            self._client = None

    def is_configured(self) -> bool:
        return bool(self._api_key) and self._client is not None

    def _default_model(self) -> str:
        return "gemini-2.5-flash"

    def get_default_model(self, capability: str) -> str:
        if capability == "embeddings":
            return "gemini-embedding-2"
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
        """Call Gemini API and return standardised response."""
        if self._client is None:
            raise ProviderError(
                "Gemini client not initialised (missing API key or SDK)",
                provider="google", model=model,
            )

        from google.genai import types as genai_types

        resolved = _resolve_model(model)

        # Build config
        config = genai_types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=system_prompt or None,
        )

        try:
            response = await self._client.aio.models.generate_content(
                model=resolved,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            raise self._classify_error(exc, model) from exc

        # Extract content
        content = ""
        if response.candidates:
            candidate = response.candidates[0]
            if candidate.content and candidate.content.parts:
                content = candidate.content.parts[0].text or ""

            # Check for safety blocks
            finish_reason = getattr(candidate, "finish_reason", None)
            if finish_reason and str(finish_reason) == "SAFETY":
                raise ContentFilterError(
                    "Response blocked by Gemini safety filters",
                    provider="google", model=model,
                )

        # Extract token counts
        prompt_tokens = 0
        completion_tokens = 0
        usage = getattr(response, "usage_metadata", None)
        if usage:
            prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
            completion_tokens = getattr(usage, "candidates_token_count", 0) or 0

        return ProviderResponse(
            content=content,
            model=model,
            provider="google",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason="stop",
            raw={"resolved_model": resolved},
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
        Gemini native JSON mode: response_mime_type="application/json".
        Optionally pass a Pydantic model as response_schema for schema-guided output.
        """
        if self._client is None:
            raise ProviderError(
                "Gemini client not initialised",
                provider="google", model=model,
            )

        from google.genai import types as genai_types

        resolved = _resolve_model(model)

        config = genai_types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=system_prompt or None,
            response_mime_type="application/json",
        )

        try:
            response = await self._client.aio.models.generate_content(
                model=resolved,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            raise self._classify_error(exc, model) from exc

        content = ""
        if response.candidates and response.candidates[0].content:
            parts = response.candidates[0].content.parts
            if parts:
                content = parts[0].text or ""

        prompt_tokens = 0
        completion_tokens = 0
        usage = getattr(response, "usage_metadata", None)
        if usage:
            prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
            completion_tokens = getattr(usage, "candidates_token_count", 0) or 0

        return ProviderResponse(
            content=content,
            model=model,
            provider="google",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    # ─── Embedding ───────────────────────────────────────────────────────────

    async def embed(
        self,
        text: str,
        model: str = "text-embedding-004",
    ) -> list[float]:
        """Generate embedding vector using Gemini embedding model."""
        if self._client is None:
            raise ProviderError(
                "Gemini client not initialised",
                provider="google", model=model,
            )

        try:
            response = await self._client.aio.models.embed_content(
                model=model,
                contents=text,
            )
            if response.embeddings and len(response.embeddings) > 0:
                return list(response.embeddings[0].values)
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
        """Stream response from Gemini."""
        if self._client is None:
            raise ProviderError(
                "Gemini client not initialised",
                provider="google", model=model,
            )

        from google.genai import types as genai_types

        resolved = _resolve_model(model)
        config = genai_types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=system_prompt or None,
        )

        try:
            stream_response = await self._client.aio.models.generate_content_stream(
                model=resolved,
                contents=prompt,
                config=config,
            )
            async for chunk in stream_response:
                text = ""
                if chunk.candidates and chunk.candidates[0].content:
                    parts = chunk.candidates[0].content.parts
                    if parts:
                        text = parts[0].text or ""

                p_tokens = 0
                c_tokens = 0
                usage = getattr(chunk, "usage_metadata", None)
                if usage:
                    p_tokens = getattr(usage, "prompt_token_count", 0) or 0
                    c_tokens = getattr(usage, "candidates_token_count", 0) or 0

                yield StreamChunk(
                    content=text,
                    model=model,
                    provider="google",
                    is_final=False,
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                )

            # Final chunk with is_final=True
            yield StreamChunk(
                content="",
                model=model,
                provider="google",
                is_final=True,
            )
        except Exception as exc:
            raise self._classify_error(exc, model) from exc

    # ─── Error classification ────────────────────────────────────────────────

    def _classify_error(self, exc: Exception, model: str) -> ProviderError:
        """Convert SDK/HTTP exceptions into typed ProviderError subclasses.

        The google-genai SDK raises google.genai.errors.ClientError (4xx) and
        google.genai.errors.ServerError (5xx). We use isinstance checks where
        the SDK is available, with string-based fallback.
        """
        msg = str(exc)
        msg_lower = msg.lower()

        # ── Try typed exception matching from google-genai SDK ───────────
        try:
            from google.genai import errors as genai_errors

            if isinstance(exc, genai_errors.ClientError):
                # 4xx — determine specific subtype
                if "429" in msg or "resource_exhausted" in msg_lower:
                    return RateLimitError(msg, provider="google", model=model)
                if "401" in msg or "403" in msg or "api_key" in msg_lower or "permission" in msg_lower:
                    return AuthenticationError(msg, provider="google", model=model)
                if "404" in msg or "not_found" in msg_lower:
                    return ModelNotFoundError(msg, provider="google", model=model)
                if "safety" in msg_lower or "blocked" in msg_lower:
                    return ContentFilterError(msg, provider="google", model=model)
                if "context" in msg_lower and "length" in msg_lower or "token" in msg_lower and "limit" in msg_lower:
                    return ContextLengthError(msg, provider="google", model=model)
                # All other 4xx (400 INVALID_ARGUMENT, etc.) — non-retryable
                return ProviderError(msg, provider="google", model=model, retryable=False)

            if isinstance(exc, genai_errors.ServerError):
                # 5xx — always retryable
                return ProviderError(msg, provider="google", model=model, retryable=True)

        except ImportError:
            pass  # Fall through to string-based matching

        # ── Fallback: string-based matching ──────────────────────────────
        if "429" in msg or "resource_exhausted" in msg_lower or "rate" in msg_lower:
            return RateLimitError(msg, provider="google", model=model)
        if "401" in msg or "403" in msg or "api_key" in msg_lower or "permission" in msg_lower:
            return AuthenticationError(msg, provider="google", model=model)
        if "404" in msg or "not_found" in msg_lower or "model" in msg_lower and "not" in msg_lower:
            return ModelNotFoundError(msg, provider="google", model=model)
        if "safety" in msg_lower or "blocked" in msg_lower:
            return ContentFilterError(msg, provider="google", model=model)
        if "context" in msg_lower and "length" in msg_lower or "token" in msg_lower and "limit" in msg_lower:
            return ContextLengthError(msg, provider="google", model=model)
        if "400" in msg or "invalid_argument" in msg_lower or "invalid" in msg_lower and "request" in msg_lower:
            return ProviderError(msg, provider="google", model=model, retryable=False)

        return ProviderError(msg, provider="google", model=model, retryable=True)

