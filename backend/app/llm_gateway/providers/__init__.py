"""
Base provider interface — abstract async contract for all LLM providers.

All providers (Gemini, Claude, OpenAI-compatible, future local models)
implement this interface so the gateway can treat them uniformly.

Adding a new provider requires:
1. Subclass BaseProvider
2. Implement generate() (required)
3. Optionally override: generate_structured(), embed(), stream()
4. Set PROVIDER_NAME and PROVIDER_DISPLAY_NAME
5. Register in ProviderRegistry._register_configured_providers()

No changes to agents, orchestration, or the LangGraph graph are needed.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from pydantic import BaseModel

logger = logging.getLogger(__name__)


# ─── Standard response dataclass ─────────────────────────────────────────────

@dataclass
class ProviderResponse:
    """
    Standardised response from any LLM provider.

    This is the common structure returned by all provider implementations.
    The LLMGateway converts this to the dict format that BaseAgent.call_llm() expects.
    """
    content: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    raw: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        return {
            "content": self.content,
            "model": self.model,
            "provider": self.provider,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "finish_reason": self.finish_reason,
        }


# ─── Streaming chunk dataclass ───────────────────────────────────────────────

@dataclass
class StreamChunk:
    """A single chunk from a streaming LLM response."""
    content: str
    model: str
    provider: str
    is_final: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0


# ─── Provider error hierarchy ────────────────────────────────────────────────

class ProviderError(Exception):
    """Base exception for all provider errors."""
    def __init__(self, message: str, provider: str, model: str, retryable: bool = True):
        self.provider = provider
        self.model = model
        self.retryable = retryable
        super().__init__(message)


class RateLimitError(ProviderError):
    """Provider returned 429 — rate limited."""
    def __init__(self, message: str, provider: str, model: str, retry_after: float | None = None):
        self.retry_after = retry_after
        super().__init__(message, provider, model, retryable=True)


class AuthenticationError(ProviderError):
    """Invalid API key or authentication failure — not retryable."""
    def __init__(self, message: str, provider: str, model: str):
        super().__init__(message, provider, model, retryable=False)


class ModelNotFoundError(ProviderError):
    """Requested model does not exist — not retryable."""
    def __init__(self, message: str, provider: str, model: str):
        super().__init__(message, provider, model, retryable=False)


class ContentFilterError(ProviderError):
    """Content was blocked by safety filters — not retryable with same input."""
    def __init__(self, message: str, provider: str, model: str):
        super().__init__(message, provider, model, retryable=False)


class ContextLengthError(ProviderError):
    """Input exceeds model context window — not retryable with same input."""
    def __init__(self, message: str, provider: str, model: str):
        super().__init__(message, provider, model, retryable=False)


# ─── Abstract base provider ──────────────────────────────────────────────────

class BaseProvider(ABC):
    """
    Abstract interface for all LLM providers.

    Subclasses implement:
    - generate()            — standard text completion
    - generate_structured() — JSON-mode / schema-constrained completion
    - embed()               — text embedding (optional, not all providers support)
    - stream()              — streaming completion (optional, for WebSocket)

    All methods are async. Providers are responsible for:
    - Building the correct API request format
    - Extracting token counts from the response
    - Normalising errors to ProviderError subclasses
    - NOT doing retries — that's the gateway's job
    """

    # ── Identity (set by each subclass) ──────────────────────────────────
    PROVIDER_NAME: str = ""             # Machine ID: "openai", "anthropic", "google"
    PROVIDER_DISPLAY_NAME: str = ""     # Human readable: "OpenAI", "Anthropic", "Google"

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        model: str = "",
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> ProviderResponse:
        """
        Generate a text completion.

        Args:
            prompt: User/agent prompt text.
            system_prompt: System-level instructions.
            model: Model identifier (e.g. "gemini-2.5-pro").
            temperature: Sampling temperature (0.0–2.0).
            max_tokens: Maximum output tokens.

        Returns:
            ProviderResponse with content, model, provider, token counts.

        Raises:
            ProviderError (or subclass) on API errors.
        """
        ...

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str = "",
        model: str = "",
        temperature: float = 0.1,
        max_tokens: int = 8192,
        response_schema: type[BaseModel] | None = None,
    ) -> ProviderResponse:
        """
        Generate a structured (JSON) completion.

        Default implementation appends JSON instructions to system prompt
        and calls generate(). Providers that support native JSON mode
        (Gemini, OpenAI) can override for better results.
        """
        json_instructions = (
            "\n\nYou MUST respond with valid JSON only. "
            "Do not include markdown fences, explanations, or text outside the JSON."
        )
        if response_schema:
            schema_str = response_schema.model_json_schema()
            json_instructions += f"\n\nResponse must conform to this JSON schema:\n{schema_str}"

        return await self.generate(
            prompt=prompt,
            system_prompt=system_prompt + json_instructions,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def embed(
        self,
        text: str,
        model: str = "",
    ) -> list[float]:
        """
        Generate an embedding vector for text.

        Not all providers support this. The default raises NotImplementedError.
        """
        raise NotImplementedError(
            f"{self.PROVIDER_NAME} does not support text embedding."
        )

    async def stream(
        self,
        prompt: str,
        system_prompt: str = "",
        model: str = "",
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream a completion token-by-token.

        Default implementation falls back to non-streaming generate().
        """
        response = await self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        yield StreamChunk(
            content=response.content,
            model=response.model,
            provider=response.provider,
            is_final=True,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
        )

    async def check_model(self, model: str) -> bool:
        """Probe the selected model and retain typed provider failures."""
        result = await self.generate(prompt="Say ok", model=model, max_tokens=5)
        return bool(result.content)

    async def health_check(self) -> bool:
        try:
            return await self.check_model(self._default_model())
        except Exception:
            return False

    def is_configured(self) -> bool:
        """
        Check if this provider has the necessary configuration (API key, etc.)
        to function.  Providers override this to check their specific requirements.

        Default returns True (assume configured unless overridden).
        """
        return True

    def list_models(self) -> list[str]:
        """
        Return model IDs this provider supports.

        Default implementation reads from the model catalog.
        Providers can override to use live API discovery where supported.
        """
        from app.llm_gateway.model_registry import get_model_definitions_for_provider
        return [m.model_id for m in get_model_definitions_for_provider(self.PROVIDER_NAME)]

    def _default_model(self) -> str:
        """Return the provider's default/cheapest model for health checks."""
        return ""

    def get_default_model(self, capability: str) -> str:
        """
        Return the default model for a specific capability.
        Subclasses can override to return different models per capability.
        """
        return self._default_model()
