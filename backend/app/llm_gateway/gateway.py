"""
LLM Gateway — unified multi-provider interface for all LLM operations.

Architecture reference: Section 2.8

This is the single entry point for all LLM calls in the platform.
Agents call gateway.generate() and the gateway handles:
- Provider routing (model → provider mapping)
- Fallback chains (automatic failover on error)
- Cost calculation and tracking
- Telemetry (latency, tokens, costs, failures)
- Retry with exponential backoff on transient errors
- Structured output (JSON mode) support
- Embedding generation
- Streaming interface (future WebSocket support)

Contract: gateway.generate() returns a dict with keys:
  content, model, provider, prompt_tokens, completion_tokens, cost_usd
This matches the interface expected by BaseAgent.call_llm() in agents/base.py.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncIterator

from pydantic import BaseModel

from app.config import get_settings
from app.llm_gateway.cost_calculator import CostCalculator
from app.llm_gateway.model_registry import clamp_max_tokens, get_model_output_limit
from app.llm_gateway.router import ProviderRegistry
from app.llm_gateway.providers import (
    ProviderError,
    ProviderResponse,
    RateLimitError,
    AuthenticationError,
    StreamChunk,
)

logger = logging.getLogger(__name__)


# ─── Telemetry dataclass ─────────────────────────────────────────────────────

class _CallTelemetry:
    """Collects telemetry for a single gateway call (including retries)."""
    __slots__ = (
        "started_at", "finished_at", "attempts", "models_tried",
        "final_model", "final_provider", "prompt_tokens", "completion_tokens",
        "cost_usd", "error",
    )

    def __init__(self) -> None:
        self.started_at: float = time.monotonic()
        self.finished_at: float = 0.0
        self.attempts: int = 0
        self.models_tried: list[str] = []
        self.final_model: str = ""
        self.final_provider: str = ""
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.cost_usd: float = 0.0
        self.error: str | None = None

    @property
    def latency_ms(self) -> float:
        if self.finished_at:
            return (self.finished_at - self.started_at) * 1000
        return 0.0

    def finish(self, response: ProviderResponse, cost: float) -> None:
        self.finished_at = time.monotonic()
        self.final_model = response.model
        self.final_provider = response.provider
        self.prompt_tokens = response.prompt_tokens
        self.completion_tokens = response.completion_tokens
        self.cost_usd = cost

    def fail(self, error: str) -> None:
        self.finished_at = time.monotonic()
        self.error = error


# ─── LLM Gateway ─────────────────────────────────────────────────────────────

class LLMGateway:
    """
    Multi-provider LLM gateway — the only interface agents use for LLM access.

    Features:
    - Provider routing with model → provider mapping
    - Automatic fallback chains on provider failure
    - Cost calculation per call
    - Circuit-breaker health tracking
    - Retry with exponential backoff for transient errors (429, 5xx)
    - Structured JSON output support
    - Embedding generation
    - Streaming interface for WebSocket integration
    - Telemetry logging
    """

    # Retry config for transient errors within a single model attempt
    _RETRY_MAX: int = 2
    _RETRY_BASE_DELAY: float = 1.0
    _RETRY_MAX_DELAY: float = 10.0

    def __init__(self) -> None:
        self.router = ProviderRegistry()
        self.cost_calculator = CostCalculator()

    # ═══════════════════════════════════════════════════════════════════════════
    # PRIMARY API — called by BaseAgent.call_llm()
    # ═══════════════════════════════════════════════════════════════════════════

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        fallback_model: str | None = None,
    ) -> dict:
        """
        Generate a response from the best available LLM.

        Tries the primary model, then each model in the fallback chain.
        Each model attempt includes retries for transient errors.

        Args:
            prompt: User/agent prompt.
            system_prompt: System-level instructions.
            model: Primary model (defaults to settings.default_llm_model).
            provider: Force a specific provider (overrides model-based routing).
            temperature: Sampling temperature (0.0–2.0).
            max_tokens: Max output tokens.
            fallback_model: Explicit fallback (from agent registry).

        Returns:
            {
                "content": str,
                "model": str,
                "provider": str,
                "prompt_tokens": int,
                "completion_tokens": int,
                "cost_usd": float,
                "total_tokens": int,
                "latency_ms": float,
                "attempts": int,
            }

        Raises:
            ProviderError: If ALL models in the fallback chain fail.
        """
        settings = get_settings()
        primary_model = model or settings.default_llm_model

        # Build fallback chain based on required capabilities
        caps = {"chat"}
        chain = self.router.build_fallback_chain(primary_model, caps, fallback_model)
        chain = self.router.filter_healthy(chain, caps)

        if not chain:
            raise ProviderError(
                "No healthy providers available in the fallback chain",
                provider="gateway", model=primary_model,
            )

        telemetry = _CallTelemetry()
        last_error: Exception | None = None

        for model_name in chain:
            telemetry.models_tried.append(model_name)
            telemetry.attempts += 1

            # Resolve provider for this model
            provider_name = provider or self.router.resolve_provider_for_model(model_name)

            try:
                provider_instance = self.router.get_provider(provider_name)
            except ValueError as exc:
                logger.warning("gateway: skipping unknown provider '%s': %s", provider_name, exc)
                continue

            # Clamp max_tokens to model's documented output limit
            clamped_max_tokens = clamp_max_tokens(max_tokens, model_name)

            # Attempt with retries for transient errors
            try:
                response = await self._attempt_with_retry(
                    provider_instance=provider_instance,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=model_name,
                    temperature=temperature,
                    max_tokens=clamped_max_tokens,
                )

                # Success — calculate cost and record health
                cost = self.cost_calculator.calculate(
                    model_name, response.prompt_tokens, response.completion_tokens,
                )
                self.router.record_success(model_name, caps)
                telemetry.finish(response, cost)

                self._log_telemetry(telemetry)

                return {
                    "content": response.content,
                    "model": model_name,
                    "provider": response.provider,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "cost_usd": cost,
                    "total_tokens": response.total_tokens,
                    "latency_ms": telemetry.latency_ms,
                    "attempts": telemetry.attempts,
                }

            except AuthenticationError:
                # Auth errors are not retryable and not worth trying fallbacks
                # on the same provider (the key is bad), but we CAN try
                # a different provider via fallback
                self.router.record_failure(model_name, caps)
                logger.warning(
                    "gateway: auth error on model=%s provider=%s — trying fallback",
                    model_name, provider_name,
                )
                last_error = AuthenticationError(
                    f"Authentication failed for {provider_name}",
                    provider=provider_name, model=model_name,
                )
                continue

            except ProviderError as exc:
                self.router.record_failure(model_name, caps)
                last_error = exc
                if not exc.retryable:
                    logger.warning(
                        "gateway: non-retryable error on model=%s: %s — trying fallback",
                        model_name, exc,
                    )
                else:
                    logger.warning(
                        "gateway: retryable error exhausted on model=%s: %s — trying fallback",
                        model_name, exc,
                    )
                continue

            except Exception as exc:
                self.router.record_failure(model_name, caps)
                last_error = exc
                logger.warning(
                    "gateway: unexpected error on model=%s: %s — trying fallback",
                    model_name, exc,
                )
                continue

        # All models failed
        telemetry.fail(str(last_error))
        self._log_telemetry(telemetry)

        raise ProviderError(
            f"All models in fallback chain failed. "
            f"Tried: {chain}. Last error: {last_error}",
            provider="gateway",
            model=primary_model,
            retryable=False,
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # STRUCTURED OUTPUT — JSON mode
    # ═══════════════════════════════════════════════════════════════════════════

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str = "",
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        response_schema: type[BaseModel] | None = None,
        fallback_model: str | None = None,
    ) -> dict:
        """
        Generate a structured JSON response.

        Uses native JSON mode where supported (Gemini, OpenAI).
        Falls back to prompt-based JSON instructions for Claude.
        Includes automatic retry on invalid JSON output.

        Returns same dict as generate() with guaranteed valid JSON in "content".
        """
        settings = get_settings()
        primary_model = model or settings.default_llm_model
        caps = {"chat", "json_mode"}
        chain = self.router.build_fallback_chain(primary_model, caps, fallback_model)
        chain = self.router.filter_healthy(chain, caps)

        if not chain:
            raise ProviderError(
                "No healthy providers available",
                provider="gateway", model=primary_model,
            )

        last_error: Exception | None = None

        for model_name in chain:
            provider_name = self.router.resolve_provider_for_model(model_name)

            try:
                provider_instance = self.router.get_provider(provider_name)
            except ValueError:
                continue

            # Clamp max_tokens to model's documented output limit
            clamped_max_tokens = clamp_max_tokens(max_tokens, model_name)

            try:
                response = await provider_instance.generate_structured(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=model_name,
                    temperature=temperature,
                    max_tokens=clamped_max_tokens,
                    response_schema=response_schema,
                )

                cost = self.cost_calculator.calculate(
                    model_name, response.prompt_tokens, response.completion_tokens,
                )
                self.router.record_success(model_name, caps)

                return {
                    "content": response.content,
                    "model": model_name,
                    "provider": response.provider,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "cost_usd": cost,
                    "total_tokens": response.total_tokens,
                }

            except ProviderError as exc:
                self.router.record_failure(model_name, caps)
                last_error = exc
                continue
            except Exception as exc:
                self.router.record_failure(model_name, caps)
                last_error = exc
                continue

        raise ProviderError(
            f"Structured generation failed on all models. Last error: {last_error}",
            provider="gateway", model=primary_model, retryable=False,
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # EMBEDDING
    # ═══════════════════════════════════════════════════════════════════════════

    async def embed(
        self,
        text: str,
        model: str = "text-embedding-3-small",
    ) -> list[float]:
        """
        Generate an embedding vector (1536-dim by default).

        Uses the provider that supports the requested embedding model.
        Falls back to alternative embedding models if primary fails.
        """
        caps = {"embeddings"}
        embed_chain = self.router.build_fallback_chain(model, caps)
        embed_chain = self.router.filter_healthy(embed_chain, caps)

        if not embed_chain:
            raise ProviderError(
                "No healthy providers available for embeddings",
                provider="gateway", model=model,
            )

        last_error: Exception | None = None

        for embed_model in embed_chain:
            prov_name = self.router.resolve_provider_for_model(embed_model)
            try:
                provider_instance = self.router.get_provider(prov_name)
                result = await provider_instance.embed(text, model=embed_model)
                if result:
                    self.router.record_success(embed_model, caps)
                    logger.debug(
                        "gateway: embed model=%s dim=%d", embed_model, len(result),
                    )
                    return result
            except NotImplementedError:
                self.router.record_failure(embed_model, caps)
                logger.debug(
                    "gateway: provider '%s' does not support embedding", prov_name,
                )
                continue
            except Exception as exc:
                self.router.record_failure(embed_model, caps)
                last_error = exc
                logger.warning(
                    "gateway: embed failed on model=%s: %s", embed_model, exc,
                )
                continue

        raise ProviderError(
            f"Embedding failed on all models. Last error: {last_error}",
            provider="gateway", model=model, retryable=False,
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # STREAMING — for future WebSocket integration
    # ═══════════════════════════════════════════════════════════════════════════

    async def stream(
        self,
        prompt: str,
        system_prompt: str = "",
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream a response token-by-token.

        Designed for WebSocket integration — each StreamChunk contains
        a text fragment that can be pushed to the client immediately.

        The final chunk (is_final=True) includes token counts.

        Usage:
            async for chunk in gateway.stream(prompt):
                await ws.send_json({"text": chunk.content, "done": chunk.is_final})
        """
        settings = get_settings()
        primary_model = model or settings.default_llm_model
        caps = {"chat", "streaming"}
        chain = self.router.build_fallback_chain(primary_model, caps)
        chain = self.router.filter_healthy(chain, caps)

        if not chain:
            raise ProviderError(
                "No healthy providers available for streaming",
                provider="gateway", model=primary_model,
            )

        model_to_use = chain[0]
        provider_name = self.router.resolve_provider_for_model(model_to_use)
        provider_instance = self.router.get_provider(provider_name)

        # Clamp max_tokens to model's documented output limit
        clamped_max_tokens = clamp_max_tokens(max_tokens, model_to_use)

        async for chunk in provider_instance.stream(
            prompt=prompt,
            system_prompt=system_prompt,
            model=model_to_use,
            temperature=temperature,
            max_tokens=clamped_max_tokens,
        ):
            yield chunk

    # ═══════════════════════════════════════════════════════════════════════════
    # HEALTH & DIAGNOSTICS
    # ═══════════════════════════════════════════════════════════════════════════

    def get_health_status(self) -> dict:
        """Get health status for all providers (for admin dashboard)."""
        return self.router.get_health_status()

    async def check_all_providers(self) -> dict[str, bool]:
        """Run health checks against all configured providers."""
        results: dict[str, bool] = {}
        for provider_name, provider in self.router._providers.items():
            try:
                results[provider_name] = await provider.health_check()
            except Exception:
                results[provider_name] = False
        return results

    # ═══════════════════════════════════════════════════════════════════════════
    # INTERNAL — retry logic, telemetry
    # ═══════════════════════════════════════════════════════════════════════════

    async def _attempt_with_retry(
        self,
        provider_instance: Any,
        prompt: str,
        system_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> ProviderResponse:
        """
        Attempt a single model with retries for transient errors.

        Retries on:
        - RateLimitError (with respect to retry-after header)
        - ProviderError with retryable=True

        Does NOT retry on:
        - AuthenticationError (bad API key)
        - ModelNotFoundError (model doesn't exist)
        - ContentFilterError (content blocked)
        - ContextLengthError (input too long)
        """
        last_error: Exception | None = None

        model_limit = get_model_output_limit(model)
        logger.debug(
            "token_budget: model=%s requested=%d model_limit=%s final=%d",
            model, max_tokens,
            str(model_limit) if model_limit is not None else "unknown",
            max_tokens,
        )

        for attempt in range(1, self._RETRY_MAX + 1):
            try:
                response = await provider_instance.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response

            except RateLimitError as exc:
                last_error = exc
                # Respect retry-after header if present
                delay = exc.retry_after or min(
                    self._RETRY_BASE_DELAY * (2 ** (attempt - 1)),
                    self._RETRY_MAX_DELAY,
                )
                logger.info(
                    "gateway: rate limited on model=%s, retrying in %.1fs (attempt %d/%d)",
                    model, delay, attempt, self._RETRY_MAX,
                )
                await asyncio.sleep(delay)
                continue

            except ProviderError as exc:
                if not exc.retryable:
                    raise  # Propagate non-retryable errors immediately
                last_error = exc
                if attempt < self._RETRY_MAX:
                    delay = min(
                        self._RETRY_BASE_DELAY * (2 ** (attempt - 1)),
                        self._RETRY_MAX_DELAY,
                    )
                    logger.info(
                        "gateway: transient error on model=%s, retrying in %.1fs: %s",
                        model, delay, exc,
                    )
                    await asyncio.sleep(delay)
                continue

        # All retries exhausted for this model
        raise last_error or ProviderError(
            f"Retries exhausted for model {model}",
            provider="unknown", model=model,
        )

    def _log_telemetry(self, telemetry: _CallTelemetry) -> None:
        """Emit structured telemetry log for a completed gateway call."""
        if telemetry.error:
            logger.warning(
                "gateway_call: FAILED models_tried=%s attempts=%d latency=%.1fms error=%s",
                telemetry.models_tried,
                telemetry.attempts,
                telemetry.latency_ms,
                telemetry.error,
            )
        else:
            logger.info(
                "gateway_call: model=%s provider=%s tokens=%d+%d cost=$%.6f "
                "latency=%.1fms attempts=%d",
                telemetry.final_model,
                telemetry.final_provider,
                telemetry.prompt_tokens,
                telemetry.completion_tokens,
                telemetry.cost_usd,
                telemetry.latency_ms,
                telemetry.attempts,
            )
