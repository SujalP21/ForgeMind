"""
LLM Gateway — unified multi-provider interface for all LLM operations.

Architecture reference: Section 2.8

This is the single entry point for all LLM calls in the platform.
Agents call gateway.generate() and the gateway handles:
- Capability-based model selection (via ModelRouter)
- Provider routing (model → provider mapping)
- Dynamic fallback (iterate candidates, not hardcoded chains)
- Cost calculation and tracking
- Telemetry (latency, tokens, costs, failures, routing decisions)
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

from app.config import get_settings
from app.llm_gateway.capabilities import ModelCapability, ModelTier, RoutingMode
from app.llm_gateway.cost_calculator import CostCalculator
from app.llm_gateway.model_registry import (
    clamp_max_tokens,
    get_model_definition,
    get_model_output_limit,
)
from app.llm_gateway.router import ModelRouter, ProviderRegistry, RoutingDecision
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
        "cost_usd", "error", "routing_decision",
        "agent_name", "phase",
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
        self.routing_decision: RoutingDecision | None = None
        self.agent_name: str = ""
        self.phase: str = ""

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
    - Capability-based model selection
    - Provider routing with dynamic candidate resolution
    - Automatic fallback across providers (no hardcoded chains)
    - Cost calculation per call
    - Circuit-breaker health tracking
    - Retry with exponential backoff for transient errors (429, 5xx)
    - Structured JSON output support
    - Embedding generation
    - Streaming interface for WebSocket integration
    - Full observability: every call records routing decision
    """

    # Retry config for transient errors within a single model attempt
    _RETRY_MAX: int = 2
    _RETRY_BASE_DELAY: float = 1.0
    _RETRY_MAX_DELAY: float = 10.0

    def __init__(self) -> None:
        self.registry = ProviderRegistry()
        self.router = ModelRouter(self.registry)
        self.cost_calculator = CostCalculator()

    # ═══════════════════════════════════════════════════════════════════════════
    # PRIMARY API — called by BaseAgent.call_llm()
    # ═══════════════════════════════════════════════════════════════════════════

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        *,
        # Capability-based routing (new architecture)
        required_capabilities: set[ModelCapability] | None = None,
        routing_mode: RoutingMode = RoutingMode.AUTO,
        preferred_provider: str | None = None,
        preferred_model: str | None = None,
        preferred_tier: ModelTier | None = None,
        # Legacy compatibility
        model: str | None = None,
        # Generation params
        temperature: float = 0.1,
        max_tokens: int = 8192,
        # Observability
        agent_name: str = "",
        phase: str = "",
    ) -> dict:
        """
        Generate a response from the best available LLM.

        Routing modes:
        - AUTO: Router picks best available model satisfying capabilities
        - USER_SELECTED: Use exactly the specified provider+model
        - CAPABILITY_BASED: Strict capability filtering

        Backward compatibility:
        - If `model` is passed (legacy), it's treated as preferred_model
          in AUTO routing mode.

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
                "routing_decision": dict,
            }

        Raises:
            ProviderError: If ALL candidate models fail.
        """
        # Default capabilities
        if required_capabilities is None:
            required_capabilities = {ModelCapability.CHAT}

        # Legacy compatibility: if model is passed, use it as preferred_model
        if model and not preferred_model:
            preferred_model = model

        # Resolve candidates via router
        candidates, routing_decision = self.router.select_models(
            required_capabilities=required_capabilities,
            routing_mode=routing_mode,
            preferred_provider=preferred_provider,
            preferred_model=preferred_model,
            preferred_tier=preferred_tier,
            min_output_tokens=max_tokens,
        )

        if not candidates:
            raise ProviderError(
                f"No eligible models found for capabilities "
                f"{sorted(c.value for c in required_capabilities)}. "
                f"Routing: {routing_decision.to_dict()}",
                provider="gateway",
                model="none",
            )

        telemetry = _CallTelemetry()
        telemetry.routing_decision = routing_decision
        telemetry.agent_name = agent_name
        telemetry.phase = phase
        last_error: Exception | None = None

        for model_id in candidates:
            telemetry.models_tried.append(model_id)
            telemetry.attempts += 1

            # Resolve provider
            provider_id = self.router.resolve_provider_for_model(model_id)
            if not provider_id:
                logger.warning("gateway: no provider for model '%s', skipping", model_id)
                continue

            try:
                provider_instance = self.registry.get_provider(provider_id)
            except ValueError as exc:
                logger.warning("gateway: provider '%s' unavailable: %s", provider_id, exc)
                continue

            # Clamp max_tokens to model's output limit
            clamped_max_tokens = clamp_max_tokens(max_tokens, model_id)

            # Attempt with retries
            try:
                response = await self._attempt_with_retry(
                    provider_instance=provider_instance,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=model_id,
                    temperature=temperature,
                    max_tokens=clamped_max_tokens,
                )

                # Success
                cost = self.cost_calculator.calculate(
                    model_id, response.prompt_tokens, response.completion_tokens,
                )
                self.registry.record_success(model_id)
                telemetry.finish(response, cost)
                self._log_telemetry(telemetry)

                return {
                    "content": response.content,
                    "model": model_id,
                    "provider": response.provider,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "cost_usd": cost,
                    "total_tokens": response.total_tokens,
                    "latency_ms": telemetry.latency_ms,
                    "attempts": telemetry.attempts,
                    "routing_decision": routing_decision.to_dict(),
                }

            except AuthenticationError:
                self.registry.record_failure(model_id)
                logger.warning(
                    "gateway: auth error on model=%s provider=%s — trying next candidate",
                    model_id, provider_id,
                )
                last_error = AuthenticationError(
                    f"Authentication failed for {provider_id}",
                    provider=provider_id, model=model_id,
                )
                continue

            except ProviderError as exc:
                self.registry.record_failure(model_id)
                last_error = exc
                logger.warning(
                    "gateway: error on model=%s: %s — trying next candidate",
                    model_id, exc,
                )
                continue

            except Exception as exc:
                self.registry.record_failure(model_id)
                last_error = exc
                logger.warning(
                    "gateway: unexpected error on model=%s: %s — trying next candidate",
                    model_id, exc,
                )
                continue

        # All candidates failed
        telemetry.fail(str(last_error))
        self._log_telemetry(telemetry)

        raise ProviderError(
            f"All candidate models failed. "
            f"Tried: {candidates}. Last error: {last_error}",
            provider="gateway",
            model=candidates[0] if candidates else "none",
            retryable=False,
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # STRUCTURED OUTPUT — JSON mode
    # ═══════════════════════════════════════════════════════════════════════════

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str = "",
        *,
        required_capabilities: set[ModelCapability] | None = None,
        routing_mode: RoutingMode = RoutingMode.AUTO,
        preferred_provider: str | None = None,
        preferred_model: str | None = None,
        preferred_tier: ModelTier | None = None,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        response_schema: type | None = None,
        agent_name: str = "",
        phase: str = "",
    ) -> dict:
        """
        Generate structured (JSON) output.

        Adds STRUCTURED_OUTPUT to required capabilities automatically.
        """
        if required_capabilities is None:
            required_capabilities = {ModelCapability.CHAT}
        required_capabilities = required_capabilities | {ModelCapability.STRUCTURED_OUTPUT}

        if model and not preferred_model:
            preferred_model = model

        candidates, routing_decision = self.router.select_models(
            required_capabilities=required_capabilities,
            routing_mode=routing_mode,
            preferred_provider=preferred_provider,
            preferred_model=preferred_model,
            preferred_tier=preferred_tier,
        )

        if not candidates:
            raise ProviderError(
                f"No eligible models for structured output. "
                f"Routing: {routing_decision.to_dict()}",
                provider="gateway", model="none",
            )

        telemetry = _CallTelemetry()
        telemetry.routing_decision = routing_decision
        telemetry.agent_name = agent_name
        telemetry.phase = phase
        last_error: Exception | None = None

        for model_id in candidates:
            telemetry.models_tried.append(model_id)
            telemetry.attempts += 1

            provider_id = self.router.resolve_provider_for_model(model_id)
            if not provider_id:
                continue

            try:
                provider_instance = self.registry.get_provider(provider_id)
            except ValueError:
                continue

            clamped_max_tokens = clamp_max_tokens(max_tokens, model_id)

            try:
                response = await self._attempt_structured_with_retry(
                    provider_instance=provider_instance,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=model_id,
                    temperature=temperature,
                    max_tokens=clamped_max_tokens,
                    response_schema=response_schema,
                )

                cost = self.cost_calculator.calculate(
                    model_id, response.prompt_tokens, response.completion_tokens,
                )
                self.registry.record_success(model_id)
                telemetry.finish(response, cost)
                self._log_telemetry(telemetry)

                return {
                    "content": response.content,
                    "model": model_id,
                    "provider": response.provider,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "cost_usd": cost,
                    "total_tokens": response.total_tokens,
                    "latency_ms": telemetry.latency_ms,
                    "attempts": telemetry.attempts,
                    "routing_decision": routing_decision.to_dict(),
                }

            except Exception as exc:
                self.registry.record_failure(model_id)
                last_error = exc
                continue

        telemetry.fail(str(last_error))
        self._log_telemetry(telemetry)

        raise ProviderError(
            f"Structured generation failed on all models. Last error: {last_error}",
            provider="gateway", model=candidates[0] if candidates else "none",
            retryable=False,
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
        Generate an embedding vector.

        Uses capability-based routing with EMBEDDINGS capability.
        Falls back across providers dynamically.
        """
        candidates, decision = self.router.select_models(
            required_capabilities={ModelCapability.EMBEDDINGS},
            routing_mode=RoutingMode.AUTO,
            preferred_model=model,
        )

        if not candidates:
            raise ProviderError(
                "No healthy providers available for embeddings",
                provider="gateway", model=model,
            )

        last_error: Exception | None = None

        for embed_model in candidates:
            provider_id = self.router.resolve_provider_for_model(embed_model)
            if not provider_id:
                continue
            try:
                provider_instance = self.registry.get_provider(provider_id)
                result = await provider_instance.embed(text, model=embed_model)
                if result:
                    self.registry.record_success(embed_model)
                    logger.debug(
                        "gateway: embed model=%s dim=%d", embed_model, len(result),
                    )
                    return result
            except NotImplementedError:
                self.registry.record_failure(embed_model)
                logger.debug(
                    "gateway: provider '%s' does not support embedding", provider_id,
                )
                continue
            except Exception as exc:
                self.registry.record_failure(embed_model)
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
        *,
        required_capabilities: set[ModelCapability] | None = None,
        routing_mode: RoutingMode = RoutingMode.AUTO,
        preferred_model: str | None = None,
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a response token-by-token."""
        if required_capabilities is None:
            required_capabilities = {ModelCapability.CHAT, ModelCapability.STREAMING}
        else:
            required_capabilities = required_capabilities | {ModelCapability.STREAMING}

        if model and not preferred_model:
            preferred_model = model

        candidates, decision = self.router.select_models(
            required_capabilities=required_capabilities,
            routing_mode=routing_mode,
            preferred_model=preferred_model,
        )

        if not candidates:
            raise ProviderError(
                "No healthy providers available for streaming",
                provider="gateway", model="none",
            )

        model_to_use = candidates[0]
        provider_id = self.router.resolve_provider_for_model(model_to_use)
        if not provider_id:
            raise ProviderError(
                f"No provider for model {model_to_use}",
                provider="gateway", model=model_to_use,
            )

        provider_instance = self.registry.get_provider(provider_id)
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
        return self.registry.get_health_status()

    async def check_all_providers(self) -> dict[str, bool]:
        """Run health checks against all configured providers."""
        results: dict[str, bool] = {}
        for provider_id, provider in self.registry._providers.items():
            try:
                results[provider_id] = await provider.health_check()
            except Exception:
                results[provider_id] = False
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

        raise last_error or ProviderError(
            f"Retries exhausted for model {model}",
            provider="unknown", model=model,
        )

    async def _attempt_structured_with_retry(
        self,
        provider_instance: Any,
        prompt: str,
        system_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        response_schema: type | None = None,
    ) -> ProviderResponse:
        """Attempt structured generation with retries."""
        last_error: Exception | None = None

        for attempt in range(1, self._RETRY_MAX + 1):
            try:
                response = await provider_instance.generate_structured(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_schema=response_schema,
                )
                return response

            except RateLimitError as exc:
                last_error = exc
                delay = exc.retry_after or min(
                    self._RETRY_BASE_DELAY * (2 ** (attempt - 1)),
                    self._RETRY_MAX_DELAY,
                )
                await asyncio.sleep(delay)
                continue

            except ProviderError as exc:
                if not exc.retryable:
                    raise
                last_error = exc
                if attempt < self._RETRY_MAX:
                    delay = min(
                        self._RETRY_BASE_DELAY * (2 ** (attempt - 1)),
                        self._RETRY_MAX_DELAY,
                    )
                    await asyncio.sleep(delay)
                continue

        raise last_error or ProviderError(
            f"Retries exhausted for structured generation on {model}",
            provider="unknown", model=model,
        )

    def _log_telemetry(self, telemetry: _CallTelemetry) -> None:
        """Emit structured telemetry log for a completed gateway call."""
        routing = ""
        if telemetry.routing_decision:
            routing = (
                f" routing={telemetry.routing_decision.routing_mode}"
                f" caps={telemetry.routing_decision.requested_capabilities}"
            )

        agent_info = ""
        if telemetry.agent_name:
            agent_info = f" agent={telemetry.agent_name}"

        if telemetry.error:
            logger.warning(
                "gateway_call: FAILED models_tried=%s attempts=%d latency=%.1fms%s%s error=%s",
                telemetry.models_tried,
                telemetry.attempts,
                telemetry.latency_ms,
                agent_info,
                routing,
                telemetry.error,
            )
        else:
            logger.info(
                "gateway_call: model=%s provider=%s tokens=%d+%d cost=$%.6f "
                "latency=%.1fms attempts=%d%s%s",
                telemetry.final_model,
                telemetry.final_provider,
                telemetry.prompt_tokens,
                telemetry.completion_tokens,
                telemetry.cost_usd,
                telemetry.latency_ms,
                telemetry.attempts,
                agent_info,
                routing,
            )
