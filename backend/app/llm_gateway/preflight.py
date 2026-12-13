"""
LLM Preflight Service — validates LLM availability before project execution.

This service runs BEFORE the first agent call to catch infrastructure/account
issues early rather than failing deep into the orchestrator pipeline.

Design principles:
1. Preflight is best-effort — it verifies reachability but cannot guarantee
   sufficient quota for the full task.
2. Catalog existence ≠ actual availability. A model in MODEL_CATALOG may
   not be usable by the current account/provider.
3. Alternative discovery checks actual usability, not just catalog presence.
4. Provider-wide failures exclude ALL models from that provider in alternatives.
5. Results are persisted as JSONB so the frontend can display them.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from app.llm_gateway.capabilities import ModelCapability, RoutingMode
from app.llm_gateway.llm_errors import (
    AlternativeModel,
    LLMFailureReason,
    PreflightConfidence,
    PreflightResult,
)
from app.llm_gateway.model_registry import (
    get_model_definition,
    iter_enabled_models,
)
from app.llm_gateway.providers import (
    AuthenticationError,
    ContextLengthError,
    ModelNotFoundError,
    ProviderError,
    RateLimitError,
)

if TYPE_CHECKING:
    from app.llm_gateway.gateway import LLMGateway
    from app.llm_gateway.router import ProviderRegistry

logger = logging.getLogger(__name__)

# Minimum capabilities required for any ForgeMind agent
_REQUIRED_CAPABILITIES: set[ModelCapability] = {
    ModelCapability.CHAT,
    ModelCapability.STRUCTURED_OUTPUT,
}


class LLMPreflightService:
    """
    Validates LLM availability before project execution begins.

    Checks performed (in order):
    1. Provider configured (API key present, registered in ProviderRegistry)
    2. Model exists in catalog
    3. Model has required capabilities (chat + structured_output)
    4. Provider healthy (circuit breaker not open)
    5. Provider reachable (minimal health check call)
    6. Classify any failure precisely

    The service is read-only — it validates but does not modify routing
    or circuit breaker state.
    """

    def __init__(self, gateway: LLMGateway) -> None:
        self._gateway = gateway
        self._registry: ProviderRegistry = gateway.registry

    async def run_preflight(
        self,
        routing_mode: RoutingMode,
        requested_provider: str | None = None,
        requested_model: str | None = None,
    ) -> PreflightResult:
        """
        Full preflight validation.

        AUTO mode: Verify at least one provider+model is available and reachable.
        USER_SELECTED: Verify the specific model is available and reachable.

        Returns:
            PreflightResult with availability, failure reason, and alternatives.
        """
        if routing_mode == RoutingMode.USER_SELECTED:
            return await self._preflight_user_selected(
                requested_provider, requested_model,
            )
        else:
            return await self._preflight_auto()

    async def _preflight_user_selected(
        self,
        requested_provider: str | None,
        requested_model: str | None,
    ) -> PreflightResult:
        """Validate a specific user-selected model."""
        base = dict(
            requested_model=requested_model,
            requested_provider=requested_provider,
            routing_mode="user_selected",
        )

        # ── Step 1: Model must be specified ──────────────────────────────
        if not requested_model:
            return PreflightResult(
                available=False,
                resolved_model=None,
                failure_reason=LLMFailureReason.MODEL_UNAVAILABLE,
                failure_detail="No model specified for USER_SELECTED routing mode",
                **base,
            )

        # ── Step 2: Look up model in catalog ─────────────────────────────
        defn = get_model_definition(requested_model)
        if requested_provider and (defn is None or defn.provider_id != requested_provider):
            defn = get_model_definition(f"{requested_provider}/{requested_model}")

        if defn is None:
            # Model not in catalog at all
            alternatives = await self.discover_alternatives(
                failed_model=requested_model,
                failed_provider=None,
                required_capabilities=_REQUIRED_CAPABILITIES,
            )
            return PreflightResult(
                available=False,
                resolved_model=None,
                failure_reason=LLMFailureReason.MODEL_UNAVAILABLE,
                failure_detail=f"Model '{requested_model}' not found in catalog",
                alternatives=alternatives,
                **base,
            )

        # ── Step 3: Check capability compatibility ───────────────────────
        if not defn.has_capabilities(_REQUIRED_CAPABILITIES):
            missing = _REQUIRED_CAPABILITIES - defn.capabilities
            alternatives = await self.discover_alternatives(
                failed_model=defn.canonical_id,
                failed_provider=None,
                required_capabilities=_REQUIRED_CAPABILITIES,
            )
            return PreflightResult(
                available=False,
                resolved_model=defn.canonical_id,
                failure_reason=LLMFailureReason.CAPABILITY_MISMATCH,
                failure_detail=(
                    f"Model '{defn.canonical_id}' missing required capabilities: "
                    f"{sorted(c.value for c in missing)}"
                ),
                alternatives=alternatives,
                **base,
            )

        # ── Step 4: Check provider is configured (API key registered) ────
        provider_id = defn.provider_id
        if not self._registry.is_provider_available(provider_id):
            alternatives = await self.discover_alternatives(
                failed_model=defn.canonical_id,
                failed_provider=provider_id,
                required_capabilities=_REQUIRED_CAPABILITIES,
            )
            return PreflightResult(
                available=False,
                resolved_model=defn.canonical_id,
                failure_reason=LLMFailureReason.INVALID_CREDENTIALS,
                failure_detail=(
                    f"Provider '{provider_id}' not configured "
                    f"(missing API key or registration)"
                ),
                alternatives=alternatives,
                **base,
            )

        # ── Step 5: Check circuit breaker health ─────────────────────────
        if not self._registry.is_provider_healthy(provider_id):
            alternatives = await self.discover_alternatives(
                failed_model=defn.canonical_id,
                failed_provider=provider_id,
                required_capabilities=_REQUIRED_CAPABILITIES,
            )
            return PreflightResult(
                available=False,
                resolved_model=defn.canonical_id,
                failure_reason=LLMFailureReason.PROVIDER_UNHEALTHY,
                failure_detail=(
                    f"Provider '{provider_id}' circuit breaker is open "
                    f"(recent consecutive failures)"
                ),
                alternatives=alternatives,
                **base,
            )

        # ── Step 6: Live reachability check ──────────────────────────────
        try:
            provider_instance = self._registry.get_provider(provider_id)
            is_reachable = await provider_instance.check_model(defn.model_id)
        except AuthenticationError:
            alternatives = await self.discover_alternatives(
                failed_model=defn.canonical_id,
                failed_provider=provider_id,
                required_capabilities=_REQUIRED_CAPABILITIES,
            )
            return PreflightResult(
                available=False,
                resolved_model=defn.canonical_id,
                failure_reason=LLMFailureReason.INVALID_CREDENTIALS,
                failure_detail=f"Authentication failed for provider '{provider_id}'",
                alternatives=alternatives,
                **base,
            )
        except RateLimitError as exc:
            failure_reason = self.classify_error(exc, provider_id, defn.model_id)
            alternatives = await self.discover_alternatives(
                failed_model=defn.canonical_id,
                failed_provider=provider_id,
                required_capabilities=_REQUIRED_CAPABILITIES,
            )
            return PreflightResult(
                available=False,
                resolved_model=defn.canonical_id,
                failure_reason=failure_reason,
                failure_detail=str(exc),
                alternatives=alternatives,
                **base,
            )
        except ProviderError as exc:
            failure_reason = self.classify_error(exc, provider_id, defn.model_id)
            alternatives = await self.discover_alternatives(
                failed_model=defn.canonical_id,
                failed_provider=provider_id,
                required_capabilities=_REQUIRED_CAPABILITIES,
            )
            return PreflightResult(
                available=False,
                resolved_model=defn.canonical_id,
                failure_reason=failure_reason,
                failure_detail=str(exc),
                alternatives=alternatives,
                **base,
            )
        except Exception as exc:
            alternatives = await self.discover_alternatives(
                failed_model=defn.canonical_id,
                failed_provider=provider_id,
                required_capabilities=_REQUIRED_CAPABILITIES,
            )
            return PreflightResult(
                available=False,
                resolved_model=defn.canonical_id,
                failure_reason=LLMFailureReason.TEMPORARY_PROVIDER_FAILURE,
                failure_detail=f"Health check failed: {exc}",
                alternatives=alternatives,
                **base,
            )

        if not is_reachable:
            alternatives = await self.discover_alternatives(
                failed_model=defn.canonical_id,
                failed_provider=provider_id,
                required_capabilities=_REQUIRED_CAPABILITIES,
            )
            return PreflightResult(
                available=False,
                resolved_model=defn.canonical_id,
                failure_reason=LLMFailureReason.TEMPORARY_PROVIDER_FAILURE,
                failure_detail=(
                    f"Provider '{provider_id}' health check returned false "
                    f"(reachable but not responding correctly)"
                ),
                alternatives=alternatives,
                **base,
            )

        # ── All checks passed ────────────────────────────────────────────
        logger.info(
            "preflight: model=%s provider=%s AVAILABLE (confidence=REACHABLE)",
            defn.canonical_id, provider_id,
        )
        return PreflightResult(
            available=True,
            resolved_model=defn.canonical_id,
            confidence=PreflightConfidence.REACHABLE,
            **base,
        )

    async def _preflight_auto(self) -> PreflightResult:
        """
        AUTO mode: verify at least one model with required capabilities
        is available and reachable.
        """
        base = dict(
            requested_model=None,
            requested_provider=None,
            routing_mode="auto",
        )

        # Use the router's candidate selection to find eligible models
        from app.llm_gateway.capabilities import RoutingMode as RM
        candidates, decision = self._gateway.router.select_models(
            required_capabilities=_REQUIRED_CAPABILITIES,
            routing_mode=RM.AUTO,
        )

        if not candidates:
            return PreflightResult(
                available=False,
                resolved_model=None,
                failure_reason=LLMFailureReason.MODEL_UNAVAILABLE,
                failure_detail=(
                    "No models available for AUTO routing. "
                    f"Skipped: {decision.skipped}"
                ),
                **base,
            )

        # Try health check on the top candidate
        top_model = candidates[0]
        top_defn = get_model_definition(top_model)
        if top_defn:
            provider_id = top_defn.provider_id
            try:
                provider_instance = self._registry.get_provider(provider_id)
                is_reachable = await provider_instance.health_check()
                if is_reachable:
                    logger.info(
                        "preflight: AUTO mode, top_candidate=%s provider=%s AVAILABLE",
                        top_model, provider_id,
                    )
                    return PreflightResult(
                        available=True,
                        resolved_model=top_model,
                        confidence=PreflightConfidence.REACHABLE,
                        **base,
                    )
            except Exception as exc:
                logger.warning(
                    "preflight: AUTO mode, top_candidate=%s health_check failed: %s",
                    top_model, exc,
                )

        # Top candidate failed — but AUTO allows fallback, so check if
        # ANY candidate is from a healthy provider
        for model_id in candidates[1:]:
            defn = get_model_definition(model_id)
            if defn and self._registry.is_provider_healthy(defn.provider_id):
                logger.info(
                    "preflight: AUTO mode, fallback_candidate=%s AVAILABLE",
                    model_id,
                )
                return PreflightResult(
                    available=True,
                    resolved_model=model_id,
                    confidence=PreflightConfidence.CATALOG_ONLY,
                    **base,
                )

        return PreflightResult(
            available=False,
            resolved_model=None,
            failure_reason=LLMFailureReason.PROVIDER_UNHEALTHY,
            failure_detail="All candidate providers are unhealthy or unreachable",
            **base,
        )

    async def discover_alternatives(
        self,
        failed_model: str,
        failed_provider: str | None,
        required_capabilities: set[ModelCapability],
    ) -> list[AlternativeModel]:
        """
        Find compatible alternative models when the requested one is unavailable.

        Each alternative MUST satisfy:
        - Provider is configured (API key present)
        - Provider is healthy (circuit breaker not open)
        - Model has required capabilities
        - Model is NOT the failed model
        - If failure is provider-wide, excludes all models from that provider
        - Appropriate context/output limits (>= 4096 output tokens)

        Does NOT perform live health checks on alternatives to avoid
        excessive API calls during preflight.
        """
        alternatives: list[AlternativeModel] = []
        min_output_tokens = 4096

        for defn in iter_enabled_models():
            # Skip the failed model
            if defn.canonical_id == failed_model or defn.model_id == failed_model:
                continue

            # Skip models from the failed provider (provider-wide failure)
            if failed_provider and defn.provider_id == failed_provider:
                continue

            # Check capabilities
            if not defn.has_capabilities(required_capabilities):
                continue

            # Check provider is configured
            if not self._registry.is_provider_available(defn.provider_id):
                continue

            # Check provider is healthy
            if not self._registry.is_provider_healthy(defn.provider_id):
                continue

            # Check output limits
            if defn.max_output_tokens < min_output_tokens:
                continue

            alternatives.append(AlternativeModel(
                model_id=defn.model_id,
                canonical_id=defn.canonical_id,
                provider_id=defn.provider_id,
                display_name=defn.display_name,
                tier=defn.tier.value,
                capabilities=sorted(c.value for c in defn.capabilities),
            ))

        return alternatives

    def classify_error(
        self,
        error: Exception,
        provider_id: str,
        model_id: str,
    ) -> LLMFailureReason:
        """
        Map provider exceptions to LLMFailureReason.

        Examines both exception type and message content for precise
        classification. Rate limit errors are further distinguished
        between temporary rate limiting and quota exhaustion.
        """
        error_str = str(error).lower()

        if isinstance(error, AuthenticationError):
            return LLMFailureReason.INVALID_CREDENTIALS

        if isinstance(error, ModelNotFoundError):
            return LLMFailureReason.MODEL_UNAVAILABLE

        if isinstance(error, ContextLengthError):
            return LLMFailureReason.CONTEXT_LIMIT

        if isinstance(error, RateLimitError):
            # Distinguish quota exhaustion from temporary rate limiting
            if any(kw in error_str for kw in (
                "quota", "exceeded", "resource_exhausted",
                "billing", "plan",
            )):
                return LLMFailureReason.QUOTA_EXHAUSTED
            return LLMFailureReason.RATE_LIMITED

        if isinstance(error, ProviderError):
            if "billing" in error_str or "payment" in error_str:
                return LLMFailureReason.BILLING_UNAVAILABLE
            if "not found" in error_str or "does not exist" in error_str:
                return LLMFailureReason.MODEL_UNAVAILABLE
            if not error.retryable:
                return LLMFailureReason.PROVIDER_UNHEALTHY

        return LLMFailureReason.TEMPORARY_PROVIDER_FAILURE
