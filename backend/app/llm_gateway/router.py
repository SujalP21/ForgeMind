"""
Provider Registry + Model Router — capability-based, provider-agnostic routing.

Architecture:
    ProviderRegistry: Manages provider instances and their health.
    ModelRouter:      Resolves capability requirements to candidate models.

Design principles:
- NO hardcoded MODEL_FALLBACK_CHAINS
- NO hardcoded AGENT_MODEL_ROUTING
- Agents request capabilities, not model names
- Routing is resolved dynamically from catalog + availability + health
- Adding a provider = implementing BaseProvider + registering it here
- Adding a model = adding it to MODEL_CATALOG in model_registry.py
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from app.config import get_settings
from app.llm_gateway.capabilities import ModelCapability, ModelTier, RoutingMode
from app.llm_gateway.model_registry import (
    ModelDefinition,
    MODEL_CATALOG,
    get_model_definition,
    get_model_definitions_for_provider,
    iter_enabled_models,
)
from app.llm_gateway.providers import BaseProvider

logger = logging.getLogger(__name__)


# ─── Provider Health Tracking ─────────────────────────────────────────────────

@dataclass
class ProviderHealth:
    """Circuit-breaker health tracking for a provider."""
    consecutive_failures: int = 0
    last_failure_time: float = 0.0
    last_success_time: float = 0.0
    is_healthy: bool = True

    # Circuit breaker thresholds
    FAILURE_THRESHOLD: int = 3
    RECOVERY_TIMEOUT: float = 120.0  # seconds

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.last_success_time = time.monotonic()
        self.is_healthy = True

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        self.last_failure_time = time.monotonic()
        if self.consecutive_failures >= self.FAILURE_THRESHOLD:
            self.is_healthy = False
            logger.warning(
                "circuit_breaker: provider marked unhealthy after %d consecutive failures",
                self.consecutive_failures,
            )

    def check_recovery(self) -> bool:
        """Check if enough time has passed to attempt recovery."""
        if self.is_healthy:
            return True
        elapsed = time.monotonic() - self.last_failure_time
        if elapsed >= self.RECOVERY_TIMEOUT:
            logger.info(
                "circuit_breaker: attempting recovery after %.1fs",
                elapsed,
            )
            return True
        return False

    def to_dict(self) -> dict:
        return {
            "consecutive_failures": self.consecutive_failures,
            "is_healthy": self.is_healthy,
            "last_failure_time": self.last_failure_time,
            "last_success_time": self.last_success_time,
        }


# ─── Model Skip Reason (observability) ───────────────────────────────────────

@dataclass
class ModelSkipReason:
    """Records why a model was skipped during routing."""
    canonical_id: str
    reason: str

    def to_dict(self) -> dict:
        return {"model": self.canonical_id, "reason": self.reason}


# ─── Provider Registry ───────────────────────────────────────────────────────

class ProviderRegistry:
    """
    Manages provider instances and their health.

    Providers are registered at init time based on configuration.
    Missing API keys → provider not registered (no crash).
    """

    def __init__(self) -> None:
        self._providers: dict[str, BaseProvider] = {}
        self._health: dict[str, ProviderHealth] = {}
        # Per-model health (keyed by canonical_id)
        self._model_health: dict[str, ProviderHealth] = {}
        self._register_configured_providers()

    def _register_configured_providers(self) -> None:
        """
        Register all providers whose configuration is available.

        A provider with a missing API key is simply not registered —
        it will not participate in routing.
        """
        settings = get_settings()

        # OpenAI
        if settings.openai_api_key:
            try:
                from app.llm_gateway.providers.openai_compat import OpenAICompatProvider
                provider = OpenAICompatProvider()
                if provider.is_configured():
                    self._providers["openai"] = provider
                    self._health["openai"] = ProviderHealth()
                    logger.info("provider_registry: registered openai")
            except Exception as exc:
                logger.warning("provider_registry: failed to register openai: %s", exc)

        # Anthropic
        if settings.anthropic_api_key:
            try:
                from app.llm_gateway.providers.claude import ClaudeProvider
                provider = ClaudeProvider()
                if provider.is_configured():
                    self._providers["anthropic"] = provider
                    self._health["anthropic"] = ProviderHealth()
                    logger.info("provider_registry: registered anthropic")
            except Exception as exc:
                logger.warning("provider_registry: failed to register anthropic: %s", exc)

        # Google Gemini
        if settings.google_api_key:
            try:
                from app.llm_gateway.providers.gemini import GeminiProvider
                provider = GeminiProvider()
                if provider.is_configured():
                    self._providers["google"] = provider
                    self._health["google"] = ProviderHealth()
                    logger.info("provider_registry: registered google")
            except Exception as exc:
                logger.warning("provider_registry: failed to register google: %s", exc)

        if not self._providers:
            logger.error(
                "provider_registry: NO providers registered. "
                "Set at least one of: OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY"
            )
        else:
            logger.info(
                "provider_registry: %d providers available: %s",
                len(self._providers), list(self._providers.keys()),
            )

    # ── Provider access ──────────────────────────────────────────────────

    def get_provider(self, provider_id: str) -> BaseProvider:
        """Get a provider instance by ID. Raises ValueError if not registered."""
        if provider_id not in self._providers:
            raise ValueError(f"Provider '{provider_id}' is not registered/available")
        return self._providers[provider_id]

    def is_provider_available(self, provider_id: str) -> bool:
        """Check if a provider is registered and configured."""
        return provider_id in self._providers

    def list_providers(self) -> list[dict]:
        """List all registered providers with metadata."""
        result = []
        for pid, provider in self._providers.items():
            health = self._health.get(pid, ProviderHealth())
            models = get_model_definitions_for_provider(pid)
            result.append({
                "provider_id": pid,
                "display_name": provider.PROVIDER_DISPLAY_NAME or pid,
                "enabled": True,
                "healthy": health.is_healthy,
                "models_count": len(models),
                "health": health.to_dict(),
            })
        return result

    # ── Health tracking ──────────────────────────────────────────────────

    def record_success(self, model_id: str) -> None:
        """Record a successful call for the model's provider."""
        defn = get_model_definition(model_id)
        provider_id = defn.provider_id if defn else self._infer_provider(model_id)
        if provider_id and provider_id in self._health:
            self._health[provider_id].record_success()
        # Per-model health
        canonical = defn.canonical_id if defn else model_id
        if canonical not in self._model_health:
            self._model_health[canonical] = ProviderHealth()
        self._model_health[canonical].record_success()

    def record_failure(self, model_id: str) -> None:
        """Record a failed call for the model's provider."""
        defn = get_model_definition(model_id)
        provider_id = defn.provider_id if defn else self._infer_provider(model_id)
        if provider_id and provider_id in self._health:
            self._health[provider_id].record_failure()
        # Per-model health
        canonical = defn.canonical_id if defn else model_id
        if canonical not in self._model_health:
            self._model_health[canonical] = ProviderHealth()
        self._model_health[canonical].record_failure()

    def is_model_healthy(self, canonical_id: str) -> bool:
        """Check if a specific model is healthy (not circuit-broken)."""
        mh = self._model_health.get(canonical_id)
        if mh and not mh.is_healthy:
            return mh.check_recovery()
        return True

    def is_provider_healthy(self, provider_id: str) -> bool:
        """Check if a provider is healthy."""
        h = self._health.get(provider_id)
        if h and not h.is_healthy:
            return h.check_recovery()
        return True

    def _infer_provider(self, model_id: str) -> str | None:
        """Best-effort provider inference for models not in catalog."""
        defn = get_model_definition(model_id)
        if defn:
            return defn.provider_id
        return None

    def get_health_status(self) -> dict:
        """Full health status for all providers + models."""
        return {
            "providers": {
                pid: h.to_dict()
                for pid, h in self._health.items()
            },
            "models": {
                mid: mh.to_dict()
                for mid, mh in self._model_health.items()
                if not mh.is_healthy
            },
        }


# ─── Model Router ─────────────────────────────────────────────────────────────

@dataclass
class RoutingDecision:
    """Records the full routing decision for observability."""
    requested_capabilities: list[str]
    routing_mode: str
    preferred_tier: str | None
    preferred_provider: str | None
    preferred_model: str | None
    candidates: list[str]
    selected: str | None
    skipped: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "requested_capabilities": self.requested_capabilities,
            "routing_mode": self.routing_mode,
            "preferred_tier": self.preferred_tier,
            "preferred_provider": self.preferred_provider,
            "preferred_model": self.preferred_model,
            "candidates": self.candidates,
            "selected": self.selected,
            "skipped": self.skipped,
        }


class ModelRouter:
    """
    Capability-based model selection engine.

    Given required capabilities, constraints, and routing mode,
    produces an ordered list of candidate models to try.

    The router does NOT call providers — it only resolves candidates.
    The gateway iterates through candidates and handles retries/failover.
    """

    def __init__(self, registry: ProviderRegistry) -> None:
        self._registry = registry

    def select_models(
        self,
        required_capabilities: set[ModelCapability],
        routing_mode: RoutingMode = RoutingMode.AUTO,
        preferred_provider: str | None = None,
        preferred_model: str | None = None,
        preferred_tier: ModelTier | None = None,
        min_context_window: int = 0,
        min_output_tokens: int = 0,
    ) -> tuple[list[str], RoutingDecision]:
        """
        Resolve candidate models for a request.

        Returns:
            (ordered_model_ids, routing_decision)
            - ordered_model_ids: list of bare model_ids to try, in priority order
            - routing_decision: full observability record
        """
        decision = RoutingDecision(
            requested_capabilities=sorted(c.value for c in required_capabilities),
            routing_mode=routing_mode.value,
            preferred_tier=preferred_tier.value if preferred_tier else None,
            preferred_provider=preferred_provider,
            preferred_model=preferred_model,
            candidates=[],
            selected=None,
        )

        # ── USER_SELECTED mode: return exactly the requested model ────────
        if routing_mode == RoutingMode.USER_SELECTED:
            return self._user_selected(
                preferred_provider, preferred_model, required_capabilities, decision,
            )

        # ── AUTO / CAPABILITY_BASED: filter catalog ──────────────────────
        candidates = list(iter_enabled_models())
        skipped: list[ModelSkipReason] = []

        # 1. Filter by capabilities
        capable = []
        for m in candidates:
            if m.has_capabilities(required_capabilities):
                capable.append(m)
            else:
                missing = required_capabilities - m.capabilities
                skipped.append(ModelSkipReason(
                    m.canonical_id,
                    f"missing capabilities: {sorted(c.value for c in missing)}",
                ))
        candidates = capable

        # 2. Filter by provider availability
        available = []
        for m in candidates:
            if self._registry.is_provider_available(m.provider_id):
                available.append(m)
            else:
                skipped.append(ModelSkipReason(
                    m.canonical_id,
                    f"provider '{m.provider_id}' not available (missing API key or config)",
                ))
        candidates = available

        # 3. Filter by provider + model health
        healthy = []
        for m in candidates:
            if not self._registry.is_provider_healthy(m.provider_id):
                skipped.append(ModelSkipReason(
                    m.canonical_id,
                    f"provider '{m.provider_id}' circuit open",
                ))
                continue
            if not self._registry.is_model_healthy(m.canonical_id):
                skipped.append(ModelSkipReason(
                    m.canonical_id,
                    "model circuit open",
                ))
                continue
            healthy.append(m)
        candidates = healthy

        # 4. Filter by context/output constraints
        fitting = []
        for m in candidates:
            if min_context_window and m.context_window < min_context_window:
                skipped.append(ModelSkipReason(
                    m.canonical_id,
                    f"context_window {m.context_window} < required {min_context_window}",
                ))
                continue
            if min_output_tokens and m.max_output_tokens < min_output_tokens:
                skipped.append(ModelSkipReason(
                    m.canonical_id,
                    f"max_output {m.max_output_tokens} < required {min_output_tokens}",
                ))
                continue
            fitting.append(m)
        candidates = fitting

        # 5. Sort by preference
        candidates = self._sort_candidates(
            candidates, preferred_tier, preferred_provider, preferred_model,
        )

        # Build result
        decision.candidates = [m.canonical_id for m in candidates]
        decision.skipped = [s.to_dict() for s in skipped]
        if candidates:
            decision.selected = candidates[0].canonical_id

        model_ids = [m.model_id for m in candidates]

        if not model_ids:
            logger.warning(
                "model_router: no eligible models found for capabilities=%s",
                sorted(c.value for c in required_capabilities),
            )

        return model_ids, decision

    def _user_selected(
        self,
        preferred_provider: str | None,
        preferred_model: str | None,
        required_capabilities: set[ModelCapability],
        decision: RoutingDecision,
    ) -> tuple[list[str], RoutingDecision]:
        """Handle USER_SELECTED routing mode."""
        if not preferred_model:
            decision.skipped = [{"model": "none", "reason": "no model specified for USER_SELECTED mode"}]
            return [], decision

        defn = get_model_definition(preferred_model)
        if preferred_provider and (defn is None or defn.provider_id != preferred_provider):
            defn = get_model_definition(f"{preferred_provider}/{preferred_model}")

        if defn is None:
            decision.skipped = [{"model": preferred_model, "reason": "model not found in catalog"}]
            return [], decision

        # Validate provider available
        if not self._registry.is_provider_available(defn.provider_id):
            decision.skipped = [{
                "model": defn.canonical_id,
                "reason": f"provider '{defn.provider_id}' not available",
            }]
            return [], decision

        # Warn if capabilities don't fully match (but still allow)
        if not defn.has_capabilities(required_capabilities):
            missing = required_capabilities - defn.capabilities
            logger.warning(
                "model_router: USER_SELECTED model %s is missing capabilities: %s",
                defn.canonical_id, sorted(c.value for c in missing),
            )

        decision.candidates = [defn.canonical_id]
        decision.selected = defn.canonical_id
        return [defn.model_id], decision

    def _sort_candidates(
        self,
        candidates: list[ModelDefinition],
        preferred_tier: ModelTier | None,
        preferred_provider: str | None,
        preferred_model: str | None,
    ) -> list[ModelDefinition]:
        """
        Sort candidates by preference.

        Priority order:
        1. Exact model match (if preferred_model specified)
        2. Preferred provider match
        3. Preferred tier match
        4. Cost (cheaper first within same tier)
        5. Alphabetical (deterministic)
        """
        TIER_ORDER = {ModelTier.FLAGSHIP: 0, ModelTier.STANDARD: 1, ModelTier.FAST: 2}

        def sort_key(m: ModelDefinition) -> tuple:
            # Exact model match → highest priority (0)
            model_match = 0 if (preferred_model and m.model_id == preferred_model) else 1

            # Provider match → second priority
            provider_match = 0 if (preferred_provider and m.provider_id == preferred_provider) else 1

            # Tier match → third priority
            if preferred_tier:
                tier_match = 0 if m.tier == preferred_tier else 1
            else:
                tier_match = 0  # No preference = all equal

            # Tier order (flagship first by default if no preference)
            tier_order = TIER_ORDER.get(m.tier, 99)

            # Cost (total per-1K as a rough proxy)
            cost = m.input_price_per_1k + m.output_price_per_1k

            return (model_match, provider_match, tier_match, tier_order, cost, m.model_id)

        return sorted(candidates, key=sort_key)

    def resolve_provider_for_model(self, model_id: str) -> str | None:
        """
        Look up which provider serves a given model_id.
        Returns provider_id or None.
        """
        defn = get_model_definition(model_id)
        if defn:
            return defn.provider_id
        return None
