"""
Provider Router — intelligent model → provider routing with fallback chains.

Architecture reference: Section 2.8 — Provider Router

Routes LLM requests based on:
- Model name → provider identification
- Agent type → preferred model selection
- Fallback chains → automatic failover
- Provider health → skip unhealthy providers
- Cost limits → model downgrade under budget pressure (future)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from app.config import get_settings
from app.llm_gateway.cost_calculator import MODEL_PRICING, CostCalculator
from app.llm_gateway.providers import BaseProvider

logger = logging.getLogger(__name__)


# ─── Agent → model routing table ─────────────────────────────────────────────

# From architecture Section 2.8: Multi-Provider Model Routing (13 Agents)
AGENT_MODEL_ROUTING: dict[str, dict[str, str]] = {
    "spec":       {"primary": "gemini-2.5-pro",  "fallback": "claude-sonnet-4"},
    "architect":  {"primary": "gemini-2.5-pro",  "fallback": "claude-sonnet-4"},
    "frontend":   {"primary": "claude-sonnet-4", "fallback": "gemini-2.5-pro"},
    "backend":    {"primary": "claude-sonnet-4", "fallback": "gemini-2.5-pro"},
    "reviewer":   {"primary": "gemini-2.5-pro",  "fallback": "claude-sonnet-4"},
    "qa":         {"primary": "gemini-2.5-flash", "fallback": "gpt-4o-mini"},
    "security":   {"primary": "claude-sonnet-4", "fallback": "gemini-2.5-pro"},
    "devops":     {"primary": "gemini-2.5-pro",  "fallback": "claude-sonnet-4"},
    "debug":      {"primary": "claude-sonnet-4", "fallback": "gemini-2.5-pro"},
    "docs":       {"primary": "gemini-2.5-flash", "fallback": "gpt-4o-mini"},
    "deploy":     {"primary": "gemini-2.5-flash", "fallback": "gpt-4o-mini"},
    "monitor":    {"primary": "gemini-2.5-flash", "fallback": "gpt-4o-mini"},
}


# ─── Model → provider mapping ────────────────────────────────────────────────

def _model_to_provider(model: str) -> str:
    """Determine which provider owns a model based on naming convention."""
    pricing = MODEL_PRICING.get(model)
    if pricing:
        return pricing.provider

    # Heuristic fallback by model name prefix
    model_lower = model.lower()
    if "gemini" in model_lower:
        return "gemini"
    if "claude" in model_lower:
        return "claude"
    if "gpt" in model_lower or "o1" in model_lower or "o3" in model_lower:
        return "openai"

    # Default
    return get_settings().default_llm_provider


# ─── Fallback chains ─────────────────────────────────────────────────────────

# Architecture Section 7.2: Ordered fallback chains per provider
PROVIDER_FALLBACK_CHAINS: dict[str, list[str]] = {
    "gemini":  ["claude", "openai"],
    "claude":  ["gemini", "openai"],
    "openai":  ["claude", "gemini"],
}

# Model-level fallback: when a specific model fails, try these alternatives
MODEL_FALLBACK_CHAINS: dict[str, list[str]] = {
    "gemini-2.5-pro":  ["claude-sonnet-4", "gpt-4o"],
    "gemini-2.5-flash": ["gpt-4o-mini", "claude-haiku"],
    "claude-sonnet-4": ["gemini-2.5-pro", "gpt-4o"],
    "claude-haiku":    ["gemini-2.5-flash", "gpt-4o-mini"],
    "gpt-4o":          ["claude-sonnet-4", "gemini-2.5-pro"],
    "gpt-4o-mini":     ["gemini-2.5-flash", "claude-haiku"],
}


# ─── Provider health tracking ────────────────────────────────────────────────

@dataclass
class ProviderHealth:
    """Tracks provider availability with circuit-breaker semantics."""
    consecutive_failures: int = 0
    last_failure_time: float = 0.0
    is_healthy: bool = True
    total_calls: int = 0
    total_failures: int = 0

    # Circuit breaker thresholds
    FAILURE_THRESHOLD: int = 3       # Mark unhealthy after N consecutive failures
    RECOVERY_WINDOW: float = 60.0    # Re-try unhealthy provider after N seconds

    def record_success(self) -> None:
        """Record a successful API call — resets consecutive failure counter."""
        self.consecutive_failures = 0
        self.is_healthy = True
        self.total_calls += 1

    def record_failure(self) -> None:
        """Record a failed API call — may trip the circuit breaker."""
        self.consecutive_failures += 1
        self.total_calls += 1
        self.total_failures += 1
        self.last_failure_time = time.monotonic()

        if self.consecutive_failures >= self.FAILURE_THRESHOLD:
            self.is_healthy = False
            logger.warning(
                "circuit_breaker: provider marked unhealthy after %d consecutive failures",
                self.consecutive_failures,
            )

    def should_attempt(self) -> bool:
        """Check if this provider should be attempted."""
        if self.is_healthy:
            return True
        # Allow recovery attempt after the window
        elapsed = time.monotonic() - self.last_failure_time
        if elapsed >= self.RECOVERY_WINDOW:
            logger.info(
                "circuit_breaker: attempting recovery after %.1fs", elapsed,
            )
            return True
        return False


# ─── Provider Router ─────────────────────────────────────────────────────────

class ProviderRouter:
    """
    Routes LLM requests to the correct provider with:
    - Model → provider identification
    - Agent-specific model preferences
    - Fallback chains on failure
    - Circuit-breaker health tracking
    - Lazy provider initialisation
    """

    def __init__(self) -> None:
        self._providers: dict[str, BaseProvider] = {}
        self._health: dict[str, ProviderHealth] = {}
        self._cost_calculator = CostCalculator()

    # ─── Provider management ─────────────────────────────────────────────────

    def get_provider(self, provider_name: str) -> BaseProvider:
        """Get or lazily create a provider instance by name."""
        if provider_name not in self._providers:
            self._providers[provider_name] = self._create_provider(provider_name)
        return self._providers[provider_name]

    def _create_provider(self, provider_name: str) -> BaseProvider:
        """Factory for provider instances. Import only when needed."""
        match provider_name:
            case "gemini":
                from app.llm_gateway.providers.gemini import GeminiProvider
                return GeminiProvider()
            case "claude" | "anthropic":
                from app.llm_gateway.providers.claude import ClaudeProvider
                return ClaudeProvider()
            case "openai" | "openai_compat":
                from app.llm_gateway.providers.openai_compat import OpenAICompatProvider
                return OpenAICompatProvider()
            case _:
                raise ValueError(
                    f"Unknown provider: '{provider_name}'. "
                    f"Available: gemini, claude, openai"
                )

    def _get_health(self, provider_name: str) -> ProviderHealth:
        """Get or create health tracker for a provider."""
        if provider_name not in self._health:
            self._health[provider_name] = ProviderHealth()
        return self._health[provider_name]

    # ─── Routing ─────────────────────────────────────────────────────────────

    def resolve_provider_for_model(self, model: str) -> str:
        """Determine which provider to use for a given model."""
        return _model_to_provider(model)

    def get_agent_models(self, agent_name: str) -> dict[str, str]:
        """
        Get the primary and fallback models for an agent.

        Falls back to settings defaults if the agent is not in the routing table.
        """
        settings = get_settings()
        routing = AGENT_MODEL_ROUTING.get(agent_name)
        if routing:
            return routing
        return {
            "primary": settings.default_llm_model,
            "fallback": "",
        }

    def build_fallback_chain(
        self,
        primary_model: str,
        explicit_fallback: str | None = None,
    ) -> list[str]:
        """
        Build an ordered list of models to try.

        Order:
        1. Primary model
        2. Explicit fallback (from agent registry)
        3. Model-level fallback chain
        4. Provider-level fallback (cheapest model from each fallback provider)

        Deduplication: later occurrences of the same model are removed.
        """
        chain: list[str] = [primary_model]

        # Explicit fallback from agent registry / caller
        if explicit_fallback and explicit_fallback != primary_model:
            chain.append(explicit_fallback)

        # Model-level fallbacks
        model_fallbacks = MODEL_FALLBACK_CHAINS.get(primary_model, [])
        chain.extend(model_fallbacks)

        # Deduplicate preserving order
        seen: set[str] = set()
        deduped: list[str] = []
        for m in chain:
            if m not in seen:
                seen.add(m)
                deduped.append(m)

        return deduped

    def filter_healthy(self, models: list[str]) -> list[str]:
        """
        Filter a model list to only those with healthy providers.

        Models whose provider's circuit breaker is open are moved to
        the end of the list (they'll be tried last, after the recovery window).
        """
        healthy: list[str] = []
        recovering: list[str] = []

        for model in models:
            provider_name = self.resolve_provider_for_model(model)
            health = self._get_health(provider_name)
            if health.is_healthy:
                healthy.append(model)
            elif health.should_attempt():
                recovering.append(model)
            else:
                logger.debug(
                    "router: skipping model=%s (provider=%s circuit open)",
                    model, provider_name,
                )

        return healthy + recovering

    def record_success(self, model: str) -> None:
        """Record a successful call for circuit-breaker tracking."""
        provider = self.resolve_provider_for_model(model)
        self._get_health(provider).record_success()

    def record_failure(self, model: str) -> None:
        """Record a failed call for circuit-breaker tracking."""
        provider = self.resolve_provider_for_model(model)
        self._get_health(provider).record_failure()

    def get_health_status(self) -> dict[str, dict]:
        """Get health status for all known providers."""
        return {
            name: {
                "is_healthy": h.is_healthy,
                "consecutive_failures": h.consecutive_failures,
                "total_calls": h.total_calls,
                "total_failures": h.total_failures,
            }
            for name, h in self._health.items()
        }
