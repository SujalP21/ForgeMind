"""
Cost calculator — per-model pricing for token usage tracking.

Architecture reference: Section 12 — Cost Accounting

Provides:
- Per-model pricing lookup (USD per 1K tokens)
- Single-call cost calculation
- Batch cost aggregation
- Provider identification from model name
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal

logger = logging.getLogger(__name__)


# ─── Model pricing table (USD per 1K tokens) ─────────────────────────────────

# Kept as a module-level dict for easy updating without code changes.
# Prices as of 2025-Q4. Update quarterly or use DB-stored pricing.

@dataclass(frozen=True)
class ModelPricing:
    """Pricing for a single model."""
    input_per_1k: float     # USD per 1K input tokens
    output_per_1k: float    # USD per 1K output tokens
    provider: str            # Provider name
    context_window: int = 0  # Max context window (tokens)


MODEL_PRICING: dict[str, ModelPricing] = {
    # ── Gemini ────────────────────────────────────────────────────────────────
    "gemini-2.5-pro": ModelPricing(
        input_per_1k=0.00125, output_per_1k=0.01,
        provider="gemini", context_window=1_048_576,
    ),
    "gemini-2.5-flash": ModelPricing(
        input_per_1k=0.00015, output_per_1k=0.0006,
        provider="gemini", context_window=1_048_576,
    ),
    "gemini-2.0-flash": ModelPricing(
        input_per_1k=0.0001, output_per_1k=0.0004,
        provider="gemini", context_window=1_048_576,
    ),
    "gemini-1.5-pro": ModelPricing(
        input_per_1k=0.00125, output_per_1k=0.005,
        provider="gemini", context_window=2_097_152,
    ),
    "gemini-1.5-flash": ModelPricing(
        input_per_1k=0.000075, output_per_1k=0.0003,
        provider="gemini", context_window=1_048_576,
    ),

    # ── Anthropic (Claude) ────────────────────────────────────────────────────
    "claude-sonnet-4": ModelPricing(
        input_per_1k=0.003, output_per_1k=0.015,
        provider="claude", context_window=200_000,
    ),
    "claude-opus-4": ModelPricing(
        input_per_1k=0.015, output_per_1k=0.075,
        provider="claude", context_window=200_000,
    ),
    "claude-haiku": ModelPricing(
        input_per_1k=0.0008, output_per_1k=0.004,
        provider="claude", context_window=200_000,
    ),
    "claude-3.5-sonnet": ModelPricing(
        input_per_1k=0.003, output_per_1k=0.015,
        provider="claude", context_window=200_000,
    ),

    # ── OpenAI ────────────────────────────────────────────────────────────────
    "gpt-4o": ModelPricing(
        input_per_1k=0.0025, output_per_1k=0.01,
        provider="openai", context_window=128_000,
    ),
    "gpt-4o-mini": ModelPricing(
        input_per_1k=0.00015, output_per_1k=0.0006,
        provider="openai", context_window=128_000,
    ),
    "gpt-4-turbo": ModelPricing(
        input_per_1k=0.01, output_per_1k=0.03,
        provider="openai", context_window=128_000,
    ),

    # ── Embeddings ────────────────────────────────────────────────────────────
    "text-embedding-3-small": ModelPricing(
        input_per_1k=0.00002, output_per_1k=0.0,
        provider="openai", context_window=8_191,
    ),
    "text-embedding-3-large": ModelPricing(
        input_per_1k=0.00013, output_per_1k=0.0,
        provider="openai", context_window=8_191,
    ),
    "text-embedding-004": ModelPricing(
        input_per_1k=0.000025, output_per_1k=0.0,
        provider="gemini", context_window=2_048,
    ),
}


class CostCalculator:
    """
    Calculates LLM usage costs based on token counts and model pricing.

    Thread-safe — uses only immutable data structures.
    """

    def calculate(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        """
        Calculate cost in USD for a single LLM call.

        Returns 0.0 if model pricing is unknown (e.g., local models).
        """
        pricing = MODEL_PRICING.get(model)
        if not pricing:
            logger.debug(
                "cost_calculator: no pricing for model '%s' — returning 0.0", model,
            )
            return 0.0

        input_cost = (prompt_tokens / 1000) * pricing.input_per_1k
        output_cost = (completion_tokens / 1000) * pricing.output_per_1k
        return round(input_cost + output_cost, 8)

    def calculate_decimal(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> Decimal:
        """Calculate cost as Decimal (for database storage)."""
        return Decimal(str(self.calculate(model, prompt_tokens, completion_tokens)))

    def calculate_batch(
        self,
        calls: list[dict],
    ) -> float:
        """
        Calculate total cost for a batch of LLM calls.

        Each dict must contain: model, prompt_tokens, completion_tokens.
        """
        return sum(
            self.calculate(
                call.get("model", ""),
                call.get("prompt_tokens", 0),
                call.get("completion_tokens", 0),
            )
            for call in calls
        )

    def get_provider_for_model(self, model: str) -> str | None:
        """Look up which provider owns a model."""
        pricing = MODEL_PRICING.get(model)
        return pricing.provider if pricing else None

    def get_context_window(self, model: str) -> int:
        """Get the context window size for a model."""
        pricing = MODEL_PRICING.get(model)
        return pricing.context_window if pricing else 0

    def get_model_pricing(self, model: str) -> ModelPricing | None:
        """Get full pricing info for a model."""
        return MODEL_PRICING.get(model)

    def list_models(self, provider: str | None = None) -> list[str]:
        """List all known models, optionally filtered by provider."""
        if provider:
            return [
                name for name, p in MODEL_PRICING.items()
                if p.provider == provider
            ]
        return list(MODEL_PRICING.keys())

    def estimate_cost(
        self,
        model: str,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
    ) -> dict:
        """
        Pre-execution cost estimate — useful for budgeting and cost limits.

        Returns: {estimated_cost_usd, input_cost, output_cost, model, provider}
        """
        pricing = MODEL_PRICING.get(model)
        if not pricing:
            return {
                "estimated_cost_usd": 0.0,
                "input_cost": 0.0,
                "output_cost": 0.0,
                "model": model,
                "provider": "unknown",
            }

        input_cost = (estimated_input_tokens / 1000) * pricing.input_per_1k
        output_cost = (estimated_output_tokens / 1000) * pricing.output_per_1k

        return {
            "estimated_cost_usd": round(input_cost + output_cost, 8),
            "input_cost": round(input_cost, 8),
            "output_cost": round(output_cost, 8),
            "model": model,
            "provider": pricing.provider,
        }
