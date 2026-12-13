"""
Cost Calculator — computes LLM usage costs from the model catalog.

Pricing metadata lives in the MODEL_CATALOG (model_registry.py).
This module simply calculates:

    cost = (input_tokens / 1000) * input_price_per_1k
         + (output_tokens / 1000) * output_price_per_1k

Unknown models return 0.0 cost with a warning — no crash.
"""

from __future__ import annotations

import logging

from app.llm_gateway.model_registry import get_model_definition

logger = logging.getLogger(__name__)


class CostCalculator:
    """
    Calculates LLM usage costs from model catalog pricing metadata.

    Thread-safe and stateless — all pricing comes from the catalog.
    """

    def calculate(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """
        Calculate the cost of an LLM call.

        Args:
            model: Model ID (canonical "openai/gpt-4o" or bare "gpt-4o").
            input_tokens: Number of prompt tokens.
            output_tokens: Number of completion tokens.

        Returns:
            Cost in USD.  Returns 0.0 for unknown models.
        """
        defn = get_model_definition(model)
        if defn is None:
            logger.warning(
                "cost_calculator: unknown model '%s' — cannot calculate cost "
                "(input=%d, output=%d). Add this model to MODEL_CATALOG.",
                model, input_tokens, output_tokens,
            )
            return 0.0

        input_cost = (input_tokens / 1000) * defn.input_price_per_1k
        output_cost = (output_tokens / 1000) * defn.output_price_per_1k
        total = input_cost + output_cost

        return round(total, 8)

    def estimate_cost(
        self,
        model: str,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
    ) -> float | None:
        """
        Estimate the cost before making a call.
        Returns None for unknown models.
        """
        defn = get_model_definition(model)
        if defn is None:
            return None

        input_cost = (estimated_input_tokens / 1000) * defn.input_price_per_1k
        output_cost = (estimated_output_tokens / 1000) * defn.output_price_per_1k
        return round(input_cost + output_cost, 8)

    def get_pricing(self, model: str) -> dict | None:
        """
        Get pricing metadata for a model.
        Returns None for unknown models.
        """
        defn = get_model_definition(model)
        if defn is None:
            return None

        return {
            "model": defn.canonical_id,
            "input_price_per_1k": defn.input_price_per_1k,
            "output_price_per_1k": defn.output_price_per_1k,
            "tier": defn.tier.value,
        }
