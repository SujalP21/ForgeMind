"""Tests for the cost calculator."""

import pytest
from app.llm_gateway.cost_calculator import CostCalculator


class TestCostCalculator:
    def setup_method(self):
        self.calc = CostCalculator()

    def test_known_model_cost(self):
        """Cost for a known model should be > 0."""
        cost = self.calc.calculate("gemini-2.5-pro", prompt_tokens=1000, completion_tokens=500)
        assert cost > 0

    def test_unknown_model_returns_zero(self):
        """Unknown model should return 0.0 cost."""
        cost = self.calc.calculate("unknown-model", prompt_tokens=1000, completion_tokens=500)
        assert cost == 0.0

    def test_zero_tokens(self):
        """Zero tokens should return zero cost."""
        cost = self.calc.calculate("gemini-2.5-pro", prompt_tokens=0, completion_tokens=0)
        assert cost == 0.0
