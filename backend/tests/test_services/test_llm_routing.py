"""
Tests for the capability-based LLM routing engine.

Tests cover:
- Capability matching (CHAT, STRUCTURED_OUTPUT, EMBEDDINGS, etc.)
- Routing modes (AUTO, USER_SELECTED, CAPABILITY_BASED)
- Provider unavailability (missing key → skip)
- Model unavailability (circuit open → skip)
- Fallback across providers
- Cost calculation from catalog
- Context window validation
- Single provider available
- No provider available → error
- Embedding routing separate from chat
- Unknown model handling
- Tier-based selection
- Routing decision observability
"""

import pytest
from unittest.mock import MagicMock, patch

from app.llm_gateway.capabilities import ModelCapability, ModelTier, RoutingMode
from app.llm_gateway.model_registry import (
    ModelDefinition,
    MODEL_CATALOG,
    get_model_definition,
    get_model_definitions_for_provider,
    get_models_with_capability,
    get_model_output_limit,
    clamp_max_tokens,
    validate_context_budget,
    get_all_providers,
)
from app.llm_gateway.cost_calculator import CostCalculator
from app.llm_gateway.router import (
    ProviderHealth,
    ProviderRegistry,
    ModelRouter,
    RoutingDecision,
)


# ═════════════════════════════════════════════════════════════════════════════
# Model Catalog Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestModelCatalog:
    """Tests for the model catalog (model_registry.py)."""

    def test_catalog_not_empty(self):
        """Catalog must have models registered."""
        assert len(MODEL_CATALOG) > 0

    def test_canonical_id_lookup(self):
        """Look up model by canonical ID."""
        defn = get_model_definition("openai/gpt-4o")
        assert defn is not None
        assert defn.model_id == "gpt-4o"
        assert defn.provider_id == "openai"

    def test_bare_model_id_lookup(self):
        """Look up model by bare model_id (backward compat)."""
        defn = get_model_definition("gpt-4o")
        assert defn is not None
        assert defn.provider_id == "openai"

    def test_unknown_model_returns_none(self):
        """Unknown model returns None, not error."""
        defn = get_model_definition("nonexistent-model-xyz")
        assert defn is None

    def test_models_have_required_fields(self):
        """Every model must have required metadata."""
        for canonical_id, defn in MODEL_CATALOG.items():
            assert defn.model_id, f"{canonical_id} missing model_id"
            assert defn.provider_id, f"{canonical_id} missing provider_id"
            assert defn.display_name, f"{canonical_id} missing display_name"
            assert len(defn.capabilities) > 0, f"{canonical_id} has no capabilities"
            assert defn.context_window > 0, f"{canonical_id} has invalid context_window"
            assert defn.canonical_id == canonical_id

    def test_chat_models_have_output_tokens(self):
        """Chat models must have max_output_tokens > 0."""
        for defn in MODEL_CATALOG.values():
            if ModelCapability.CHAT in defn.capabilities:
                assert defn.max_output_tokens > 0, (
                    f"{defn.canonical_id} is a chat model but has max_output_tokens=0"
                )

    def test_embedding_models_not_chat(self):
        """Embedding-only models should not also be chat models."""
        for defn in MODEL_CATALOG.values():
            if ModelCapability.EMBEDDINGS in defn.capabilities:
                if len(defn.capabilities) == 1:
                    assert ModelCapability.CHAT not in defn.capabilities

    def test_get_models_for_provider(self):
        """Can get all models for a specific provider."""
        openai_models = get_model_definitions_for_provider("openai")
        assert len(openai_models) > 0
        for m in openai_models:
            assert m.provider_id == "openai"

    def test_get_models_with_capability(self):
        """Can filter models by capability."""
        chat_models = get_models_with_capability(ModelCapability.CHAT)
        assert len(chat_models) > 0
        for m in chat_models:
            assert ModelCapability.CHAT in m.capabilities

    def test_get_all_providers(self):
        """Returns all unique provider IDs."""
        providers = get_all_providers()
        assert "openai" in providers
        assert "google" in providers
        assert "anthropic" in providers

    def test_model_has_capabilities(self):
        """ModelDefinition.has_capabilities() checks subset."""
        defn = get_model_definition("gpt-4o")
        assert defn.has_capabilities({ModelCapability.CHAT})
        assert defn.has_capabilities({ModelCapability.CHAT, ModelCapability.STRUCTURED_OUTPUT})
        assert not defn.has_capabilities({ModelCapability.EMBEDDINGS})

    def test_model_to_dict(self):
        """ModelDefinition.to_dict() serializes correctly."""
        defn = get_model_definition("gpt-4o")
        d = defn.to_dict()
        assert d["canonical_id"] == "openai/gpt-4o"
        assert d["provider_id"] == "openai"
        assert "chat" in d["capabilities"]
        assert isinstance(d["context_window"], int)


# ═════════════════════════════════════════════════════════════════════════════
# Token Budget Tests (backward compat)
# ═════════════════════════════════════════════════════════════════════════════

class TestTokenBudget:
    """Tests for clamp_max_tokens and validate_context_budget."""

    def test_clamp_within_limit(self):
        """Requesting tokens within limit → no clamping."""
        clamped = clamp_max_tokens(4096, "gpt-4o")
        assert clamped == 4096

    def test_clamp_exceeds_limit(self):
        """Requesting tokens above limit → clamped."""
        defn = get_model_definition("gpt-4o")
        clamped = clamp_max_tokens(999_999, "gpt-4o")
        assert clamped == defn.max_output_tokens

    def test_clamp_unknown_model(self):
        """Unknown model → returns requested unchanged."""
        clamped = clamp_max_tokens(8192, "nonexistent-model")
        assert clamped == 8192

    def test_get_model_output_limit(self):
        """Output limit is correct for known models."""
        limit = get_model_output_limit("gpt-4o")
        assert limit is not None
        assert limit > 0

    def test_get_model_output_limit_unknown(self):
        """Unknown model returns None."""
        assert get_model_output_limit("unknown-model") is None

    def test_validate_context_budget_ok(self):
        """Context budget within limits."""
        valid, msg = validate_context_budget("gpt-4o", 1000, 1000)
        assert valid is True
        assert msg == "ok"

    def test_validate_context_budget_exceeded(self):
        """Context budget exceeded."""
        valid, msg = validate_context_budget("gpt-4o", 200_000, 200_000)
        assert valid is False
        assert "exceeded" in msg

    def test_validate_context_budget_unknown(self):
        """Unknown model → fails open."""
        valid, msg = validate_context_budget("unknown-model", 1000, 1000)
        assert valid is True


# ═════════════════════════════════════════════════════════════════════════════
# Cost Calculator Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestCostCalculator:
    """Tests for the cost calculator."""

    def test_calculate_known_model(self):
        """Cost calculation for known model."""
        calc = CostCalculator()
        cost = calc.calculate("gpt-4o", 1000, 500)
        assert cost > 0

    def test_calculate_unknown_model(self):
        """Unknown model returns 0.0 cost."""
        calc = CostCalculator()
        cost = calc.calculate("nonexistent-model", 1000, 500)
        assert cost == 0.0

    def test_estimate_cost(self):
        """Cost estimation returns a value."""
        calc = CostCalculator()
        cost = calc.estimate_cost("gpt-4o", 1000, 500)
        assert cost is not None
        assert cost > 0

    def test_estimate_cost_unknown(self):
        """Unknown model returns None."""
        calc = CostCalculator()
        cost = calc.estimate_cost("nonexistent-model", 1000, 500)
        assert cost is None

    def test_get_pricing(self):
        """Pricing metadata returns correct structure."""
        calc = CostCalculator()
        pricing = calc.get_pricing("gpt-4o")
        assert pricing is not None
        assert "input_price_per_1k" in pricing
        assert "output_price_per_1k" in pricing


# ═════════════════════════════════════════════════════════════════════════════
# Provider Health Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestProviderHealth:
    """Tests for circuit breaker health tracking."""

    def test_initial_state_healthy(self):
        """New health tracker starts healthy."""
        h = ProviderHealth()
        assert h.is_healthy is True
        assert h.consecutive_failures == 0

    def test_success_resets_failures(self):
        """Success resets failure count."""
        h = ProviderHealth()
        h.record_failure()
        h.record_failure()
        h.record_success()
        assert h.consecutive_failures == 0
        assert h.is_healthy is True

    def test_circuit_opens_after_threshold(self):
        """Circuit opens after FAILURE_THRESHOLD consecutive failures."""
        h = ProviderHealth()
        for _ in range(h.FAILURE_THRESHOLD):
            h.record_failure()
        assert h.is_healthy is False

    def test_recovery_check(self):
        """Recovery is attempted after RECOVERY_TIMEOUT."""
        h = ProviderHealth()
        for _ in range(h.FAILURE_THRESHOLD):
            h.record_failure()
        assert h.is_healthy is False
        # Simulate time passage
        h.last_failure_time -= h.RECOVERY_TIMEOUT + 1
        assert h.check_recovery() is True


# ═════════════════════════════════════════════════════════════════════════════
# Model Router Tests (with mock registry)
# ═════════════════════════════════════════════════════════════════════════════

class TestModelRouter:
    """Tests for the ModelRouter."""

    def _mock_registry(self, available_providers: list[str] | None = None):
        """Create a mock registry with specified available providers."""
        if available_providers is None:
            available_providers = ["openai", "google", "anthropic"]
        registry = MagicMock(spec=ProviderRegistry)
        registry.is_provider_available.side_effect = lambda p: p in available_providers
        registry.is_provider_healthy.return_value = True
        registry.is_model_healthy.return_value = True
        return registry

    def test_auto_routing_returns_candidates(self):
        """AUTO routing returns at least one candidate."""
        registry = self._mock_registry()
        router = ModelRouter(registry)
        candidates, decision = router.select_models(
            required_capabilities={ModelCapability.CHAT},
        )
        assert len(candidates) > 0
        assert decision.selected is not None

    def test_auto_routing_excludes_unavailable_providers(self):
        """Models from unavailable providers are excluded."""
        registry = self._mock_registry(available_providers=["openai"])
        router = ModelRouter(registry)
        candidates, decision = router.select_models(
            required_capabilities={ModelCapability.CHAT},
        )
        # All candidates should be OpenAI models
        for model_id in candidates:
            defn = get_model_definition(model_id)
            assert defn.provider_id == "openai", (
                f"Model {model_id} is from {defn.provider_id}, expected openai"
            )

    def test_embedding_routing_separate(self):
        """EMBEDDINGS capability routes to embedding models only."""
        registry = self._mock_registry()
        router = ModelRouter(registry)
        candidates, decision = router.select_models(
            required_capabilities={ModelCapability.EMBEDDINGS},
        )
        for model_id in candidates:
            defn = get_model_definition(model_id)
            assert ModelCapability.EMBEDDINGS in defn.capabilities

    def test_no_providers_returns_empty(self):
        """No available providers → empty candidates."""
        registry = self._mock_registry(available_providers=[])
        router = ModelRouter(registry)
        candidates, decision = router.select_models(
            required_capabilities={ModelCapability.CHAT},
        )
        assert len(candidates) == 0
        assert decision.selected is None

    def test_user_selected_returns_exact_model(self):
        """USER_SELECTED returns exactly the requested model."""
        registry = self._mock_registry()
        router = ModelRouter(registry)
        candidates, decision = router.select_models(
            required_capabilities={ModelCapability.CHAT},
            routing_mode=RoutingMode.USER_SELECTED,
            preferred_model="gpt-4o",
        )
        assert candidates == ["gpt-4o"]

    def test_user_selected_unavailable_provider(self):
        """USER_SELECTED with unavailable provider → empty."""
        registry = self._mock_registry(available_providers=["google"])
        router = ModelRouter(registry)
        candidates, decision = router.select_models(
            required_capabilities={ModelCapability.CHAT},
            routing_mode=RoutingMode.USER_SELECTED,
            preferred_model="gpt-4o",
        )
        assert len(candidates) == 0

    def test_user_selected_unknown_model(self):
        """USER_SELECTED with unknown model → empty."""
        registry = self._mock_registry()
        router = ModelRouter(registry)
        candidates, decision = router.select_models(
            required_capabilities={ModelCapability.CHAT},
            routing_mode=RoutingMode.USER_SELECTED,
            preferred_model="nonexistent-model",
        )
        assert len(candidates) == 0

    def test_tier_preference_sort(self):
        """Preferred tier models are sorted first."""
        registry = self._mock_registry()
        router = ModelRouter(registry)
        candidates_fast, _ = router.select_models(
            required_capabilities={ModelCapability.CHAT},
            preferred_tier=ModelTier.FAST,
        )
        # First candidate should be from FAST tier
        if candidates_fast:
            defn = get_model_definition(candidates_fast[0])
            assert defn.tier == ModelTier.FAST

    def test_provider_preference_sort(self):
        """Preferred provider models are sorted first."""
        registry = self._mock_registry()
        router = ModelRouter(registry)
        candidates, _ = router.select_models(
            required_capabilities={ModelCapability.CHAT},
            preferred_provider="anthropic",
        )
        if candidates:
            defn = get_model_definition(candidates[0])
            assert defn.provider_id == "anthropic"

    def test_unhealthy_provider_excluded(self):
        """Unhealthy provider's models are excluded."""
        registry = self._mock_registry()
        registry.is_provider_healthy.side_effect = lambda p: p != "openai"
        router = ModelRouter(registry)
        candidates, decision = router.select_models(
            required_capabilities={ModelCapability.CHAT},
        )
        for model_id in candidates:
            defn = get_model_definition(model_id)
            assert defn.provider_id != "openai"

    def test_unhealthy_model_excluded(self):
        """Circuit-broken model is excluded."""
        registry = self._mock_registry()
        registry.is_model_healthy.side_effect = (
            lambda mid: "gpt-4o" not in mid
        )
        router = ModelRouter(registry)
        candidates, decision = router.select_models(
            required_capabilities={ModelCapability.CHAT},
        )
        for model_id in candidates:
            assert "gpt-4o" not in model_id or model_id == "gpt-4o-mini"

    def test_routing_decision_observability(self):
        """RoutingDecision captures full observability data."""
        registry = self._mock_registry()
        router = ModelRouter(registry)
        candidates, decision = router.select_models(
            required_capabilities={ModelCapability.CHAT},
        )
        d = decision.to_dict()
        assert "requested_capabilities" in d
        assert "routing_mode" in d
        assert "candidates" in d
        assert "selected" in d
        assert "skipped" in d
        assert d["routing_mode"] == "auto"
        assert "chat" in d["requested_capabilities"]

    def test_min_output_tokens_filter(self):
        """Models below min_output_tokens are excluded."""
        registry = self._mock_registry()
        router = ModelRouter(registry)
        candidates, decision = router.select_models(
            required_capabilities={ModelCapability.CHAT},
            min_output_tokens=50_000,
        )
        for model_id in candidates:
            defn = get_model_definition(model_id)
            assert defn.max_output_tokens >= 50_000

    def test_resolve_provider_for_model(self):
        """Can resolve provider for a known model."""
        registry = self._mock_registry()
        router = ModelRouter(registry)
        provider = router.resolve_provider_for_model("gpt-4o")
        assert provider == "openai"

    def test_resolve_provider_unknown_model(self):
        """Unknown model returns None."""
        registry = self._mock_registry()
        router = ModelRouter(registry)
        provider = router.resolve_provider_for_model("nonexistent")
        assert provider is None


# ═════════════════════════════════════════════════════════════════════════════
# Capability Enum Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestCapabilities:
    """Tests for capability enums."""

    def test_model_capability_values(self):
        """ModelCapability has expected values."""
        assert ModelCapability.CHAT.value == "chat"
        assert ModelCapability.STRUCTURED_OUTPUT.value == "structured_output"
        assert ModelCapability.EMBEDDINGS.value == "embeddings"
        assert ModelCapability.STREAMING.value == "streaming"

    def test_model_capability_from_string(self):
        """Can create ModelCapability from string."""
        cap = ModelCapability("chat")
        assert cap == ModelCapability.CHAT

    def test_routing_mode_values(self):
        """RoutingMode has expected values."""
        assert RoutingMode.AUTO.value == "auto"
        assert RoutingMode.USER_SELECTED.value == "user_selected"

    def test_model_tier_values(self):
        """ModelTier has expected values."""
        assert ModelTier.FLAGSHIP.value == "flagship"
        assert ModelTier.FAST.value == "fast"

    def test_future_capabilities_exist(self):
        """Future capabilities are defined but not routed yet."""
        assert hasattr(ModelCapability, "VISION")
        assert hasattr(ModelCapability, "REASONING")
        assert hasattr(ModelCapability, "IMAGE_GENERATION")
        assert hasattr(ModelCapability, "AUDIO_INPUT")
        assert hasattr(ModelCapability, "TOOL_CALLING")
