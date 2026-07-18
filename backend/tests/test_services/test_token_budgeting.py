"""
Tests for LLM Gateway token budgeting system.

Verifies:
1. Token clamping per model (clamp_max_tokens)
2. Context-window validation (validate_context_budget)
3. Unknown model handling (warning, not silent default)
4. Gateway applies clamping before provider calls
5. 400 Bad Request treated as non-retryable
6. Structured logging output
"""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.llm_gateway.model_registry import (
    MODEL_REGISTRY,
    ModelCapabilities,
    clamp_max_tokens,
    get_model_capabilities,
    get_model_output_limit,
    validate_context_budget,
)


# ─── clamp_max_tokens ────────────────────────────────────────────────────────


class TestClampMaxTokens:
    """Tests for the clamp_max_tokens function."""

    def test_gpt4o_clamped_to_16384(self):
        """GPT-4o has a 16,384 completion token limit. 32768 must be clamped."""
        result = clamp_max_tokens(32768, "gpt-4o")
        assert result == 16_384

    def test_gpt4o_mini_clamped_to_16384(self):
        """GPT-4o-mini also has a 16,384 limit."""
        result = clamp_max_tokens(32768, "gpt-4o-mini")
        assert result == 16_384

    def test_gpt4_turbo_clamped_to_4096(self):
        """GPT-4-turbo has a strict 4,096 output limit."""
        result = clamp_max_tokens(8192, "gpt-4-turbo")
        assert result == 4_096

    def test_gemini_25_pro_within_limit(self):
        """Gemini 2.5 Pro supports 65,536 output — 32768 should pass through."""
        result = clamp_max_tokens(32768, "gemini-2.5-pro")
        assert result == 32768

    def test_gemini_25_flash_within_limit(self):
        """Gemini 2.5 Flash also supports 65,536 output."""
        result = clamp_max_tokens(32768, "gemini-2.5-flash")
        assert result == 32768

    def test_claude_sonnet_clamped_to_16000(self):
        """Claude Sonnet 4 has a 16,000 output limit."""
        result = clamp_max_tokens(32768, "claude-sonnet-4")
        assert result == 16_000

    def test_claude_haiku_clamped_to_8192(self):
        """Claude Haiku has an 8,192 output limit."""
        result = clamp_max_tokens(16000, "claude-haiku")
        assert result == 8_192

    def test_request_below_limit_unchanged(self):
        """Requests below the model limit should pass through unchanged."""
        result = clamp_max_tokens(4096, "gpt-4o")
        assert result == 4096

    def test_request_at_limit_unchanged(self):
        """Requests exactly at the model limit should pass through."""
        result = clamp_max_tokens(16384, "gpt-4o")
        assert result == 16_384

    def test_unknown_model_returns_requested(self):
        """Unknown models should return the requested value unchanged."""
        result = clamp_max_tokens(32768, "some-unknown-model-v9")
        assert result == 32768

    def test_unknown_model_logs_warning(self, caplog):
        """Unknown models should emit a warning log."""
        with caplog.at_level(logging.WARNING, logger="app.llm_gateway.model_registry"):
            clamp_max_tokens(32768, "totally-unknown-model")
        assert "unknown model" in caplog.text.lower()
        assert "totally-unknown-model" in caplog.text

    def test_embedding_model_not_clamped(self):
        """Embedding models have max_output_tokens=0 — should pass through."""
        result = clamp_max_tokens(8192, "text-embedding-3-small")
        assert result == 8192

    def test_clamped_value_logged(self, caplog):
        """When clamping occurs, an info log should be emitted."""
        with caplog.at_level(logging.INFO, logger="app.llm_gateway.model_registry"):
            clamp_max_tokens(32768, "gpt-4o")
        assert "clamped" in caplog.text.lower()
        assert "32768" in caplog.text
        assert "16384" in caplog.text


# ─── get_model_output_limit ──────────────────────────────────────────────────


class TestGetModelOutputLimit:
    """Tests for get_model_output_limit."""

    def test_known_model(self):
        assert get_model_output_limit("gpt-4o") == 16_384

    def test_unknown_model_returns_none(self):
        """Unknown models return None — callers decide how to handle."""
        assert get_model_output_limit("mystery-model") is None

    def test_embedding_model_returns_zero(self):
        assert get_model_output_limit("text-embedding-3-small") == 0


# ─── get_model_capabilities ──────────────────────────────────────────────────


class TestGetModelCapabilities:
    """Tests for get_model_capabilities."""

    def test_returns_full_capabilities(self):
        caps = get_model_capabilities("gpt-4o")
        assert caps is not None
        assert caps.max_output_tokens == 16_384
        assert caps.context_window == 128_000
        assert caps.provider == "openai"
        assert caps.supports_chat is True
        assert caps.supports_json_mode is True

    def test_unknown_returns_none(self):
        assert get_model_capabilities("nonexistent") is None

    def test_capabilities_set(self):
        """The capabilities property should return correct set."""
        caps = get_model_capabilities("gemini-2.5-pro")
        assert caps is not None
        cap_set = caps.capabilities
        assert "chat" in cap_set
        assert "json_mode" in cap_set
        assert "streaming" in cap_set
        assert "vision" in cap_set
        assert "embeddings" not in cap_set


# ─── validate_context_budget ─────────────────────────────────────────────────


class TestValidateContextBudget:
    """Tests for context-window validation."""

    def test_within_budget(self):
        is_valid, msg = validate_context_budget("gpt-4o", 50_000, 16_384)
        assert is_valid is True

    def test_exceeds_budget(self):
        """Input + output exceeding context window should fail."""
        is_valid, msg = validate_context_budget("gpt-4o", 120_000, 16_384)
        assert is_valid is False
        assert "exceeded" in msg.lower()

    def test_exactly_at_budget(self):
        """Exactly at the limit should pass."""
        is_valid, msg = validate_context_budget("gpt-4o", 111_616, 16_384)
        assert is_valid is True

    def test_unknown_model_fails_open(self):
        """Unknown models should return True (fail open)."""
        is_valid, msg = validate_context_budget("unknown-model", 999_999, 999_999)
        assert is_valid is True
        assert "unknown" in msg.lower()


# ─── Registry integrity ─────────────────────────────────────────────────────


class TestRegistryIntegrity:
    """Verify all registered models have sane values."""

    def test_all_chat_models_have_positive_output_limit(self):
        """Every chat model must have max_output_tokens > 0."""
        for name, caps in MODEL_REGISTRY.items():
            if caps.supports_chat:
                assert caps.max_output_tokens > 0, (
                    f"Chat model '{name}' has max_output_tokens={caps.max_output_tokens}"
                )

    def test_all_models_have_positive_context_window(self):
        """Every model must have a positive context window."""
        for name, caps in MODEL_REGISTRY.items():
            assert caps.context_window > 0, (
                f"Model '{name}' has context_window={caps.context_window}"
            )

    def test_output_never_exceeds_context(self):
        """max_output_tokens must not exceed context_window."""
        for name, caps in MODEL_REGISTRY.items():
            assert caps.max_output_tokens <= caps.context_window, (
                f"Model '{name}': max_output={caps.max_output_tokens} "
                f"> context_window={caps.context_window}"
            )

    def test_provider_is_known(self):
        """Provider must be one of the known provider names."""
        known_providers = {"gemini", "claude", "openai"}
        for name, caps in MODEL_REGISTRY.items():
            assert caps.provider in known_providers, (
                f"Model '{name}' has unknown provider '{caps.provider}'"
            )


# ─── Error classification: retryable behaviour ──────────────────────────────


class TestErrorRetryBehavior:
    """Test that error classifiers mark 400 as non-retryable."""

    def test_openai_bad_request_not_retryable(self):
        """OpenAI BadRequestError should be classified as non-retryable."""
        from app.llm_gateway.providers.openai_compat import OpenAICompatProvider

        provider = OpenAICompatProvider.__new__(OpenAICompatProvider)

        # Simulate a BadRequestError-like exception
        class FakeBadRequestError(Exception):
            pass
        FakeBadRequestError.__name__ = "BadRequestError"

        err = provider._classify_error(
            FakeBadRequestError("invalid max_tokens"), "gpt-4o"
        )
        assert err.retryable is False

    def test_claude_bad_request_not_retryable(self):
        """Claude BadRequestError should be classified as non-retryable."""
        from app.llm_gateway.providers.claude import ClaudeProvider

        provider = ClaudeProvider.__new__(ClaudeProvider)

        class FakeBadRequestError(Exception):
            pass
        FakeBadRequestError.__name__ = "BadRequestError"

        err = provider._classify_error(
            FakeBadRequestError("invalid parameter"), "claude-sonnet-4"
        )
        assert err.retryable is False

    def test_gemini_400_not_retryable(self):
        """Gemini 400/INVALID_ARGUMENT should be non-retryable."""
        from app.llm_gateway.providers.gemini import GeminiProvider

        provider = GeminiProvider.__new__(GeminiProvider)

        class FakeError(Exception):
            pass

        err = provider._classify_error(
            FakeError("400 INVALID_ARGUMENT: max_output_tokens too high"), "gemini-2.5-pro"
        )
        assert err.retryable is False

    def test_openai_rate_limit_retryable(self):
        """429 RateLimitError should remain retryable."""
        from app.llm_gateway.providers.openai_compat import OpenAICompatProvider

        provider = OpenAICompatProvider.__new__(OpenAICompatProvider)

        class FakeRateLimitError(Exception):
            pass
        FakeRateLimitError.__name__ = "RateLimitError"

        err = provider._classify_error(
            FakeRateLimitError("429 rate limited"), "gpt-4o"
        )
        assert err.retryable is True

    def test_openai_500_retryable(self):
        """Server errors should remain retryable."""
        from app.llm_gateway.providers.openai_compat import OpenAICompatProvider

        provider = OpenAICompatProvider.__new__(OpenAICompatProvider)

        err = provider._classify_error(
            Exception("500 internal server error"), "gpt-4o"
        )
        # Generic exceptions fall through to retryable=True
        assert err.retryable is True


# ─── Gateway integration: clamping reaches provider ─────────────────────────


class TestGatewayClampingIntegration:
    """Verify the gateway clamps tokens before calling the provider."""

    @pytest.mark.asyncio
    async def test_gateway_clamps_before_provider_call(self):
        """When an agent requests 32768 tokens for GPT-4o, the provider
        should receive 16384 (the model's documented limit)."""
        from app.llm_gateway.gateway import LLMGateway
        from app.llm_gateway.providers import ProviderResponse

        mock_settings = MagicMock()
        mock_settings.default_llm_model = "gpt-4o"

        # Bypass Settings validation by mocking ProviderRegistry init
        with patch("app.llm_gateway.gateway.ProviderRegistry") as MockRegistry, \
             patch("app.llm_gateway.gateway.get_settings", return_value=mock_settings):
            gateway = LLMGateway()
            router = MockRegistry.return_value

            mock_provider = AsyncMock()
            mock_provider.generate = AsyncMock(return_value=ProviderResponse(
                content="test response",
                model="gpt-4o",
                provider="openai",
                prompt_tokens=100,
                completion_tokens=50,
            ))

            router.build_fallback_chain.return_value = ["gpt-4o"]
            router.filter_healthy.return_value = ["gpt-4o"]
            router.resolve_provider_for_model.return_value = "openai"
            router.get_provider.return_value = mock_provider

            await gateway.generate(
                prompt="test",
                model="gpt-4o",
                max_tokens=32768,
            )

        # Verify provider received clamped value
        call_kwargs = mock_provider.generate.call_args
        assert call_kwargs.kwargs["max_tokens"] == 16_384, (
            f"Expected 16384, got {call_kwargs.kwargs['max_tokens']}"
        )

    @pytest.mark.asyncio
    async def test_gateway_does_not_clamp_within_limit(self):
        """Requests within model limits should pass through unchanged."""
        from app.llm_gateway.gateway import LLMGateway
        from app.llm_gateway.providers import ProviderResponse

        mock_settings = MagicMock()
        mock_settings.default_llm_model = "gemini-2.5-pro"

        with patch("app.llm_gateway.gateway.ProviderRegistry") as MockRegistry, \
             patch("app.llm_gateway.gateway.get_settings", return_value=mock_settings):
            gateway = LLMGateway()
            router = MockRegistry.return_value

            mock_provider = AsyncMock()
            mock_provider.generate = AsyncMock(return_value=ProviderResponse(
                content="ok",
                model="gemini-2.5-pro",
                provider="gemini",
                prompt_tokens=50,
                completion_tokens=20,
            ))

            router.build_fallback_chain.return_value = ["gemini-2.5-pro"]
            router.filter_healthy.return_value = ["gemini-2.5-pro"]
            router.resolve_provider_for_model.return_value = "gemini"
            router.get_provider.return_value = mock_provider

            await gateway.generate(
                prompt="test",
                model="gemini-2.5-pro",
                max_tokens=32768,
            )

        call_kwargs = mock_provider.generate.call_args
        assert call_kwargs.kwargs["max_tokens"] == 32768, (
            "32768 is within gemini-2.5-pro's 65536 limit — should not be clamped"
        )
