"""
Model Registry — centralized model capabilities for the LLM Gateway.

Architecture reference: Section 2.8 — LLM Gateway

Single source of truth for every model's:
- Maximum output (completion) tokens
- Context window size (input + output)
- Provider identification
- Supported capabilities (chat, json_mode, streaming, embeddings, vision)

The gateway uses this registry to:
1. Clamp requested max_tokens to the model's documented output limit
2. Validate that estimated input + requested output fits the context window
3. Fail fast for unknown models instead of silently sending invalid values

All token limits sourced from official provider documentation:
- Gemini:  https://ai.google.dev/gemini-api/docs/models
- Claude:  https://docs.anthropic.com/en/docs/about-claude/models
- OpenAI:  https://platform.openai.com/docs/models
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelCapabilities:
    """Complete capability profile for a single model."""

    # Token limits
    max_output_tokens: int          # Hard ceiling for completion tokens
    context_window: int             # Max total tokens (input + output)

    # Provider
    provider: str                   # "gemini" | "claude" | "openai"

    # Capabilities — determines routing eligibility
    supports_chat: bool = True
    supports_json_mode: bool = False
    supports_streaming: bool = False
    supports_embeddings: bool = False
    supports_vision: bool = False

    @property
    def capabilities(self) -> set[str]:
        """Return the set of capability strings for routing."""
        caps: set[str] = set()
        if self.supports_chat:
            caps.add("chat")
        if self.supports_json_mode:
            caps.add("json_mode")
        if self.supports_streaming:
            caps.add("streaming")
        if self.supports_embeddings:
            caps.add("embeddings")
        if self.supports_vision:
            caps.add("vision")
        return caps


# ─── Model Registry ──────────────────────────────────────────────────────────
# Token limits sourced from provider documentation (2025-Q4).
# Update when providers change model limits.

MODEL_REGISTRY: dict[str, ModelCapabilities] = {
    # ── Gemini ────────────────────────────────────────────────────────────────
    "gemini-2.5-pro": ModelCapabilities(
        max_output_tokens=65_536,
        context_window=1_048_576,
        provider="gemini",
        supports_chat=True,
        supports_json_mode=True,
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=True,
    ),
    "gemini-2.5-flash": ModelCapabilities(
        max_output_tokens=65_536,
        context_window=1_048_576,
        provider="gemini",
        supports_chat=True,
        supports_json_mode=True,
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=True,
    ),
    "gemini-2.0-flash": ModelCapabilities(
        max_output_tokens=8_192,
        context_window=1_048_576,
        provider="gemini",
        supports_chat=True,
        supports_json_mode=True,
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=True,
    ),
    "gemini-1.5-pro": ModelCapabilities(
        max_output_tokens=8_192,
        context_window=2_097_152,
        provider="gemini",
        supports_chat=True,
        supports_json_mode=True,
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=True,
    ),
    "gemini-1.5-flash": ModelCapabilities(
        max_output_tokens=8_192,
        context_window=1_048_576,
        provider="gemini",
        supports_chat=True,
        supports_json_mode=True,
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=False,
    ),

    # ── Anthropic (Claude) ────────────────────────────────────────────────────
    "claude-sonnet-4": ModelCapabilities(
        max_output_tokens=16_000,
        context_window=200_000,
        provider="claude",
        supports_chat=True,
        supports_json_mode=False,   # Uses prompt-based JSON, no native mode
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=True,
    ),
    "claude-opus-4": ModelCapabilities(
        max_output_tokens=16_000,
        context_window=200_000,
        provider="claude",
        supports_chat=True,
        supports_json_mode=False,
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=True,
    ),
    "claude-haiku": ModelCapabilities(
        max_output_tokens=8_192,
        context_window=200_000,
        provider="claude",
        supports_chat=True,
        supports_json_mode=False,
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=True,
    ),
    "claude-3.5-sonnet": ModelCapabilities(
        max_output_tokens=8_192,
        context_window=200_000,
        provider="claude",
        supports_chat=True,
        supports_json_mode=False,
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=True,
    ),

    # ── OpenAI ────────────────────────────────────────────────────────────────
    "gpt-4o": ModelCapabilities(
        max_output_tokens=16_384,
        context_window=128_000,
        provider="openai",
        supports_chat=True,
        supports_json_mode=True,
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=True,
    ),
    "gpt-4o-mini": ModelCapabilities(
        max_output_tokens=16_384,
        context_window=128_000,
        provider="openai",
        supports_chat=True,
        supports_json_mode=True,
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=True,
    ),
    "gpt-4-turbo": ModelCapabilities(
        max_output_tokens=4_096,
        context_window=128_000,
        provider="openai",
        supports_chat=True,
        supports_json_mode=True,
        supports_streaming=True,
        supports_embeddings=False,
        supports_vision=True,
    ),

    # ── Embedding models ──────────────────────────────────────────────────────
    "text-embedding-3-small": ModelCapabilities(
        max_output_tokens=0,        # Not applicable for embeddings
        context_window=8_191,
        provider="openai",
        supports_chat=False,
        supports_embeddings=True,
    ),
    "text-embedding-3-large": ModelCapabilities(
        max_output_tokens=0,
        context_window=8_191,
        provider="openai",
        supports_chat=False,
        supports_embeddings=True,
    ),
    "text-embedding-004": ModelCapabilities(
        max_output_tokens=0,
        context_window=2_048,
        provider="gemini",
        supports_chat=False,
        supports_embeddings=True,
    ),
    "gemini-embedding-2": ModelCapabilities(
        max_output_tokens=0,
        context_window=2_048,
        provider="gemini",
        supports_chat=False,
        supports_embeddings=True,
    ),
}


# ─── Public API ──────────────────────────────────────────────────────────────

def get_model_capabilities(model: str) -> ModelCapabilities | None:
    """
    Look up full capabilities for a model.

    Returns None if the model is not in the registry.
    """
    return MODEL_REGISTRY.get(model)


def get_model_output_limit(model: str) -> int | None:
    """
    Return the max output tokens for a model.

    Returns None for unknown models — callers must decide whether to
    fail fast or use a conservative default.
    """
    caps = MODEL_REGISTRY.get(model)
    return caps.max_output_tokens if caps else None


def clamp_max_tokens(requested: int, model: str) -> int:
    """
    Clamp requested max_tokens to the model's documented output limit.

    For known models:
        returns min(requested, model_limit)
    For unknown models:
        logs a warning and returns requested unchanged.
        The caller (gateway) decides how to handle the risk.

    This function is the single point of enforcement — every LLM call
    flows through here before reaching the provider.
    """
    caps = MODEL_REGISTRY.get(model)
    if caps is None:
        logger.warning(
            "token_budget: unknown model '%s' — cannot validate max_tokens=%d. "
            "Add this model to MODEL_REGISTRY in model_registry.py.",
            model, requested,
        )
        return requested

    limit = caps.max_output_tokens
    if limit <= 0:
        # Embedding models — no output token limit applicable
        return requested

    clamped = min(requested, limit)
    if clamped < requested:
        logger.info(
            "token_budget: clamped max_tokens for model=%s "
            "requested=%d model_limit=%d final=%d",
            model, requested, limit, clamped,
        )
    return clamped


def validate_context_budget(
    model: str,
    estimated_input_tokens: int,
    max_output_tokens: int,
) -> tuple[bool, str]:
    """
    Validate that estimated input + output fits within the model's context window.

    Returns:
        (is_valid, message)

    For unknown models, returns (True, "unknown model") — fails open.
    """
    caps = MODEL_REGISTRY.get(model)
    if caps is None:
        return True, f"unknown model '{model}' — cannot validate context budget"

    total = estimated_input_tokens + max_output_tokens
    if total > caps.context_window:
        return False, (
            f"context budget exceeded for {model}: "
            f"estimated_input={estimated_input_tokens} + "
            f"max_output={max_output_tokens} = {total} "
            f"> context_window={caps.context_window}"
        )

    return True, "ok"
