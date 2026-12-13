"""
Model Registry — unified model catalog for the LLM Gateway.

Architecture: This is MODEL METADATA, not routing policy.

The catalog describes:
- What models exist (across all providers)
- What each model can do (capabilities)
- Token limits (context window, max output)
- Pricing (input/output per 1K tokens)
- Modality support (text, image, audio)
- Feature flags (reasoning, vision, etc.)

The catalog does NOT contain:
- Agent → model assignments
- Routing policy
- Fallback chains
- Provider health

Key design decisions:
1. Canonical model identity = provider_id/model_id (e.g. "openai/gpt-4o")
2. Backward-compatible lookup by bare model_id (e.g. "gpt-4o")
3. Catalog is version-controlled Python code, not DB
4. Providers can supplement with list_models() where APIs support it

Token limits sourced from official provider documentation:
- Gemini:  https://ai.google.dev/gemini-api/docs/models
- Claude:  https://docs.anthropic.com/en/docs/about-claude/models
- OpenAI:  https://platform.openai.com/docs/models
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterator

from app.llm_gateway.capabilities import ModelCapability, ModelTier

logger = logging.getLogger(__name__)


# ─── Model Definition ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelDefinition:
    """
    Complete metadata for a single model.

    This is pure metadata — it describes what a model IS and CAN DO.
    It does NOT prescribe how or when to use it.
    """

    model_id: str                   # Provider-specific ID: "gpt-4o", "claude-sonnet-4"
    provider_id: str                # "openai", "anthropic", "google"
    display_name: str               # Human-readable: "GPT-4o", "Claude Sonnet 4"
    capabilities: frozenset[ModelCapability]  # What this model supports
    tier: ModelTier                  # Cost/quality tier

    # Token limits
    context_window: int             # Max total tokens (input + output)
    max_output_tokens: int          # Hard ceiling for completion tokens

    # Pricing (per 1K tokens, USD)
    input_price_per_1k: float = 0.0
    output_price_per_1k: float = 0.0

    # Modalities
    input_modalities: frozenset[str] = frozenset({"text"})
    output_modalities: frozenset[str] = frozenset({"text"})

    # Future feature flags — can be extended without breaking
    supports_reasoning: bool = False

    # Model enabled/disabled (for catalog-level gating)
    enabled: bool = True

    @property
    def canonical_id(self) -> str:
        """Globally unique identifier: provider_id/model_id."""
        return f"{self.provider_id}/{self.model_id}"

    def has_capabilities(self, required: set[ModelCapability]) -> bool:
        """Check if this model supports ALL required capabilities."""
        return required.issubset(self.capabilities)

    def to_dict(self) -> dict:
        """Serialize for API responses (no secrets)."""
        return {
            "canonical_id": self.canonical_id,
            "model_id": self.model_id,
            "provider_id": self.provider_id,
            "display_name": self.display_name,
            "capabilities": sorted(c.value for c in self.capabilities),
            "tier": self.tier.value,
            "context_window": self.context_window,
            "max_output_tokens": self.max_output_tokens,
            "input_price_per_1k": self.input_price_per_1k,
            "output_price_per_1k": self.output_price_per_1k,
            "input_modalities": sorted(self.input_modalities),
            "output_modalities": sorted(self.output_modalities),
            "supports_reasoning": self.supports_reasoning,
            "enabled": self.enabled,
        }


# ─── Model Catalog ────────────────────────────────────────────────────────────
# Seed data for all known models across all providers.
# This is MODEL METADATA, not routing policy.

_CHAT = ModelCapability.CHAT
_SO = ModelCapability.STRUCTURED_OUTPUT
_EMB = ModelCapability.EMBEDDINGS
_STR = ModelCapability.STREAMING
_VIS = ModelCapability.VISION

MODEL_CATALOG: dict[str, ModelDefinition] = {}


def _register(*models: ModelDefinition) -> None:
    """Register model definitions in the catalog."""
    for m in models:
        MODEL_CATALOG[m.canonical_id] = m


# ── Google Gemini ─────────────────────────────────────────────────────────────

_register(
    ModelDefinition(
        model_id="gemini-2.5-pro",
        provider_id="google",
        display_name="Gemini 2.5 Pro",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.FLAGSHIP,
        context_window=1_048_576,
        max_output_tokens=65_536,
        input_price_per_1k=0.00125,
        output_price_per_1k=0.01,
        input_modalities=frozenset({"text", "image"}),
        supports_reasoning=True,
    ),
    ModelDefinition(
        model_id="gemini-2.5-flash",
        provider_id="google",
        display_name="Gemini 2.5 Flash",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.FAST,
        context_window=1_048_576,
        max_output_tokens=65_536,
        input_price_per_1k=0.00015,
        output_price_per_1k=0.0006,
        input_modalities=frozenset({"text", "image"}),
        supports_reasoning=True,
    ),
    ModelDefinition(
        model_id="gemini-2.0-flash",
        provider_id="google",
        display_name="Gemini 2.0 Flash",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.STANDARD,
        context_window=1_048_576,
        max_output_tokens=8_192,
        input_price_per_1k=0.0001,
        output_price_per_1k=0.0004,
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelDefinition(
        model_id="gemini-1.5-pro",
        provider_id="google",
        display_name="Gemini 1.5 Pro",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.STANDARD,
        context_window=2_097_152,
        max_output_tokens=8_192,
        input_price_per_1k=0.00125,
        output_price_per_1k=0.005,
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelDefinition(
        model_id="gemini-1.5-flash",
        provider_id="google",
        display_name="Gemini 1.5 Flash",
        capabilities=frozenset({_CHAT, _SO, _STR}),
        tier=ModelTier.FAST,
        context_window=1_048_576,
        max_output_tokens=8_192,
        input_price_per_1k=0.000075,
        output_price_per_1k=0.0003,
    ),
)

# ── Google Gemini Embedding ───────────────────────────────────────────────────

_register(
    ModelDefinition(
        model_id="text-embedding-004",
        provider_id="google",
        display_name="Gemini Text Embedding 004",
        capabilities=frozenset({_EMB}),
        tier=ModelTier.FAST,
        context_window=2_048,
        max_output_tokens=0,
        input_price_per_1k=0.000025,
    ),
    ModelDefinition(
        model_id="gemini-embedding-2",
        provider_id="google",
        display_name="Gemini Embedding 2",
        capabilities=frozenset({_EMB}),
        tier=ModelTier.STANDARD,
        context_window=8_192,
        max_output_tokens=0,
        input_price_per_1k=0.000025,
    ),
)

# ── Anthropic Claude ──────────────────────────────────────────────────────────

_register(
    ModelDefinition(
        model_id="claude-sonnet-4",
        provider_id="anthropic",
        display_name="Claude Sonnet 4",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.FLAGSHIP,
        context_window=200_000,
        max_output_tokens=16_000,
        input_price_per_1k=0.003,
        output_price_per_1k=0.015,
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelDefinition(
        model_id="claude-opus-4",
        provider_id="anthropic",
        display_name="Claude Opus 4",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.FLAGSHIP,
        context_window=200_000,
        max_output_tokens=16_000,
        input_price_per_1k=0.015,
        output_price_per_1k=0.075,
        input_modalities=frozenset({"text", "image"}),
        supports_reasoning=True,
    ),
    ModelDefinition(
        model_id="claude-haiku",
        provider_id="anthropic",
        display_name="Claude Haiku",
        capabilities=frozenset({_CHAT, _STR, _VIS}),
        tier=ModelTier.FAST,
        context_window=200_000,
        max_output_tokens=8_192,
        input_price_per_1k=0.0008,
        output_price_per_1k=0.004,
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelDefinition(
        model_id="claude-3.5-sonnet",
        provider_id="anthropic",
        display_name="Claude 3.5 Sonnet",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.STANDARD,
        context_window=200_000,
        max_output_tokens=8_192,
        input_price_per_1k=0.003,
        output_price_per_1k=0.015,
        input_modalities=frozenset({"text", "image"}),
    ),
)

# ── OpenAI ────────────────────────────────────────────────────────────────────

_register(
    ModelDefinition(
        model_id="gpt-4o",
        provider_id="openai",
        display_name="GPT-4o",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.FLAGSHIP,
        context_window=128_000,
        max_output_tokens=16_384,
        input_price_per_1k=0.0025,
        output_price_per_1k=0.01,
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelDefinition(
        model_id="gpt-4o-mini",
        provider_id="openai",
        display_name="GPT-4o Mini",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.FAST,
        context_window=128_000,
        max_output_tokens=16_384,
        input_price_per_1k=0.00015,
        output_price_per_1k=0.0006,
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelDefinition(
        model_id="gpt-4-turbo",
        provider_id="openai",
        display_name="GPT-4 Turbo",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.STANDARD,
        context_window=128_000,
        max_output_tokens=4_096,
        input_price_per_1k=0.01,
        output_price_per_1k=0.03,
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelDefinition(
        model_id="gpt-4.1",
        provider_id="openai",
        display_name="GPT-4.1",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.FLAGSHIP,
        context_window=1_047_576,
        max_output_tokens=32_768,
        input_price_per_1k=0.002,
        output_price_per_1k=0.008,
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelDefinition(
        model_id="gpt-4.1-mini",
        provider_id="openai",
        display_name="GPT-4.1 Mini",
        capabilities=frozenset({_CHAT, _SO, _STR, _VIS}),
        tier=ModelTier.FAST,
        context_window=1_047_576,
        max_output_tokens=32_768,
        input_price_per_1k=0.0004,
        output_price_per_1k=0.0016,
        input_modalities=frozenset({"text", "image"}),
    ),
    ModelDefinition(
        model_id="gpt-4.1-nano",
        provider_id="openai",
        display_name="GPT-4.1 Nano",
        capabilities=frozenset({_CHAT, _SO, _STR}),
        tier=ModelTier.FAST,
        context_window=1_047_576,
        max_output_tokens=32_768,
        input_price_per_1k=0.0001,
        output_price_per_1k=0.0004,
    ),
    ModelDefinition(
        model_id="o3-mini",
        provider_id="openai",
        display_name="o3-mini",
        capabilities=frozenset({_CHAT, _SO, _STR}),
        tier=ModelTier.STANDARD,
        context_window=200_000,
        max_output_tokens=100_000,
        input_price_per_1k=0.0011,
        output_price_per_1k=0.0044,
        supports_reasoning=True,
    ),
)

# ── OpenAI Embeddings ─────────────────────────────────────────────────────────

_register(
    ModelDefinition(
        model_id="text-embedding-3-small",
        provider_id="openai",
        display_name="Text Embedding 3 Small",
        capabilities=frozenset({_EMB}),
        tier=ModelTier.FAST,
        context_window=8_191,
        max_output_tokens=0,
        input_price_per_1k=0.00002,
    ),
    ModelDefinition(
        model_id="text-embedding-3-large",
        provider_id="openai",
        display_name="Text Embedding 3 Large",
        capabilities=frozenset({_EMB}),
        tier=ModelTier.STANDARD,
        context_window=8_191,
        max_output_tokens=0,
        input_price_per_1k=0.00013,
    ),
)


# ─── Public API ──────────────────────────────────────────────────────────────

def get_model_definition(model_id: str) -> ModelDefinition | None:
    """
    Look up a model by canonical ID ("openai/gpt-4o") or bare model_id ("gpt-4o").

    Canonical ID is tried first (exact match).
    Then bare model_id is tried (first match — may be ambiguous across providers).
    """
    # Exact canonical match
    if model_id in MODEL_CATALOG:
        return MODEL_CATALOG[model_id]

    # Bare model_id — search all entries
    for defn in MODEL_CATALOG.values():
        if defn.model_id == model_id:
            return defn

    return None


def get_model_definitions_for_provider(provider_id: str) -> list[ModelDefinition]:
    """Return all models for a given provider."""
    return [m for m in MODEL_CATALOG.values() if m.provider_id == provider_id]


def get_models_with_capability(capability: ModelCapability) -> list[ModelDefinition]:
    """Return all models that support a specific capability."""
    return [m for m in MODEL_CATALOG.values() if capability in m.capabilities]


def get_all_providers() -> list[str]:
    """Return unique provider IDs from the catalog."""
    return sorted({m.provider_id for m in MODEL_CATALOG.values()})


def iter_enabled_models() -> Iterator[ModelDefinition]:
    """Iterate over all enabled models in the catalog."""
    for m in MODEL_CATALOG.values():
        if m.enabled:
            yield m


# ─── Backward-compatible API ─────────────────────────────────────────────────
# These functions maintain the interface used by gateway.py, agent code, etc.

def get_model_output_limit(model: str) -> int | None:
    """
    Return the max output tokens for a model.
    Returns None for unknown models.
    """
    defn = get_model_definition(model)
    return defn.max_output_tokens if defn else None


def clamp_max_tokens(requested: int, model: str) -> int:
    """
    Clamp requested max_tokens to the model's documented output limit.

    For known models: returns min(requested, model_limit).
    For unknown models: logs a warning and returns requested unchanged.
    """
    defn = get_model_definition(model)
    if defn is None:
        logger.warning(
            "token_budget: unknown model '%s' — cannot validate max_tokens=%d",
            model, requested,
        )
        return requested

    limit = defn.max_output_tokens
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
    Returns (is_valid, message).
    """
    defn = get_model_definition(model)
    if defn is None:
        return True, f"unknown model '{model}' — cannot validate context budget"

    total = estimated_input_tokens + max_output_tokens
    if total > defn.context_window:
        return False, (
            f"context budget exceeded for {model}: "
            f"estimated_input={estimated_input_tokens} + "
            f"max_output={max_output_tokens} = {total} "
            f"> context_window={defn.context_window}"
        )

    return True, "ok"


# ─── Legacy compatibility alias ──────────────────────────────────────────────
# Old code may reference get_model_capabilities() returning the old dataclass.
# This shim returns a ModelDefinition instead.

def get_model_capabilities(model: str) -> ModelDefinition | None:
    """Legacy alias for get_model_definition()."""
    return get_model_definition(model)
