"""
LLM Capability System — canonical definitions for model capabilities,
routing modes, and model tiers.

This module defines the vocabulary shared across:
- Model catalog (what a model CAN do)
- Agent definitions (what an agent NEEDS)
- Routing engine (matching needs to available models)

Design principle: capabilities describe provider/model features,
NOT agent roles.  Code generation is an agent role built on
CHAT + STRUCTURED_OUTPUT (+ optionally REASONING), not a separate
model capability.
"""

from __future__ import annotations

from enum import Enum


class ModelCapability(str, Enum):
    """
    Provider/model-level capabilities.

    Each capability corresponds to a concrete feature that a model
    either supports or does not.  Agents declare which capabilities
    they require; the router filters models accordingly.

    Current capabilities (implemented):
        CHAT, STRUCTURED_OUTPUT, EMBEDDINGS, STREAMING

    Future capabilities (reserved — not yet routed):
        VISION, REASONING, IMAGE_GENERATION,
        AUDIO_INPUT, AUDIO_OUTPUT, TOOL_CALLING
    """

    # ── Implemented ───────────────────────────────────────────────────────
    CHAT = "chat"
    STRUCTURED_OUTPUT = "structured_output"
    EMBEDDINGS = "embeddings"
    STREAMING = "streaming"

    # ── Future (reserved — do not route yet) ──────────────────────────────
    VISION = "vision"
    REASONING = "reasoning"
    IMAGE_GENERATION = "image_generation"
    AUDIO_INPUT = "audio_input"
    AUDIO_OUTPUT = "audio_output"
    TOOL_CALLING = "tool_calling"


class RoutingMode(str, Enum):
    """
    Determines HOW the router selects a model.

    AUTO:
        Router picks the best available healthy model that satisfies
        the agent's required capabilities.  Considers availability,
        health, context limits, and cost.

    USER_SELECTED:
        User explicitly picks provider + model.  The router validates
        capability compatibility but does not substitute.

    CAPABILITY_BASED:
        Like AUTO but with strict capability filtering and no
        fallback to models that lack a required capability.

    Future (reserved):
        PROVIDER_PREFERRED, MODEL_SELECTED
    """

    AUTO = "auto"
    USER_SELECTED = "user_selected"
    CAPABILITY_BASED = "capability_based"

    # Future
    # PROVIDER_PREFERRED = "provider_preferred"
    # MODEL_SELECTED = "model_selected"


class ModelTier(str, Enum):
    """
    Cost/quality tier for models.

    Used as an optional preference hint — NOT a hard filter.
    The router MAY prefer a tier but will not fail if only another
    tier is available.

    FLAGSHIP:
        Highest quality, highest cost.
        Examples: gemini-2.5-pro, claude-sonnet-4, gpt-4o

    STANDARD:
        Good balance of quality and cost.
        Examples: gemini-2.0-flash, gpt-4-turbo

    FAST:
        Cheapest and fastest, lower quality.
        Examples: gemini-2.5-flash, claude-haiku, gpt-4o-mini
    """

    FLAGSHIP = "flagship"
    STANDARD = "standard"
    FAST = "fast"
