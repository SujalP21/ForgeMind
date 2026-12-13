"""
LLM Error Taxonomy — failure classifications for the preflight service.

These classifications are used to:
1. Distinguish infrastructure/account failures from code-generation bugs
2. Decide whether to offer alternatives vs. fail immediately
3. Prevent LLM availability issues from reaching the Debug Agent

Design principle: The Debug Agent must NEVER receive these failure types.
They are infrastructure/account issues, not SOURCE_BUGs.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime, timezone


class LLMFailureReason(str, enum.Enum):
    """
    Explicit failure classifications for LLM availability.

    Each reason maps to a specific root cause that is NOT a code-generation
    failure and must NOT be sent to the Debug Agent.
    """

    TEMPORARY_PROVIDER_FAILURE = "TEMPORARY_PROVIDER_FAILURE"
    RATE_LIMITED = "RATE_LIMITED"
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
    BILLING_UNAVAILABLE = "BILLING_UNAVAILABLE"
    INVALID_CREDENTIALS = "INVALID_CREDENTIALS"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    CAPABILITY_MISMATCH = "CAPABILITY_MISMATCH"
    CONTEXT_LIMIT = "CONTEXT_LIMIT"
    PROVIDER_UNHEALTHY = "PROVIDER_UNHEALTHY"


class PreflightConfidence(str, enum.Enum):
    """
    How confident the preflight result is.

    Preflight is best-effort — it verifies reachability but cannot
    guarantee that the subsequent full task has sufficient quota.
    """

    # Provider responded to a health-check request successfully.
    # Does NOT guarantee quota for the full task.
    REACHABLE = "REACHABLE"

    # Provider API key is valid and model is in catalog, but no
    # live health check was performed (e.g., to avoid unnecessary cost).
    CATALOG_ONLY = "CATALOG_ONLY"

    # Provider exposes quota/billing info and it was verified.
    QUOTA_VERIFIED = "QUOTA_VERIFIED"


@dataclass
class AlternativeModel:
    """A compatible alternative model discovered during preflight."""

    model_id: str           # Provider-specific: "gemini-2.5-flash"
    canonical_id: str       # Full: "google/gemini-2.5-flash"
    provider_id: str        # "google", "openai", "anthropic"
    display_name: str       # Human-readable: "Gemini 2.5 Flash"
    tier: str               # "flagship", "standard", "fast"
    capabilities: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "canonical_id": self.canonical_id,
            "provider_id": self.provider_id,
            "display_name": self.display_name,
            "tier": self.tier,
            "capabilities": self.capabilities,
        }


@dataclass
class PreflightResult:
    """
    Result of an LLM preflight validation.

    This is persisted as JSONB on the project record so the frontend
    can display failure reasons and alternatives to the user.

    IMPORTANT: `available=True` means the model was reachable at
    preflight time. It does NOT guarantee sufficient quota for the
    full project. See `confidence` for the level of assurance.
    """

    available: bool
    requested_model: str | None
    requested_provider: str | None
    routing_mode: str                                # "auto" | "user_selected"
    resolved_model: str | None                       # Model that will be used (if available)
    failure_reason: LLMFailureReason | None = None
    failure_detail: str | None = None
    alternatives: list[AlternativeModel] = field(default_factory=list)
    confidence: PreflightConfidence = PreflightConfidence.CATALOG_ONLY
    checked_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return {
            "available": self.available,
            "requested_model": self.requested_model,
            "requested_provider": self.requested_provider,
            "routing_mode": self.routing_mode,
            "resolved_model": self.resolved_model,
            "failure_reason": self.failure_reason.value if self.failure_reason else None,
            "failure_detail": self.failure_detail,
            "alternatives": [a.to_dict() for a in self.alternatives],
            "confidence": self.confidence.value,
            "checked_at": self.checked_at,
        }
