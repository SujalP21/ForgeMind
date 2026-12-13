"""
LLM Management API — provider, model, capability discovery, and preflight endpoints.

These endpoints expose the LLM subsystem metadata for frontend UIs,
admin dashboards, and observability tools. No secrets are exposed.

Endpoints:
    GET  /api/v1/llm/providers         → registered providers with availability
    GET  /api/v1/llm/models            → all models with capabilities/pricing
    GET  /api/v1/llm/capabilities      → all defined capabilities
    GET  /api/v1/llm/health            → provider health status
    GET  /api/v1/llm/config            → current routing config (no secrets)
    POST /api/v1/llm/preflight         → standalone preflight validation
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from app.dependencies import CurrentUserDep
from app.llm_gateway.capabilities import ModelCapability, ModelTier, RoutingMode
from app.llm_gateway.model_registry import (
    MODEL_CATALOG,
    get_all_providers,
    get_model_definitions_for_provider,
    get_models_with_capability,
    iter_enabled_models,
)
from app.config import get_settings

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_gateway():
    """Get the LLM gateway singleton."""
    from app.llm_gateway.gateway import LLMGateway
    if not hasattr(_get_gateway, "_instance"):
        _get_gateway._instance = LLMGateway()
    return _get_gateway._instance


# ─── Providers ────────────────────────────────────────────────────────────────

@router.get("/providers")
async def list_providers(current_user: CurrentUserDep):
    """List all registered providers with availability status."""
    gateway = _get_gateway()
    return {
        "providers": gateway.registry.list_providers(),
    }


@router.get("/providers/{provider_id}/models")
async def list_provider_models(
    provider_id: str,
    current_user: CurrentUserDep,
):
    """List all models for a specific provider."""
    models = get_model_definitions_for_provider(provider_id)
    if not models:
        raise HTTPException(status_code=404, detail=f"Provider '{provider_id}' not found")
    return {
        "provider_id": provider_id,
        "models": [m.to_dict() for m in models],
    }


# ─── Models ───────────────────────────────────────────────────────────────────

@router.get("/models")
async def list_models(current_user: CurrentUserDep):
    """List all models in the catalog with capabilities and pricing."""
    return {
        "models": [m.to_dict() for m in iter_enabled_models()],
        "total": len([m for m in iter_enabled_models()]),
    }


# ─── Capabilities ─────────────────────────────────────────────────────────────

@router.get("/capabilities")
async def list_capabilities(current_user: CurrentUserDep):
    """List all defined LLM capabilities."""
    return {
        "capabilities": [
            {
                "id": cap.value,
                "name": cap.name,
                "models_count": len(get_models_with_capability(cap)),
            }
            for cap in ModelCapability
        ],
        "tiers": [{"id": t.value, "name": t.name} for t in ModelTier],
        "routing_modes": [{"id": r.value, "name": r.name} for r in RoutingMode],
    }


# ─── Health ───────────────────────────────────────────────────────────────────

@router.get("/health")
async def health_status(current_user: CurrentUserDep):
    """Get health status for all providers."""
    gateway = _get_gateway()
    return gateway.get_health_status()


# ─── Config ───────────────────────────────────────────────────────────────────

@router.get("/config")
async def routing_config(current_user: CurrentUserDep):
    """Get current routing configuration (no secrets)."""
    settings = get_settings()
    gateway = _get_gateway()
    return {
        "default_routing_mode": settings.default_routing_mode,
        "registered_providers": list(gateway.registry._providers.keys()),
        "catalog_models_count": len(MODEL_CATALOG),
        "catalog_providers": get_all_providers(),
    }


# ─── Preflight ────────────────────────────────────────────────────────────────

from app.schemas.project import PreflightRequest, PreflightResponse


@router.post(
    "/preflight",
    response_model=PreflightResponse,
    summary="Run standalone LLM preflight validation",
)
async def run_preflight(
    payload: PreflightRequest,
    current_user: CurrentUserDep,
):
    """
    Validate LLM availability without creating a project.

    Use this before project creation to check if the selected model
    is available, discover alternatives if it's not, and present
    options to the user.

    NOTE: Preflight is best-effort — it verifies reachability but
    cannot guarantee sufficient quota for a full project run.
    """
    from app.llm_gateway.preflight import LLMPreflightService

    try:
        routing_mode = RoutingMode(payload.routing_mode)
    except ValueError:
        routing_mode = RoutingMode.AUTO

    gateway = _get_gateway()
    service = LLMPreflightService(gateway)

    result = await service.run_preflight(
        routing_mode=routing_mode,
        requested_provider=payload.provider,
        requested_model=payload.model,
    )

    return result.to_dict()
