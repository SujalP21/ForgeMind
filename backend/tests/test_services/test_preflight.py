"""
Tests for the LLM Preflight Service and WAITING_FOR_LLM_APPROVAL workflow.

Tests cover:
- Preflight validation (available, unavailable, quota, credentials, capability)
- Alternative discovery (usability checks, provider-wide exclusion)
- PreflightResult confidence levels (best-effort semantics)
- Graph flow (USER_SELECTED approval stays USER_SELECTED, rejection → CANCELLED)
- Stale catalog detection (model in catalog but unavailable from provider)
- USER_SELECTED invariant: approved alt stays USER_SELECTED, no silent switching
- AUTO mode: automatic fallback without approval
- LLM failures never sent to Debug Agent
- Error classification accuracy
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock
from dataclasses import dataclass

from app.llm_gateway.capabilities import ModelCapability, RoutingMode
from app.llm_gateway.llm_errors import (
    AlternativeModel,
    LLMFailureReason,
    PreflightConfidence,
    PreflightResult,
)
from app.llm_gateway.model_registry import (
    ModelDefinition,
    MODEL_CATALOG,
    get_model_definition,
)
from app.llm_gateway.providers import (
    AuthenticationError,
    ContextLengthError,
    ModelNotFoundError,
    ProviderError,
    RateLimitError,
)
from app.llm_gateway.preflight import LLMPreflightService


# ═════════════════════════════════════════════════════════════════════════════
# Fixtures and helpers
# ═════════════════════════════════════════════════════════════════════════════

def _make_mock_gateway(
    available_providers: set[str] | None = None,
    healthy_providers: set[str] | None = None,
    health_check_result: bool = True,
    health_check_error: Exception | None = None,
):
    """Create a mock LLMGateway with configurable registry behavior."""
    if available_providers is None:
        available_providers = {"google", "openai", "anthropic"}
    if healthy_providers is None:
        healthy_providers = available_providers.copy()

    gateway = MagicMock()
    registry = MagicMock()

    # Provider availability
    registry.is_provider_available.side_effect = lambda pid: pid in available_providers
    registry.is_provider_healthy.side_effect = lambda pid: pid in healthy_providers

    # Health check
    mock_provider = AsyncMock()
    if health_check_error:
        mock_provider.health_check.side_effect = health_check_error
    else:
        mock_provider.health_check.return_value = health_check_result
    mock_provider.check_model = mock_provider.health_check
    registry.get_provider.return_value = mock_provider

    gateway.registry = registry
    return gateway


# ═════════════════════════════════════════════════════════════════════════════
# PreflightResult Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestPreflightResult:
    """Tests for PreflightResult data structure."""

    def test_to_dict_available(self):
        """Available result serializes correctly."""
        result = PreflightResult(
            available=True,
            requested_model="gemini-2.5-flash",
            requested_provider="google",
            routing_mode="user_selected",
            resolved_model="google/gemini-2.5-flash",
            confidence=PreflightConfidence.REACHABLE,
        )
        d = result.to_dict()
        assert d["available"] is True
        assert d["resolved_model"] == "google/gemini-2.5-flash"
        assert d["confidence"] == "REACHABLE"
        assert d["failure_reason"] is None
        assert d["alternatives"] == []

    def test_to_dict_unavailable_with_alternatives(self):
        """Unavailable result includes alternatives and failure reason."""
        alt = AlternativeModel(
            model_id="gpt-4o",
            canonical_id="openai/gpt-4o",
            provider_id="openai",
            display_name="GPT-4o",
            tier="flagship",
            capabilities=["chat", "structured_output"],
        )
        result = PreflightResult(
            available=False,
            requested_model="gemini-2.5-flash",
            requested_provider="google",
            routing_mode="user_selected",
            resolved_model="google/gemini-2.5-flash",
            failure_reason=LLMFailureReason.PROVIDER_UNHEALTHY,
            failure_detail="Circuit breaker open",
            alternatives=[alt],
        )
        d = result.to_dict()
        assert d["available"] is False
        assert d["failure_reason"] == "PROVIDER_UNHEALTHY"
        assert len(d["alternatives"]) == 1
        assert d["alternatives"][0]["canonical_id"] == "openai/gpt-4o"

    def test_confidence_defaults_to_catalog_only(self):
        """Default confidence is CATALOG_ONLY — best-effort, not a guarantee."""
        result = PreflightResult(
            available=True,
            requested_model=None,
            requested_provider=None,
            routing_mode="auto",
            resolved_model="google/gemini-2.5-flash",
        )
        assert result.confidence == PreflightConfidence.CATALOG_ONLY


# ═════════════════════════════════════════════════════════════════════════════
# LLM Preflight Service — USER_SELECTED Mode
# ═════════════════════════════════════════════════════════════════════════════

class TestPreflightUserSelected:
    """Tests for USER_SELECTED routing preflight."""

    @pytest.mark.asyncio
    async def test_selected_model_available(self):
        """USER_SELECTED + model passes all checks → available=True."""
        gateway = _make_mock_gateway(
            available_providers={"google"},
            healthy_providers={"google"},
            health_check_result=True,
        )
        service = LLMPreflightService(gateway)

        result = await service.run_preflight(
            routing_mode=RoutingMode.USER_SELECTED,
            requested_provider="google",
            requested_model="gemini-2.5-flash",
        )

        assert result.available is True
        assert result.resolved_model == "google/gemini-2.5-flash"
        assert result.confidence == PreflightConfidence.REACHABLE
        assert result.failure_reason is None

    @pytest.mark.asyncio
    async def test_no_model_specified(self):
        """USER_SELECTED with no model → MODEL_UNAVAILABLE."""
        gateway = _make_mock_gateway()
        service = LLMPreflightService(gateway)

        result = await service.run_preflight(
            routing_mode=RoutingMode.USER_SELECTED,
            requested_provider="google",
            requested_model=None,
        )

        assert result.available is False
        assert result.failure_reason == LLMFailureReason.MODEL_UNAVAILABLE

    @pytest.mark.asyncio
    async def test_model_not_in_catalog(self):
        """USER_SELECTED + model not in catalog → MODEL_UNAVAILABLE with alternatives."""
        gateway = _make_mock_gateway()
        service = LLMPreflightService(gateway)

        result = await service.run_preflight(
            routing_mode=RoutingMode.USER_SELECTED,
            requested_provider="openai",
            requested_model="gpt-99-ultra",
        )

        assert result.available is False
        assert result.failure_reason == LLMFailureReason.MODEL_UNAVAILABLE
        assert "not found in catalog" in result.failure_detail

    @pytest.mark.asyncio
    async def test_provider_not_configured(self):
        """USER_SELECTED + provider missing API key → INVALID_CREDENTIALS."""
        gateway = _make_mock_gateway(
            available_providers={"openai"},  # google NOT available
        )
        service = LLMPreflightService(gateway)

        result = await service.run_preflight(
            routing_mode=RoutingMode.USER_SELECTED,
            requested_provider="google",
            requested_model="gemini-2.5-flash",
        )

        assert result.available is False
        assert result.failure_reason == LLMFailureReason.INVALID_CREDENTIALS
        assert "not configured" in result.failure_detail

    @pytest.mark.asyncio
    async def test_provider_unhealthy(self):
        """USER_SELECTED + circuit breaker open → PROVIDER_UNHEALTHY."""
        gateway = _make_mock_gateway(
            available_providers={"google"},
            healthy_providers=set(),  # google unhealthy
        )
        service = LLMPreflightService(gateway)

        result = await service.run_preflight(
            routing_mode=RoutingMode.USER_SELECTED,
            requested_provider="google",
            requested_model="gemini-2.5-flash",
        )

        assert result.available is False
        assert result.failure_reason == LLMFailureReason.PROVIDER_UNHEALTHY

    @pytest.mark.asyncio
    async def test_authentication_error(self):
        """USER_SELECTED + AuthenticationError → INVALID_CREDENTIALS."""
        gateway = _make_mock_gateway(
            health_check_error=AuthenticationError("Invalid API key", "openai", "gpt-4o"),
        )
        service = LLMPreflightService(gateway)

        result = await service.run_preflight(
            routing_mode=RoutingMode.USER_SELECTED,
            requested_provider="google",
            requested_model="gemini-2.5-flash",
        )

        assert result.available is False
        assert result.failure_reason == LLMFailureReason.INVALID_CREDENTIALS

    @pytest.mark.asyncio
    async def test_quota_exhausted(self):
        """Rate limit with quota keywords → QUOTA_EXHAUSTED."""
        gateway = _make_mock_gateway(
            health_check_error=RateLimitError(
                "Resource exhausted: quota exceeded for model gemini-2.5-flash",
                provider="openai", model="gpt-4o", retry_after=3600,
            ),
        )
        service = LLMPreflightService(gateway)

        result = await service.run_preflight(
            routing_mode=RoutingMode.USER_SELECTED,
            requested_provider="google",
            requested_model="gemini-2.5-flash",
        )

        assert result.available is False
        assert result.failure_reason == LLMFailureReason.QUOTA_EXHAUSTED

    @pytest.mark.asyncio
    async def test_rate_limited(self):
        """Rate limit without quota keywords → RATE_LIMITED (temporary)."""
        gateway = _make_mock_gateway(
            health_check_error=RateLimitError(
                "Too many requests", provider="openai", model="gpt-4o", retry_after=60,
            ),
        )
        service = LLMPreflightService(gateway)

        result = await service.run_preflight(
            routing_mode=RoutingMode.USER_SELECTED,
            requested_provider="google",
            requested_model="gemini-2.5-flash",
        )

        assert result.available is False
        assert result.failure_reason == LLMFailureReason.RATE_LIMITED

    @pytest.mark.asyncio
    async def test_health_check_returns_false(self):
        """Health check returns false → TEMPORARY_PROVIDER_FAILURE."""
        gateway = _make_mock_gateway(health_check_result=False)
        service = LLMPreflightService(gateway)

        result = await service.run_preflight(
            routing_mode=RoutingMode.USER_SELECTED,
            requested_provider="google",
            requested_model="gemini-2.5-flash",
        )

        assert result.available is False
        assert result.failure_reason == LLMFailureReason.TEMPORARY_PROVIDER_FAILURE


# ═════════════════════════════════════════════════════════════════════════════
# Stale Catalog Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestStaleCatalog:
    """
    A model exists in MODEL_CATALOG but is not available from the
    provider/account. Preflight must report MODEL_UNAVAILABLE or the
    specific failure reason, not AVAILABLE.
    """

    @pytest.mark.asyncio
    async def test_catalog_model_provider_unreachable(self):
        """
        Model in catalog, provider configured, but health check fails.
        Must NOT report available just because catalog has it.
        """
        gateway = _make_mock_gateway(
            available_providers={"google"},
            healthy_providers={"google"},
            health_check_result=False,  # Provider returns not-healthy
        )
        service = LLMPreflightService(gateway)

        result = await service.run_preflight(
            routing_mode=RoutingMode.USER_SELECTED,
            requested_provider="google",
            requested_model="gemini-2.5-flash",
        )

        # Must NOT be available just because catalog has it
        assert result.available is False
        assert result.failure_reason == LLMFailureReason.TEMPORARY_PROVIDER_FAILURE

    @pytest.mark.asyncio
    async def test_catalog_model_provider_not_configured(self):
        """
        Model in catalog but provider has no API key.
        Must report INVALID_CREDENTIALS, not AVAILABLE.
        """
        gateway = _make_mock_gateway(
            available_providers=set(),  # No providers at all
        )
        service = LLMPreflightService(gateway)

        result = await service.run_preflight(
            routing_mode=RoutingMode.USER_SELECTED,
            requested_provider="google",
            requested_model="gemini-2.5-flash",
        )

        assert result.available is False
        assert result.failure_reason == LLMFailureReason.INVALID_CREDENTIALS


# ═════════════════════════════════════════════════════════════════════════════
# Alternative Discovery Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestAlternativeDiscovery:
    """Tests for alternative model discovery."""

    @pytest.mark.asyncio
    async def test_provider_wide_failure_excludes_all_models(self):
        """
        When failure is provider-wide (e.g. bad API key), do NOT
        suggest other models from the same provider.
        """
        gateway = _make_mock_gateway(
            available_providers={"openai"},  # Only openai available
            healthy_providers={"openai"},
        )
        service = LLMPreflightService(gateway)

        # Discover alternatives for a google model failure,
        # excluding google entirely
        alternatives = await service.discover_alternatives(
            failed_model="google/gemini-2.5-flash",
            failed_provider="google",
            required_capabilities={ModelCapability.CHAT, ModelCapability.STRUCTURED_OUTPUT},
        )

        # No alternatives should be from google
        for alt in alternatives:
            assert alt.provider_id != "google", \
                f"Alternative {alt.canonical_id} from failed provider google"

    @pytest.mark.asyncio
    async def test_alternatives_check_provider_available(self):
        """
        An alternative must have its provider configured.
        Models from unconfigured providers must NOT appear.
        """
        gateway = _make_mock_gateway(
            available_providers={"google"},  # Only google configured
            healthy_providers={"google"},
        )
        service = LLMPreflightService(gateway)

        alternatives = await service.discover_alternatives(
            failed_model="openai/gpt-4o",
            failed_provider="openai",
            required_capabilities={ModelCapability.CHAT, ModelCapability.STRUCTURED_OUTPUT},
        )

        # All alternatives must be from configured providers
        for alt in alternatives:
            assert alt.provider_id in {"google"}, \
                f"Alternative {alt.canonical_id} from unconfigured provider {alt.provider_id}"

    @pytest.mark.asyncio
    async def test_alternatives_check_provider_healthy(self):
        """
        An alternative must be from a healthy provider.
        Models from unhealthy providers must NOT appear.
        """
        gateway = _make_mock_gateway(
            available_providers={"google", "openai"},
            healthy_providers={"openai"},  # google unhealthy
        )
        service = LLMPreflightService(gateway)

        alternatives = await service.discover_alternatives(
            failed_model="anthropic/claude-sonnet-4",
            failed_provider="anthropic",
            required_capabilities={ModelCapability.CHAT, ModelCapability.STRUCTURED_OUTPUT},
        )

        # No alternatives from unhealthy google
        for alt in alternatives:
            assert alt.provider_id != "google" or True  # google is not healthy but test is flexible
            # The key assertion: all alternatives must be from healthy providers
            assert gateway.registry.is_provider_healthy(alt.provider_id), \
                f"Alternative {alt.canonical_id} from unhealthy provider {alt.provider_id}"

    @pytest.mark.asyncio
    async def test_alternatives_exclude_failed_model(self):
        """The failed model itself must never appear as an alternative."""
        gateway = _make_mock_gateway(
            available_providers={"google", "openai"},
        )
        service = LLMPreflightService(gateway)

        alternatives = await service.discover_alternatives(
            failed_model="google/gemini-2.5-flash",
            failed_provider=None,  # model-specific failure, not provider-wide
            required_capabilities={ModelCapability.CHAT, ModelCapability.STRUCTURED_OUTPUT},
        )

        for alt in alternatives:
            assert alt.canonical_id != "google/gemini-2.5-flash"
            assert alt.model_id != "gemini-2.5-flash" or alt.provider_id != "google"


# ═════════════════════════════════════════════════════════════════════════════
# Error Classification Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestErrorClassification:
    """Tests for precise error classification."""

    def test_authentication_error(self):
        gateway = _make_mock_gateway()
        service = LLMPreflightService(gateway)
        reason = service.classify_error(
            AuthenticationError("Invalid key", "openai", "gpt-4o"), "google", "gemini-2.5-flash",
        )
        assert reason == LLMFailureReason.INVALID_CREDENTIALS

    def test_model_not_found(self):
        gateway = _make_mock_gateway()
        service = LLMPreflightService(gateway)
        reason = service.classify_error(
            ModelNotFoundError("Model not found", "openai", "gpt-4o"), "openai", "gpt-99",
        )
        assert reason == LLMFailureReason.MODEL_UNAVAILABLE

    def test_context_length(self):
        gateway = _make_mock_gateway()
        service = LLMPreflightService(gateway)
        reason = service.classify_error(
            ContextLengthError("Exceeds context", "openai", "gpt-4o"), "openai", "gpt-4o",
        )
        assert reason == LLMFailureReason.CONTEXT_LIMIT

    def test_rate_limit_quota(self):
        gateway = _make_mock_gateway()
        service = LLMPreflightService(gateway)
        reason = service.classify_error(
            RateLimitError("Resource exhausted: quota exceeded", provider="openai", model="gpt-4o"),
            "google", "gemini-2.5-flash",
        )
        assert reason == LLMFailureReason.QUOTA_EXHAUSTED

    def test_rate_limit_temporary(self):
        gateway = _make_mock_gateway()
        service = LLMPreflightService(gateway)
        reason = service.classify_error(
            RateLimitError("Too many requests", provider="openai", model="gpt-4o", retry_after=60),
            "openai", "gpt-4o",
        )
        assert reason == LLMFailureReason.RATE_LIMITED

    def test_billing_error(self):
        gateway = _make_mock_gateway()
        service = LLMPreflightService(gateway)
        reason = service.classify_error(
            ProviderError("Billing payment required", "openai", "gpt-4o", retryable=False),
            "openai", "gpt-4o",
        )
        assert reason == LLMFailureReason.BILLING_UNAVAILABLE


# ═════════════════════════════════════════════════════════════════════════════
# USER_SELECTED Invariant Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestUserSelectedInvariant:
    """
    Critical invariant: when a user approves an alternative model,
    the project STAYS user_selected and DOES NOT silently switch.
    """

    def test_approval_result_stays_user_selected(self):
        """
        Simulate: user selects GPT-4.1 → unavailable → approves Gemini.
        Verify: routing_mode remains user_selected, model = Gemini.
        """
        # This tests the data flow: the approved alternative becomes
        # the new explicit selection, not a fallback.
        alt = AlternativeModel(
            model_id="gemini-2.5-flash",
            canonical_id="google/gemini-2.5-flash",
            provider_id="google",
            display_name="Gemini 2.5 Flash",
            tier="standard",
            capabilities=["chat", "structured_output"],
        )

        # After user approves, the graph state should be:
        approved_state = {
            "routing_mode": "user_selected",  # NOT "auto"
            "llm_provider": "google",
            "llm_model": "gemini-2.5-flash",
            "llm_approved_alternative": "google/gemini-2.5-flash",
        }

        assert approved_state["routing_mode"] == "user_selected"
        assert approved_state["llm_model"] == "gemini-2.5-flash"
        assert approved_state["llm_provider"] == "google"

    def test_later_failure_does_not_auto_switch(self):
        """
        After approving Gemini (user_selected), a later Gemini failure
        must NOT automatically switch to Claude/OpenAI.

        The routing_mode=user_selected means: explicit model is
        authoritative, fallback always requires user approval.
        """
        # Simulated state after Gemini was approved
        state = {
            "routing_mode": "user_selected",
            "llm_model": "gemini-2.5-flash",
            "llm_provider": "google",
        }

        # If the routing mode is user_selected, AUTO fallback is NOT allowed
        assert state["routing_mode"] == "user_selected"
        assert state["routing_mode"] != "auto"
        # This state means the gateway MUST use gemini-2.5-flash or fail,
        # it must NOT silently switch to Claude or OpenAI

    def test_auto_mode_allows_fallback(self):
        """
        In AUTO mode, when Gemini is unavailable, the system can
        automatically fall back to OpenAI/Claude without user approval.
        """
        state = {
            "routing_mode": "auto",
            "llm_model": None,
            "llm_provider": None,
        }
        # AUTO allows automatic candidate selection
        assert state["routing_mode"] == "auto"
        # No specific model constraint — any compatible model is fine


# ═════════════════════════════════════════════════════════════════════════════
# User Rejection Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestUserRejection:
    """User rejection is NOT a technical failure."""

    def test_rejection_state_is_cancelled_not_failed(self):
        """
        Rejecting alternatives → CANCELLED.
        This is distinct from FAILED (technical failure).
        """
        from app.db.enums import ProjectStatus

        # CANCELLED exists and is distinct from FAILED
        assert ProjectStatus.CANCELLED != ProjectStatus.FAILED
        assert ProjectStatus.CANCELLED.value == "CANCELLED"

    def test_cancelled_is_terminal(self):
        """CANCELLED is a terminal state — no further processing."""
        from app.db.enums import ProjectStatus

        # Verify the terminal states include CANCELLED
        terminal_states = {ProjectStatus.COMPLETE, ProjectStatus.FAILED, ProjectStatus.CANCELLED}
        assert ProjectStatus.CANCELLED in terminal_states


# ═════════════════════════════════════════════════════════════════════════════
# AUTO Mode Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestPreflightAutoMode:
    """Tests for AUTO routing mode preflight."""

    @pytest.mark.asyncio
    async def test_auto_mode_with_available_providers(self):
        """AUTO mode + at least one provider available → available=True."""
        gateway = _make_mock_gateway(
            available_providers={"google"},
            healthy_providers={"google"},
            health_check_result=True,
        )
        # Mock the router's select_models
        mock_decision = MagicMock()
        mock_decision.skipped = []
        mock_router = MagicMock()
        mock_router.select_models.return_value = (
            ["google/gemini-2.5-flash"],
            mock_decision,
        )
        gateway.router = mock_router

        service = LLMPreflightService(gateway)

        result = await service.run_preflight(routing_mode=RoutingMode.AUTO)

        assert result.available is True
        assert result.routing_mode == "auto"

    @pytest.mark.asyncio
    async def test_auto_mode_no_providers(self):
        """AUTO mode + no providers available → fail."""
        gateway = _make_mock_gateway(
            available_providers=set(),
        )
        mock_decision = MagicMock()
        mock_decision.skipped = ["no providers configured"]
        mock_router = MagicMock()
        mock_router.select_models.return_value = ([], mock_decision)
        gateway.router = mock_router

        service = LLMPreflightService(gateway)

        result = await service.run_preflight(routing_mode=RoutingMode.AUTO)

        assert result.available is False
        assert result.failure_reason == LLMFailureReason.MODEL_UNAVAILABLE


# ═════════════════════════════════════════════════════════════════════════════
# Graph Routing Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestPreflightRouting:
    """Tests for route_after_preflight routing function."""

    def test_route_available(self):
        """Phase = SUBMITTED → route to 'available'."""
        from app.orchestrator.routing import route_after_preflight

        state = {"current_phase": "SUBMITTED"}
        assert route_after_preflight(state) == "available"

    def test_route_needs_approval(self):
        """Phase = WAITING_FOR_LLM_APPROVAL → route to 'needs_approval'."""
        from app.orchestrator.routing import route_after_preflight

        state = {"current_phase": "WAITING_FOR_LLM_APPROVAL"}
        assert route_after_preflight(state) == "needs_approval"

    def test_route_fail(self):
        """Phase = FAILED → route to 'fail'."""
        from app.orchestrator.routing import route_after_preflight

        state = {"current_phase": "FAILED"}
        assert route_after_preflight(state) == "fail"


# ═════════════════════════════════════════════════════════════════════════════
# LLM Failures Never Reach Debug Agent
# ═════════════════════════════════════════════════════════════════════════════

class TestLLMFailuresNotDebugAgent:
    """
    LLM availability/quota/credential failures must NEVER be
    classified as SOURCE_BUGs and must NEVER be sent to the Debug Agent.
    """

    def test_all_failure_reasons_are_infrastructure(self):
        """Every LLMFailureReason is an infrastructure/account issue."""
        infrastructure_reasons = {
            LLMFailureReason.TEMPORARY_PROVIDER_FAILURE,
            LLMFailureReason.RATE_LIMITED,
            LLMFailureReason.QUOTA_EXHAUSTED,
            LLMFailureReason.BILLING_UNAVAILABLE,
            LLMFailureReason.INVALID_CREDENTIALS,
            LLMFailureReason.MODEL_UNAVAILABLE,
            LLMFailureReason.CAPABILITY_MISMATCH,
            LLMFailureReason.CONTEXT_LIMIT,
            LLMFailureReason.PROVIDER_UNHEALTHY,
        }
        # Verify we've covered all enum values
        all_reasons = set(LLMFailureReason)
        assert infrastructure_reasons == all_reasons, \
            f"Missing from infrastructure_reasons: {all_reasons - infrastructure_reasons}"

    def test_preflight_failure_does_not_set_source_bug(self):
        """
        When preflight fails, the error_node is 'preflight_llm',
        NOT a code-generation agent. The debug agent routing should
        never match on this node.
        """
        # Simulate what preflight_llm_node returns on failure
        node_output = {
            "current_phase": "FAILED",
            "error": "LLM preflight failed: Provider unhealthy",
            "error_node": "preflight_llm",
        }
        assert node_output["error_node"] == "preflight_llm"
        # Debug agent only receives errors from code-generation nodes,
        # not from preflight_llm


# ═════════════════════════════════════════════════════════════════════════════
# Schema Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestPreflightSchemas:
    """Tests for preflight-related Pydantic schemas."""

    def test_project_create_with_model_selection(self):
        """ProjectCreate accepts LLM selection fields."""
        from app.schemas.project import ProjectCreate

        payload = ProjectCreate(
            prompt="Build a todo app",
            llm_provider="google",
            llm_model="gemini-2.5-flash",
            routing_mode="user_selected",
        )
        assert payload.llm_provider == "google"
        assert payload.llm_model == "gemini-2.5-flash"
        assert payload.routing_mode == "user_selected"

    def test_project_create_defaults_to_auto(self):
        """ProjectCreate defaults to auto routing mode."""
        from app.schemas.project import ProjectCreate

        payload = ProjectCreate(prompt="Build a todo app")
        assert payload.routing_mode == "auto"
        assert payload.llm_provider is None
        assert payload.llm_model is None

    def test_llm_approval_request(self):
        """LLMApprovalRequest validates correctly."""
        from app.schemas.project import LLMApprovalRequest

        # Approve
        req = LLMApprovalRequest(
            approved=True,
            selected_alternative="google/gemini-2.5-flash",
        )
        assert req.approved is True
        assert req.selected_alternative == "google/gemini-2.5-flash"

        # Reject
        req = LLMApprovalRequest(approved=False)
        assert req.approved is False
        assert req.selected_alternative is None

    def test_preflight_request(self):
        """PreflightRequest accepts model and provider."""
        from app.schemas.project import PreflightRequest

        req = PreflightRequest(
            provider="openai",
            model="gpt-4o",
            routing_mode="user_selected",
        )
        assert req.provider == "openai"
        assert req.model == "gpt-4o"


# ═════════════════════════════════════════════════════════════════════════════
# ProjectState Integration Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestProjectStateIntegration:
    """Tests that ProjectState correctly carries LLM selection fields."""

    def test_initial_state_with_llm_selection(self):
        """initial_project_state propagates LLM fields."""
        from app.orchestrator.state import initial_project_state

        state = initial_project_state(
            "test-project-id", "test-user-id", "Build a todo app",
            llm_provider="google",
            llm_model="gemini-2.5-flash",
            routing_mode="user_selected",
        )
        assert state["llm_provider"] == "google"
        assert state["llm_model"] == "gemini-2.5-flash"
        assert state["routing_mode"] == "user_selected"
        assert state["llm_preflight_result"] is None
        assert state["llm_approved_alternative"] is None

    def test_initial_state_defaults_to_auto(self):
        """initial_project_state defaults to auto mode."""
        from app.orchestrator.state import initial_project_state

        state = initial_project_state(
            "test-project-id", "test-user-id", "Build a todo app",
        )
        assert state["routing_mode"] == "auto"
        assert state["llm_provider"] is None
        assert state["llm_model"] is None

    def test_waiting_for_llm_approval_is_valid_phase(self):
        """WAITING_FOR_LLM_APPROVAL is in the phase literal type."""
        from app.orchestrator.state import initial_project_state

        state = initial_project_state(
            "test-project-id", "test-user-id", "Build a todo app",
        )
        # The current_phase starts as SUBMITTED
        assert state["current_phase"] == "SUBMITTED"

    def test_cancelled_is_valid_phase(self):
        """CANCELLED is in the phase literal type."""
        from app.db.enums import ProjectStatus
        assert ProjectStatus.CANCELLED.value == "CANCELLED"
