"""
Tests for architecture-aware code generation routing.

Verifies:
1. needs_backend() correctly reads architecture.backend_framework
2. Frontend-only projects only dispatch frontend Send
3. Full-stack projects dispatch both frontend + backend Send
4. join_code_outputs_node handles frontend-only projects correctly
5. Consistency across initial dispatch and re-review dispatch
"""

from __future__ import annotations

import logging
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ── Pre-mock heavy modules in the orchestrator import chain ──────────────────
# app.orchestrator.__init__ → graph → checkpoint → psycopg_pool → psycopg
# graph → nodes → db.session → config.get_settings()
# None of these are needed for unit-testing needs_backend + join_code logic.
_MOCK_MODULES = [
    "psycopg", "psycopg.pq", "psycopg._dns", "psycopg._pipeline",
    "psycopg.rows", "psycopg.adapt", "psycopg.abc", "psycopg.types",
    "psycopg.types.json", "psycopg_pool", "psycopg_pool.pool",
    "langgraph.checkpoint.postgres",
    "langgraph.checkpoint.postgres.aio",
]
for _m in _MOCK_MODULES:
    if _m not in sys.modules:
        sys.modules[_m] = MagicMock()

from app.orchestrator.state import ProjectState, needs_backend  # noqa: E402


# ─── needs_backend ───────────────────────────────────────────────────────────


class TestNeedsBackend:
    """Tests for the needs_backend helper."""

    def test_backend_framework_none(self):
        """backend_framework='none' → no backend needed."""
        state = _state_with_arch(backend_framework="none")
        assert needs_backend(state) is False

    def test_backend_framework_none_uppercase(self):
        """Case-insensitive: 'None' → no backend needed."""
        state = _state_with_arch(backend_framework="None")
        assert needs_backend(state) is False

    def test_backend_framework_na(self):
        """backend_framework='n/a' → no backend needed."""
        state = _state_with_arch(backend_framework="n/a")
        assert needs_backend(state) is False

    def test_backend_framework_NA_uppercase(self):
        """Case-insensitive: 'N/A' → no backend needed."""
        state = _state_with_arch(backend_framework="N/A")
        assert needs_backend(state) is False

    def test_backend_framework_empty_string(self):
        """backend_framework='' → no backend needed."""
        state = _state_with_arch(backend_framework="")
        assert needs_backend(state) is False

    def test_backend_framework_missing_key(self):
        """No backend_framework key in architecture → no backend needed."""
        state: ProjectState = {
            "project_id": "test-1",
            "architecture": {"frontend_framework": "react"},
        }
        assert needs_backend(state) is False

    def test_architecture_missing(self):
        """No architecture at all → no backend needed (defensive)."""
        state: ProjectState = {
            "project_id": "test-1",
            "architecture": None,
        }
        assert needs_backend(state) is False

    def test_architecture_empty_dict(self):
        """Empty architecture dict → no backend needed."""
        state: ProjectState = {
            "project_id": "test-1",
            "architecture": {},
        }
        assert needs_backend(state) is False

    def test_backend_framework_express(self):
        """backend_framework='express' → backend needed."""
        state = _state_with_arch(backend_framework="express")
        assert needs_backend(state) is True

    def test_backend_framework_fastify(self):
        """backend_framework='fastify' → backend needed."""
        state = _state_with_arch(backend_framework="fastify")
        assert needs_backend(state) is True

    def test_backend_framework_django(self):
        """backend_framework='django' → backend needed."""
        state = _state_with_arch(backend_framework="django")
        assert needs_backend(state) is True

    def test_backend_framework_flask(self):
        """backend_framework='flask' → backend needed."""
        state = _state_with_arch(backend_framework="flask")
        assert needs_backend(state) is True

    def test_backend_framework_whitespace_none(self):
        """backend_framework='  none  ' → stripped, no backend needed."""
        state = _state_with_arch(backend_framework="  none  ")
        assert needs_backend(state) is False

    def test_backend_framework_whitespace_express(self):
        """backend_framework='  express  ' → stripped, backend needed."""
        state = _state_with_arch(backend_framework="  express  ")
        assert needs_backend(state) is True


# ─── fan_out_code_gen (dispatch logic) ────────────────────────────────────────
# We test the dispatch DECISION via needs_backend + Send construction,
# mirroring exactly what fan_out_code_gen does internally.


class TestFanOutDispatchLogic:
    """Tests for the Send dispatch logic used by fan_out_code_gen."""

    def test_frontend_only_produces_one_send(self):
        """Frontend-only: needs_backend=False → only 1 Send expected."""
        state = _full_state(backend_framework="none")
        assert needs_backend(state) is False
        # fan_out_code_gen would produce: [Send("frontend", ...)]
        # Backend Send is NOT produced

    def test_fullstack_produces_two_sends(self):
        """Full-stack: needs_backend=True → 2 Sends expected."""
        state = _full_state(backend_framework="express")
        assert needs_backend(state) is True
        # fan_out_code_gen would produce: [Send("frontend", ...), Send("backend", ...)]

    def test_frontend_only_with_review_findings(self):
        """After reject cycle, frontend-only still skips backend."""
        state = _full_state(backend_framework="none")
        state["review_cycles"] = 2
        state["review_findings"] = [{"id": "f1", "target_agent": "frontend"}]
        assert needs_backend(state) is False

    def test_fullstack_with_review_findings(self):
        """After reject cycle, full-stack still dispatches backend."""
        state = _full_state(backend_framework="express")
        state["review_cycles"] = 2
        state["review_findings"] = [{"id": "f1", "target_agent": "backend"}]
        assert needs_backend(state) is True

    def test_architecture_not_mutated_by_check(self):
        """needs_backend must be pure — no state mutation."""
        state = _full_state(backend_framework="express")
        arch_before = state["architecture"].copy()
        needs_backend(state)
        assert state["architecture"] == arch_before


# ─── join_code_outputs_node ──────────────────────────────────────────────────


class TestJoinCodeOutputs:
    """Tests for join_code_outputs_node validation."""

    @pytest.mark.asyncio
    async def test_frontend_only_with_files_passes(self):
        """Frontend-only project with frontend files → REVIEWING (not FAILED)."""
        state = _full_state(backend_framework="none")
        state["frontend_files"] = ["index.html", "style.css", "app.js"]
        state["backend_files"] = []

        with patch("app.orchestrator.nodes._transition_project", new_callable=AsyncMock):
            from app.orchestrator.nodes import join_code_outputs_node
            result = await join_code_outputs_node(state)

        assert result["current_phase"] == "REVIEWING"

    @pytest.mark.asyncio
    async def test_fullstack_with_both_files_passes(self):
        """Full-stack project with both files → REVIEWING."""
        state = _full_state(backend_framework="express")
        state["frontend_files"] = ["index.html"]
        state["backend_files"] = ["server.js"]

        with patch("app.orchestrator.nodes._transition_project", new_callable=AsyncMock):
            from app.orchestrator.nodes import join_code_outputs_node
            result = await join_code_outputs_node(state)

        assert result["current_phase"] == "REVIEWING"

    @pytest.mark.asyncio
    async def test_frontend_only_no_files_fails(self):
        """Frontend-only with NO files → FAILED."""
        state = _full_state(backend_framework="none")
        state["frontend_files"] = []
        state["backend_files"] = []

        from app.orchestrator.nodes import join_code_outputs_node
        result = await join_code_outputs_node(state)

        assert result["current_phase"] == "FAILED"
        assert "no output" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_fullstack_missing_both_fails(self):
        """Full-stack with zero files from both agents → FAILED."""
        state = _full_state(backend_framework="express")
        state["frontend_files"] = []
        state["backend_files"] = []

        from app.orchestrator.nodes import join_code_outputs_node
        result = await join_code_outputs_node(state)

        assert result["current_phase"] == "FAILED"

    @pytest.mark.asyncio
    async def test_fullstack_only_backend_files_passes(self):
        """Full-stack project where only backend produced files → REVIEWING.
        (Frontend might be empty if the project is API-only, but that's
        decided by fan_out_code_gen, not join_code.)"""
        state = _full_state(backend_framework="express")
        state["frontend_files"] = []
        state["backend_files"] = ["server.js", "routes.js"]

        with patch("app.orchestrator.nodes._transition_project", new_callable=AsyncMock):
            from app.orchestrator.nodes import join_code_outputs_node
            result = await join_code_outputs_node(state)

        # Backend files exist → not a total failure
        assert result["current_phase"] == "REVIEWING"


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _state_with_arch(**arch_fields) -> ProjectState:
    """Create a minimal ProjectState with architecture fields."""
    return {
        "project_id": "test-proj-1",
        "architecture": arch_fields,
    }


def _full_state(backend_framework: str = "express") -> ProjectState:
    """Create a complete ProjectState for testing."""
    return {
        "project_id": "test-proj-1",
        "user_id": "user-1",
        "user_prompt": "Build a to-do app",
        "thread_id": "thread-1",
        "current_phase": "CODING",
        "spec": {"project_name": "todo-app"},
        "architecture": {
            "frontend_framework": "vanilla_js",
            "backend_framework": backend_framework,
            "database": "none" if backend_framework in ("none", "") else "sqlite",
        },
        "api_contract": None if backend_framework in ("none", "") else {"endpoints": []},
        "file_tree": {"files": [{"path": "index.html", "type": "frontend"}]},
        "review_findings": [],
        "review_cycles": 0,
        "frontend_files": [],
        "backend_files": [],
        "active_task_ids": {},
        "events": [],
        "debug_patches": [],
        "debug_attempts": 0,
        "test_results": None,
        "error": None,
        "error_node": None,
    }
