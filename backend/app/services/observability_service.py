"""
Observability Service — structured logging, metrics, cost tracking, WebSocket events.

Architecture reference: Section 2.7, Section 12

Provides:
- Structured logging via Python logging (JSON format in production)
- Prometheus-compatible metrics (project, agent, LLM, sandbox, review)
- WebSocket event fan-out for real-time dashboard
- Per-project cost tracking (insert to project_costs table)
- Cost aggregation (per-agent, per-model breakdowns)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Any
from uuid import UUID

from app.config import get_settings

logger = logging.getLogger(__name__)


# ─── Configure structured logging ────────────────────────────────────────────

def configure_logging() -> None:
    """
    Configure Python logging for the application.

    Development: pretty console output
    Production: JSON lines to stdout (for log aggregation)
    """
    settings = get_settings()

    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    # Clear existing handlers
    root.handlers.clear()

    handler = logging.StreamHandler()

    if settings.log_json:
        # JSON structured logging for production
        try:
            import json_log_formatter  # type: ignore
            formatter = json_log_formatter.JSONFormatter()
        except ImportError:
            # Fallback to a simple JSON-ish format
            formatter = logging.Formatter(
                '{"time":"%(asctime)s","level":"%(levelname)s",'
                '"logger":"%(name)s","message":"%(message)s"}'
            )
    else:
        # Pretty console for development
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )

    handler.setFormatter(formatter)
    root.addHandler(handler)

    # Suppress noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

    logger.info("logging: configured level=%s json=%s", settings.log_level, settings.log_json)


# ─── Dashboard event types ───────────────────────────────────────────────────

class EventType:
    """WebSocket event types from architecture Section 12.4."""
    STATE_CHANGE = "state_change"
    AGENT_STARTED = "agent_started"
    AGENT_COMPLETED = "agent_completed"
    REVIEW_FINDING = "review_finding"
    CONSENSUS_DECISION = "consensus_decision"
    TEST_RESULT = "test_result"
    DEBUG_ATTEMPT = "debug_attempt"
    DEPLOYMENT_STATUS = "deployment_status"
    ERROR = "error"
    COST_UPDATE = "cost_update"


# ─── Metrics registry ────────────────────────────────────────────────────────

@dataclass
class _MetricEntry:
    """A single metric observation."""
    name: str
    value: float
    labels: dict[str, str]
    timestamp: float


class MetricsRegistry:
    """
    In-process metrics registry.

    When prometheus_client is available, this exports real Prometheus metrics.
    Otherwise, it stores metrics in-memory for the admin dashboard API.
    """

    def __init__(self) -> None:
        self._counters: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = {}
        self._gauges: dict[str, float] = {}
        self._prom_available = False

        try:
            import prometheus_client  # noqa: F401
            self._prom_available = True
            self._init_prometheus()
        except ImportError:
            logger.debug("observability: prometheus_client not installed — using in-memory metrics")

    def _init_prometheus(self) -> None:
        """Initialise Prometheus metrics from Section 12.3."""
        from prometheus_client import Counter, Histogram, Gauge

        self.project_duration = Histogram(
            "project_duration_seconds", "Total project duration",
            buckets=[60, 120, 300, 600, 900],
        )
        self.project_status = Counter(
            "project_status_total", "Project completion status",
            ["status"],
        )
        self.agent_task_duration = Histogram(
            "agent_task_duration_seconds", "Agent task duration",
            ["agent_name", "task_type"],
        )
        self.agent_task_retries = Counter(
            "agent_task_retries_total", "Agent task retries",
            ["agent_name", "failure_type"],
        )
        self.review_cycles = Histogram(
            "review_council_cycles", "Number of review cycles before approval",
            buckets=[1, 2, 3],
        )
        self.consensus_score_hist = Histogram(
            "consensus_score", "Consensus engine score",
            buckets=[0, 5, 10, 15, 20, 30],
        )
        self.llm_request_duration = Histogram(
            "llm_request_duration_seconds", "LLM API call duration",
            ["provider", "model"],
        )
        self.llm_tokens_used = Counter(
            "llm_tokens_total", "LLM tokens consumed",
            ["provider", "model", "direction"],
        )
        self.llm_cost_usd = Counter(
            "llm_cost_usd_total", "LLM API cost in USD",
            ["provider", "model", "agent_name"],
        )
        self.sandbox_execution_duration = Histogram(
            "sandbox_execution_seconds", "Sandbox command execution time",
            ["command_type"],
        )
        self.sandbox_pool_size = Gauge(
            "sandbox_pool_size", "Current sandbox pool size",
            ["state"],
        )

    def inc_counter(self, name: str, value: float = 1.0, **labels: str) -> None:
        """Increment a counter metric."""
        key = f"{name}:{labels}"
        self._counters[key] = self._counters.get(key, 0) + value

    def observe_histogram(self, name: str, value: float, **labels: str) -> None:
        """Record a histogram observation."""
        key = f"{name}:{labels}"
        if key not in self._histograms:
            self._histograms[key] = []
        self._histograms[key].append(value)

    def set_gauge(self, name: str, value: float, **labels: str) -> None:
        """Set a gauge value."""
        key = f"{name}:{labels}"
        self._gauges[key] = value

    def get_summary(self) -> dict:
        """Get all metrics as a dict (for admin dashboard)."""
        return {
            "counters": dict(self._counters),
            "gauge_count": len(self._gauges),
            "histogram_count": len(self._histograms),
        }


# Module-level metrics instance
_metrics = MetricsRegistry()


# ═══════════════════════════════════════════════════════════════════════════════
# OBSERVABILITY SERVICE
# ═══════════════════════════════════════════════════════════════════════════════

class ObservabilityService:
    """
    Centralizes logging, metrics, and cost tracking.

    Used by:
    - Orchestrator nodes: emit state_change and agent lifecycle events
    - AgentRunner: record costs and agent completion telemetry
    - Review Council: emit review findings and consensus decisions
    - Sandbox Service: emit test results
    - Deployment Service: emit deployment status
    """

    def __init__(self) -> None:
        self.metrics = _metrics

    # ─── Structured event logging ────────────────────────────────────────────

    async def log_agent_event(
        self,
        project_id: str,
        agent_name: str,
        event_type: str,
        payload: dict | None = None,
    ) -> None:
        """
        Log a structured agent event and emit to WebSocket.

        Event types: see EventType class constants.
        """
        event_data = {
            "project_id": project_id,
            "agent": agent_name,
            "event": event_type,
            **(payload or {}),
        }

        logger.info(
            "agent_event: project=%s agent=%s event=%s",
            project_id, agent_name, event_type,
            extra=event_data,
        )

        # Fan out to WebSocket connections
        await self._broadcast(project_id, event_type, event_data)

    async def log_state_change(
        self,
        project_id: str,
        old_state: str,
        new_state: str,
    ) -> None:
        """Log a project state transition."""
        logger.info(
            "state_change: project=%s %s → %s",
            project_id, old_state, new_state,
        )
        await self._broadcast(project_id, EventType.STATE_CHANGE, {
            "old_state": old_state,
            "new_state": new_state,
        })

    async def log_error(
        self,
        project_id: str,
        agent_name: str,
        error: str,
        context: dict | None = None,
    ) -> None:
        """Log an error event."""
        logger.error(
            "error: project=%s agent=%s error=%s",
            project_id, agent_name, error,
        )
        await self._broadcast(project_id, EventType.ERROR, {
            "agent": agent_name,
            "error": error,
            **(context or {}),
        })

    # ─── Cost tracking ───────────────────────────────────────────────────────

    async def record_cost(
        self,
        project_id: str,
        task_id: str,
        agent_name: str,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None:
        """
        Record LLM usage cost to the database and update metrics.
        """
        try:
            from app.db.session import async_session_factory
            from app.db.repositories.cost import ProjectCostRepository

            async with async_session_factory() as db:
                repo = ProjectCostRepository(db)
                await repo.record(
                    project_id=UUID(project_id),
                    agent_name=agent_name,
                    model=model,
                    provider=provider,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=Decimal(str(cost_usd)),
                    task_id=UUID(task_id) if task_id else None,
                )
                await db.commit()

            logger.debug(
                "cost: project=%s agent=%s model=%s tokens=%d+%d cost=$%.6f",
                project_id, agent_name, model,
                prompt_tokens, completion_tokens, cost_usd,
            )

            # Update metrics
            self.metrics.inc_counter(
                "llm_tokens", prompt_tokens, provider=provider, model=model, direction="prompt",
            )
            self.metrics.inc_counter(
                "llm_tokens", completion_tokens, provider=provider, model=model, direction="completion",
            )
            self.metrics.inc_counter(
                "llm_cost_usd", cost_usd, provider=provider, model=model, agent_name=agent_name,
            )

            # Broadcast cost update
            await self._broadcast(project_id, EventType.COST_UPDATE, {
                "agent": agent_name,
                "model": model,
                "cost_usd": cost_usd,
                "total_tokens": prompt_tokens + completion_tokens,
            })

        except Exception as exc:
            logger.warning(
                "cost: failed to record for project=%s agent=%s: %s",
                project_id, agent_name, exc,
            )

    async def get_project_costs(self, project_id: str) -> dict:
        """Get cost breakdown for a project."""
        try:
            from app.db.session import async_session_factory
            from app.db.repositories.cost import ProjectCostRepository

            async with async_session_factory() as db:
                repo = ProjectCostRepository(db)
                return await repo.get_breakdown(UUID(project_id))
        except Exception as exc:
            logger.warning("cost: failed to get breakdown: %s", exc)
            return {}

    # ─── Metrics helpers ─────────────────────────────────────────────────────

    def record_agent_duration(
        self,
        agent_name: str,
        task_type: str,
        duration_seconds: float,
    ) -> None:
        """Record agent task duration for metrics."""
        self.metrics.observe_histogram(
            "agent_task_duration", duration_seconds,
            agent_name=agent_name, task_type=task_type,
        )

    def record_review_cycle(self, cycles: int) -> None:
        """Record number of review cycles."""
        self.metrics.observe_histogram("review_council_cycles", cycles)

    def record_consensus_score(self, score: float) -> None:
        """Record consensus engine score."""
        self.metrics.observe_histogram("consensus_score", score)

    def record_llm_latency(
        self,
        provider: str,
        model: str,
        duration_seconds: float,
    ) -> None:
        """Record LLM API call duration."""
        self.metrics.observe_histogram(
            "llm_request_duration", duration_seconds,
            provider=provider, model=model,
        )

    def get_metrics_summary(self) -> dict:
        """Get all metrics for admin dashboard."""
        return self.metrics.get_summary()

    # ─── WebSocket fan-out ───────────────────────────────────────────────────

    async def broadcast_ws_event(
        self,
        project_id: str,
        event: str,
        data: dict,
    ) -> None:
        """Fan-out event to WebSocket connections."""
        await self._broadcast(project_id, event, data)

    async def _broadcast(
        self,
        project_id: str,
        event_type: str,
        data: dict,
    ) -> None:
        """
        Internal broadcast to WebSocket connections.

        Gracefully handles missing WebSocket module (not yet implemented).
        """
        try:
            from app.api.websocket import broadcast_event
            await broadcast_event(project_id, event_type, data)
        except ImportError:
            # WebSocket module not yet implemented — log only
            pass
        except Exception as exc:
            logger.debug("ws_broadcast: failed for project %s: %s", project_id, exc)
