"""
Health Check Service — HTTP health polling for locally-started applications.

Polls a local URL until the application responds with HTTP 200,
or times out. Used by the ``health_check_node`` in the orchestrator
to verify that the generated application starts successfully
inside its Docker sandbox container.

Architecture reference: Local Verification Pipeline
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)

# ─── Classification Constants ────────────────────────────────────────────────
HEALTH_PASS = "HEALTH_PASS"
HEALTH_APP_FAILURE = "HEALTH_APP_FAILURE"
HEALTH_INFRA_FAILURE = "HEALTH_INFRA_FAILURE"


@dataclass
class HealthCheckResult:
    """Structured result of an HTTP health check."""
    is_healthy: bool
    classification: str = HEALTH_PASS  # HEALTH_PASS | HEALTH_APP_FAILURE | HEALTH_INFRA_FAILURE
    status_code: int | None = None
    response_time_ms: float | None = None
    error: str | None = None
    attempts: int = 0
    total_time_ms: float = 0.0
    url: str = ""
    container_logs: str = ""  # Populated if process exited

    def to_dict(self) -> dict:
        return {
            "is_healthy": self.is_healthy,
            "classification": self.classification,
            "status_code": self.status_code,
            "response_time_ms": round(self.response_time_ms, 1) if self.response_time_ms else None,
            "error": self.error,
            "attempts": self.attempts,
            "total_time_ms": round(self.total_time_ms, 1),
            "url": self.url,
        }


async def check_app_health(
    local_url: str,
    *,
    timeout_seconds: int | None = None,
    poll_interval: float | None = None,
    expected_status: int = 200,
    container_id: str | None = None,
) -> HealthCheckResult:
    """
    Poll ``local_url`` until it responds with HTTP ``expected_status`` or timeout.

    The poll loop uses exponential back-off between connection-refused retries
    (starting at ``poll_interval``, capped at 3s) so a slow-starting server
    isn't hammered with requests.

    Args:
        local_url: The full URL to poll (e.g. http://localhost:12345).
        timeout_seconds: Max wait time. Defaults to config value.
        poll_interval: Initial seconds between polls. Defaults to config value.
        expected_status: HTTP status code that indicates success.
        container_id: If provided, check container status on failure for logs.

    Returns:
        HealthCheckResult with is_healthy=True if response received in time.
    """
    settings = get_settings()
    timeout = timeout_seconds or settings.local_app_startup_timeout
    interval = poll_interval or settings.local_app_health_poll_interval

    import httpx

    start = time.monotonic()
    attempts = 0
    last_error = ""
    last_status = None

    async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as client:
        while (time.monotonic() - start) < timeout:
            attempts += 1
            try:
                resp = await client.get(local_url)
                last_status = resp.status_code
                elapsed_ms = (time.monotonic() - start) * 1000

                if resp.status_code == expected_status or (200 <= resp.status_code < 400):
                    logger.info(
                        "health_check: %s responded %d after %d attempts (%.0fms)",
                        local_url, resp.status_code, attempts, elapsed_ms,
                    )
                    return HealthCheckResult(
                        is_healthy=True,
                        classification=HEALTH_PASS,
                        status_code=resp.status_code,
                        response_time_ms=elapsed_ms,
                        attempts=attempts,
                        total_time_ms=elapsed_ms,
                        url=local_url,
                    )

                # Got a response but not a success status
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                logger.debug(
                    "health_check: %s returned %d (attempt %d)",
                    local_url, resp.status_code, attempts,
                )

            except httpx.ConnectError:
                last_error = "Connection refused"
                logger.debug(
                    "health_check: %s connection refused (attempt %d)",
                    local_url, attempts,
                )
            except httpx.ConnectTimeout:
                last_error = "Connection timeout"
            except Exception as exc:
                last_error = str(exc)
                logger.debug(
                    "health_check: %s error: %s (attempt %d)",
                    local_url, exc, attempts,
                )

            # Check if container is still running (early exit if crashed)
            if container_id and attempts > 2:
                container_running = await _check_container_running(container_id)
                if not container_running:
                    logs = await _get_container_logs(container_id)
                    elapsed_ms = (time.monotonic() - start) * 1000
                    logger.error(
                        "health_check: container %s exited while polling %s",
                        container_id[:12], local_url,
                    )
                    return HealthCheckResult(
                        is_healthy=False,
                        classification=HEALTH_APP_FAILURE,
                        error=f"Container exited. Last error: {last_error}",
                        attempts=attempts,
                        total_time_ms=elapsed_ms,
                        url=local_url,
                        container_logs=logs,
                    )

            # Back-off: start at interval, cap at 3s
            wait = min(interval * (1.2 ** min(attempts, 10)), 3.0)
            await asyncio.sleep(wait)

    elapsed_ms = (time.monotonic() - start) * 1000
    logger.error(
        "health_check: %s timed out after %d attempts (%.0fms): %s",
        local_url, attempts, elapsed_ms, last_error,
    )
    # Determine classification: if container is still running but not responding,
    # it's an app failure (app didn't bind port / wrong port). If we never connected
    # at all and container is gone, could be either.
    classification = HEALTH_APP_FAILURE
    if container_id:
        still_running = await _check_container_running(container_id)
        if not still_running:
            classification = HEALTH_APP_FAILURE  # Container crashed
    
    return HealthCheckResult(
        is_healthy=False,
        classification=classification,
        status_code=last_status,
        error=f"Startup timeout ({timeout}s). Last: {last_error}",
        attempts=attempts,
        total_time_ms=elapsed_ms,
        url=local_url,
    )


async def _check_container_running(container_id: str) -> bool:
    """Check if a Docker container is still running."""
    try:
        import docker
        loop = asyncio.get_running_loop()
        client = docker.DockerClient(
            base_url="unix:///var/run/docker.sock",
            version="auto",
        )
        container = await loop.run_in_executor(
            None, lambda: client.containers.get(container_id),
        )
        return container.status == "running"
    except Exception:
        return False


async def _get_container_logs(container_id: str, tail: int = 100) -> str:
    """Get recent logs from a Docker container."""
    try:
        import docker
        loop = asyncio.get_running_loop()
        client = docker.DockerClient(
            base_url="unix:///var/run/docker.sock",
            version="auto",
        )
        container = await loop.run_in_executor(
            None, lambda: client.containers.get(container_id),
        )
        logs = await loop.run_in_executor(
            None, lambda: container.logs(tail=tail, timestamps=False),
        )
        return logs.decode("utf-8", errors="replace") if isinstance(logs, bytes) else str(logs)
    except Exception as exc:
        return f"Failed to get logs: {exc}"
