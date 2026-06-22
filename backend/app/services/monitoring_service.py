"""
Monitoring Service — post-deployment health checks and smoke tests.

Architecture reference: Section 2.7 (Observability), Section 11 (Deployment)

Provides:
- HTTP health check against live deployment URL
- API contract smoke tests (optional — validates key endpoints)
- Latency measurement
- Structured result for the monitor_node in the orchestrator graph
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


async def run_health_checks(
    project_id: str,
    deployment_url: str,
    api_contract: dict | None = None,
) -> dict:
    """
    Perform deployment health checks against the live URL.

    Called by ``monitor_node`` in the orchestrator graph:

        from app.services.monitoring_service import run_health_checks
        result = await run_health_checks(
            project_id=project_id,
            deployment_url=deployment_url,
            api_contract=state.get("api_contract"),
        )

    Args:
        project_id: UUID str of the project being monitored.
        deployment_url: Live deployment URL (e.g. https://my-app.vercel.app).
        api_contract: Optional API contract dict with endpoint definitions
                      for smoke testing. Expected shape:
                      ``{"endpoints": [{"method": "GET", "path": "/", ...}]}``

    Returns:
        dict with keys:
        - is_healthy (bool): overall health status
        - issues (list[dict]): list of detected issues
        - latency_ms (float): response time of the root health check
        - status_code (int | None): HTTP status code from root check
        - smoke_tests_passed (int): number of smoke tests that passed
        - smoke_tests_failed (int): number of smoke tests that failed
    """
    import httpx

    issues: list[dict] = []
    status_code: int | None = None
    latency_ms: float = 0.0
    smoke_passed = 0
    smoke_failed = 0

    if not deployment_url:
        return {
            "is_healthy": False,
            "issues": [{"check": "root", "error": "No deployment URL provided"}],
            "latency_ms": 0.0,
            "status_code": None,
            "smoke_tests_passed": 0,
            "smoke_tests_failed": 0,
        }

    # Normalise URL
    base_url = deployment_url.rstrip("/")
    if not base_url.startswith("http"):
        base_url = f"https://{base_url}"

    # ── 1. Root health check ─────────────────────────────────────────────────
    try:
        async with httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=True,
        ) as client:
            start = time.monotonic()
            response = await client.get(base_url)
            latency_ms = (time.monotonic() - start) * 1000
            status_code = response.status_code

            if response.status_code >= 500:
                issues.append({
                    "check": "root",
                    "error": f"Root URL returned HTTP {response.status_code}",
                    "status_code": response.status_code,
                })
            elif response.status_code >= 400:
                # 4xx on root is a warning, not necessarily unhealthy
                # (e.g. API-only backends may return 404 on /)
                logger.info(
                    "monitor: project=%s root returned %d (non-fatal)",
                    project_id, response.status_code,
                )

            # ── 2. Smoke tests from API contract ─────────────────────────────
            if api_contract and isinstance(api_contract, dict):
                endpoints = api_contract.get("endpoints", [])
                for endpoint in endpoints[:10]:  # Cap at 10 smoke tests
                    result = await _smoke_test_endpoint(
                        client, base_url, endpoint, project_id,
                    )
                    if result["passed"]:
                        smoke_passed += 1
                    else:
                        smoke_failed += 1
                        issues.append(result)
            else:
                # No contract — try common health paths as fallback
                for path in ["/health", "/api/health", "/api/v1/health"]:
                    try:
                        r = await client.get(f"{base_url}{path}")
                        if r.status_code == 200:
                            smoke_passed += 1
                            break
                    except Exception:
                        continue

    except httpx.TimeoutException:
        latency_ms = 15_000.0
        issues.append({
            "check": "root",
            "error": f"Root URL timed out after 15s: {base_url}",
        })
    except httpx.ConnectError as exc:
        issues.append({
            "check": "root",
            "error": f"Connection failed: {exc}",
        })
    except Exception as exc:
        issues.append({
            "check": "root",
            "error": f"Unexpected error: {exc}",
        })
        logger.exception(
            "monitor: project=%s health check error: %s", project_id, exc,
        )

    # ── Determine overall health ─────────────────────────────────────────────
    # Healthy if: root responds with 2xx/3xx AND no critical smoke test failures
    has_critical_issues = any(
        i.get("check") == "root" for i in issues
    )
    is_healthy = (
        status_code is not None
        and status_code < 500
        and not has_critical_issues
    )

    logger.info(
        "monitor: project=%s url=%s healthy=%s status=%s latency=%.0fms "
        "smoke_passed=%d smoke_failed=%d issues=%d",
        project_id, base_url, is_healthy, status_code,
        latency_ms, smoke_passed, smoke_failed, len(issues),
    )

    return {
        "is_healthy": is_healthy,
        "issues": issues,
        "latency_ms": round(latency_ms, 1),
        "status_code": status_code,
        "smoke_tests_passed": smoke_passed,
        "smoke_tests_failed": smoke_failed,
    }


async def _smoke_test_endpoint(
    client: Any,
    base_url: str,
    endpoint: dict,
    project_id: str,
) -> dict:
    """
    Run a single smoke test against an API endpoint.

    Args:
        client: httpx.AsyncClient instance.
        base_url: Base deployment URL.
        endpoint: Endpoint definition from API contract.
                  Expected keys: method, path, expected_status (optional).
        project_id: For logging.

    Returns:
        dict with passed (bool), and error details if failed.
    """
    method = endpoint.get("method", "GET").upper()
    path = endpoint.get("path", "/")
    expected_status = endpoint.get("expected_status", 200)
    url = f"{base_url}{path}"

    try:
        response = await client.request(method, url, timeout=10.0)

        if response.status_code == expected_status:
            return {"passed": True, "check": f"smoke:{method} {path}"}

        # Allow 2xx range as acceptable even if expected_status differs
        if 200 <= response.status_code < 300:
            return {"passed": True, "check": f"smoke:{method} {path}"}

        return {
            "passed": False,
            "check": f"smoke:{method} {path}",
            "error": (
                f"Expected {expected_status}, got {response.status_code}"
            ),
            "status_code": response.status_code,
        }

    except Exception as exc:
        logger.debug(
            "monitor: project=%s smoke test %s %s failed: %s",
            project_id, method, path, exc,
        )
        return {
            "passed": False,
            "check": f"smoke:{method} {path}",
            "error": str(exc),
        }
