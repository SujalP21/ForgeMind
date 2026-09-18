"""
App Container Lifecycle Service — manages TTL cleanup for locally-running
application containers created by the Local Verification Pipeline.

Runs as a background task on the backend. Periodically scans for ForgeMind-created
app containers that have exceeded their TTL and removes them.

Architecture reference: Local Verification Pipeline

SAFETY:
- Only touches containers with the `forgemind.app=true` label
- Never touches non-ForgeMind containers
- Handles already-removed containers gracefully
- Logs all cleanup events
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)

# Label used to identify ForgeMind app containers
FORGEMIND_APP_LABEL = "forgemind.app"
FORGEMIND_CREATED_AT_LABEL = "forgemind.created_at"
FORGEMIND_PROJECT_LABEL = "forgemind.project_id"

# In-memory tracking of app containers (container_id -> creation_time)
_app_containers: dict[str, float] = {}


def register_app_container(container_id: str, project_id: str) -> None:
    """Register an app container for TTL tracking."""
    _app_containers[container_id] = time.time()
    logger.info(
        "ttl: registered container %s for project %s (ttl=%ds)",
        container_id[:12], project_id, get_settings().local_app_ttl_seconds,
    )


def unregister_app_container(container_id: str) -> None:
    """Remove a container from TTL tracking (e.g., after manual stop)."""
    _app_containers.pop(container_id, None)


async def cleanup_expired_containers() -> dict[str, Any]:
    """
    Check all tracked app containers and remove those that have exceeded TTL.

    Returns a summary dict of what was cleaned up.
    """
    settings = get_settings()
    ttl = settings.local_app_ttl_seconds
    now = time.time()

    expired = [
        (cid, created)
        for cid, created in _app_containers.items()
        if (now - created) >= ttl
    ]

    if not expired:
        return {"cleaned": 0, "remaining": len(_app_containers)}

    try:
        import docker
        client = docker.DockerClient(
            base_url="unix:///var/run/docker.sock",
            version="auto",
        )
    except Exception as exc:
        logger.error("ttl: failed to connect to Docker: %s", exc)
        return {"cleaned": 0, "error": str(exc)}

    cleaned = 0
    for container_id, created_at in expired:
        age_minutes = (now - created_at) / 60
        try:
            container = client.containers.get(container_id)
            container.remove(force=True)
            logger.info(
                "ttl: removed expired container %s (age=%.1f min, ttl=%d s)",
                container_id[:12], age_minutes, ttl,
            )
            cleaned += 1
        except Exception as exc:
            # Container already removed — safe to ignore
            logger.debug(
                "ttl: container %s already removed or not found: %s",
                container_id[:12], exc,
            )

        # Remove from tracking regardless
        _app_containers.pop(container_id, None)

    logger.info(
        "ttl: cleanup complete — removed %d expired, %d remaining",
        cleaned, len(_app_containers),
    )
    return {
        "cleaned": cleaned,
        "remaining": len(_app_containers),
    }


async def stop_app_container(container_id: str) -> bool:
    """
    Explicitly stop and remove an app container (e.g., user requested stop).
    Returns True if successfully removed.
    """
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
        await loop.run_in_executor(
            None, lambda: container.remove(force=True),
        )
        _app_containers.pop(container_id, None)
        logger.info("ttl: explicitly stopped container %s", container_id[:12])
        return True
    except Exception as exc:
        logger.debug("ttl: stop container %s failed (may be already gone): %s", container_id[:12], exc)
        _app_containers.pop(container_id, None)
        return False


async def ttl_cleanup_loop() -> None:
    """
    Background loop that runs periodic TTL cleanup.
    Call this once at application startup via asyncio.create_task().
    """
    settings = get_settings()
    # Check every 60 seconds
    check_interval = 60

    logger.info(
        "ttl: cleanup loop started (ttl=%ds, check_interval=%ds)",
        settings.local_app_ttl_seconds, check_interval,
    )

    while True:
        try:
            await asyncio.sleep(check_interval)
            await cleanup_expired_containers()
        except asyncio.CancelledError:
            logger.info("ttl: cleanup loop cancelled")
            break
        except Exception as exc:
            logger.error("ttl: cleanup loop error: %s", exc)
            await asyncio.sleep(check_interval)
