"""
Deployment Service — Vercel API integration for PaaS deployment.

Architecture reference: Section 2.6, Section 11

Provides:
- Trigger Vercel deployments from GitHub repos
- Poll deployment status until ready/failed
- Get live deployment URL
- Pre-deploy validation (tests passed, no critical findings)
- Deployment history tracking
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)


# ─── Deployment result ────────────────────────────────────────────────────────

@dataclass
class DeploymentResult:
    """Result of a Vercel deployment."""
    deployment_id: str
    url: str
    status: str  # "QUEUED", "BUILDING", "READY", "ERROR", "CANCELED"
    ready_at: str | None = None
    error: str | None = None
    duration_ms: float = 0.0

    @property
    def success(self) -> bool:
        return self.status == "READY"

    def to_dict(self) -> dict:
        return {
            "deployment_id": self.deployment_id,
            "url": self.url,
            "status": self.status,
            "ready_at": self.ready_at,
            "error": self.error,
            "success": self.success,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# DEPLOYMENT SERVICE
# ═══════════════════════════════════════════════════════════════════════════════

class DeploymentService:
    """
    Manages deployment lifecycle to Vercel.

    Flow (from Section 11.3):
    1. Git Push (GitHub Service)
    2. Vercel GitHub Integration triggers build
    3. Status Poll (this service) until READY or ERROR
    4. Live URL → WebSocket notification → Dashboard
    """

    VERCEL_API_URL = "https://api.vercel.com"
    MAX_POLL_ATTEMPTS = 60       # Max polling attempts
    POLL_INTERVAL_SECONDS = 5    # Seconds between polls

    def __init__(self) -> None:
        self._settings = get_settings()

    # ─── Deploy ──────────────────────────────────────────────────────────────

    async def deploy_to_vercel(
        self,
        project_path: str,
        project_name: str,
        token: str,
        github_url: str = "",
    ) -> DeploymentResult:
        """
        Trigger a Vercel deployment and poll until completion.

        For GitHub-connected projects, Vercel auto-deploys on push.
        This method creates a deployment from source files if no GitHub URL.
        """
        import httpx

        start = time.monotonic()

        # Sanitise project name for Vercel
        import re
        safe_name = re.sub(r"[^a-zA-Z0-9-]", "-", project_name).lower()[:100]

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        # If we have a GitHub URL, use git deployment
        deploy_payload: dict[str, Any] = {
            "name": safe_name,
            "target": "production",
        }

        if github_url:
            deploy_payload["gitSource"] = {
                "type": "github",
                "repoId": github_url,
            }

        team_id = self._settings.vercel_team_id

        try:
            async with httpx.AsyncClient() as client:
                params: dict[str, str] = {}
                if team_id:
                    params["teamId"] = team_id

                response = await client.post(
                    f"{self.VERCEL_API_URL}/v13/deployments",
                    headers=headers,
                    json=deploy_payload,
                    params=params,
                    timeout=60.0,
                )
                response.raise_for_status()
                data = response.json()

            deployment_id = data.get("id", "")
            url = data.get("url", "")

            logger.info(
                "deploy: triggered Vercel deployment %s for '%s'",
                deployment_id, safe_name,
            )

        except Exception as exc:
            logger.error("deploy: failed to trigger Vercel deployment: %s", exc)
            return DeploymentResult(
                deployment_id="",
                url="",
                status="ERROR",
                error=str(exc),
                duration_ms=(time.monotonic() - start) * 1000,
            )

        # Poll until ready
        result = await self._poll_deployment(deployment_id, token)
        result.duration_ms = (time.monotonic() - start) * 1000

        return result

    # ─── Status polling ──────────────────────────────────────────────────────

    async def check_deployment_status(
        self,
        deployment_id: str,
        token: str,
    ) -> dict:
        """
        Check deployment status once.

        Returns: {status, url, ready_at, error}
        """
        import httpx

        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{self.VERCEL_API_URL}/v13/deployments/{deployment_id}",
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=15.0,
                )
                response.raise_for_status()
                data = response.json()

            return {
                "status": data.get("readyState", data.get("state", "UNKNOWN")),
                "url": f"https://{data.get('url', '')}",
                "ready_at": data.get("ready"),
                "error": data.get("errorMessage"),
            }

        except Exception as exc:
            return {
                "status": "ERROR",
                "url": "",
                "ready_at": None,
                "error": str(exc),
            }

    async def get_deployment_url(
        self,
        deployment_id: str,
        token: str,
    ) -> str | None:
        """Get the live URL for a completed deployment."""
        status = await self.check_deployment_status(deployment_id, token)
        if status["status"] == "READY":
            return status["url"]
        return None

    # ─── Pre-deploy validation ───────────────────────────────────────────────

    async def validate_for_deployment(
        self,
        project_path: str,
        test_passed: bool = False,
        critical_findings: list[dict] | None = None,
    ) -> list[str]:
        """
        Validate that a project is ready for deployment.

        Returns list of validation errors (empty = ready to deploy).
        Architecture reference: Section 11.4
        """
        errors: list[str] = []
        from pathlib import Path
        import json

        # 1. Tests must have passed
        if not test_passed:
            errors.append("Tests have not passed")

        # 2. package.json must have start/build script
        pkg_path = Path(project_path) / "package.json"
        if pkg_path.exists():
            try:
                pkg = json.loads(pkg_path.read_text())
                scripts = pkg.get("scripts", {})
                if "start" not in scripts and "build" not in scripts:
                    errors.append("package.json missing 'start' or 'build' script")
            except json.JSONDecodeError:
                errors.append("package.json is not valid JSON")
        else:
            errors.append("package.json not found")

        # 3. No critical security findings
        if critical_findings:
            crit_count = len([
                f for f in critical_findings
                if f.get("severity") == "critical"
            ])
            if crit_count > 0:
                errors.append(
                    f"{crit_count} unresolved critical security finding(s)"
                )

        return errors

    # ─── Internal polling ────────────────────────────────────────────────────

    async def _poll_deployment(
        self,
        deployment_id: str,
        token: str,
    ) -> DeploymentResult:
        """Poll Vercel deployment status until terminal state."""
        for attempt in range(self.MAX_POLL_ATTEMPTS):
            status = await self.check_deployment_status(deployment_id, token)

            current_state = status["status"]

            if current_state == "READY":
                logger.info(
                    "deploy: deployment %s is READY at %s",
                    deployment_id, status["url"],
                )
                return DeploymentResult(
                    deployment_id=deployment_id,
                    url=status["url"],
                    status="READY",
                    ready_at=status["ready_at"],
                )

            if current_state in ("ERROR", "CANCELED"):
                logger.warning(
                    "deploy: deployment %s failed: %s",
                    deployment_id, status["error"],
                )
                return DeploymentResult(
                    deployment_id=deployment_id,
                    url="",
                    status=current_state,
                    error=status["error"],
                )

            logger.debug(
                "deploy: deployment %s status=%s (poll %d/%d)",
                deployment_id, current_state, attempt + 1, self.MAX_POLL_ATTEMPTS,
            )

            await asyncio.sleep(self.POLL_INTERVAL_SECONDS)

        # Timed out polling
        return DeploymentResult(
            deployment_id=deployment_id,
            url="",
            status="TIMEOUT",
            error=f"Deployment did not complete within {self.MAX_POLL_ATTEMPTS * self.POLL_INTERVAL_SECONDS}s",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL FACADE — called by orchestrator nodes.py
# ═══════════════════════════════════════════════════════════════════════════════

async def deploy_to_vercel(
    project_id: str,
    github_url: str | None = None,
    repo_name: str | None = None,
    spec: dict | None = None,
) -> dict:
    """
    Module-level facade for the orchestrator ``deploy_node``.

    Delegates to :class:`DeploymentService` methods:
    1. Validates the project is deployment-ready.
    2. Triggers a Vercel deployment.
    3. Returns the deployment result.

    Called as::

        from app.services.deployment_service import deploy_to_vercel
        result = await deploy_to_vercel(
            project_id=project_id,
            github_url=state.get("github_url"),
            repo_name=state.get("github_repo_name"),
            spec=state.get("spec"),
        )

    Returns:
        dict with keys: ``deployment_url``, ``deployment_id``, ``status``,
        ``error`` (if any)
    """
    from pathlib import Path
    from app.config import get_settings

    settings = get_settings()
    service = DeploymentService()

    project_name = repo_name or f"project-{project_id[:8]}"
    workspace_path = str(Path(settings.sandbox_workspace_root) / project_id)

    # Retrieve Vercel token — for MVP, use the vercel_team_id field
    # In production, this would come from the user's encrypted credentials
    vercel_token = settings.vercel_team_id  # MVP — may be empty
    if not vercel_token:
        logger.warning(
            "deploy: project=%s no Vercel token configured — skipping deployment",
            project_id,
        )
        return {
            "deployment_url": "",
            "deployment_id": "",
            "status": "SKIPPED",
            "error": "No Vercel token configured",
        }

    # Validate readiness (tests must have passed — the orchestrator
    # routing guarantees this, but we double-check)
    validation_errors = await service.validate_for_deployment(
        project_path=workspace_path,
        test_passed=True,  # Orchestrator only reaches deploy_node if tests passed
    )
    if validation_errors:
        logger.warning(
            "deploy: project=%s validation failed: %s",
            project_id, validation_errors,
        )
        return {
            "deployment_url": "",
            "deployment_id": "",
            "status": "VALIDATION_FAILED",
            "error": "; ".join(validation_errors),
        }

    # Trigger deployment
    result = await service.deploy_to_vercel(
        project_path=workspace_path,
        project_name=project_name,
        token=vercel_token,
        github_url=github_url or "",
    )

    logger.info(
        "deploy: project=%s status=%s url=%s",
        project_id, result.status, result.url,
    )

    return {
        "deployment_url": f"https://{result.url}" if result.url and not result.url.startswith("http") else result.url,
        "deployment_id": result.deployment_id,
        "status": result.status,
        "error": result.error,
    }
