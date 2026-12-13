"""
Browser Test Service — orchestrates the forgemind-browser Docker container
to run Playwright E2E verification against locally-started applications.

Architecture reference: Local Verification Pipeline

The browser container:
- Uses the forgemind-browser:latest image (Playwright + Chromium)
- Connects to the sandbox-net Docker network (to reach the app container)
- Receives test config as a JSON file on the shared project_workspaces volume
- Outputs structured JSON results to stdout
- Is destroyed after verification completes
- Has no access to the Docker socket, backend credentials, or host filesystem

Classification:
  BROWSER_PASS         — all tests passed, page loaded correctly
  BROWSER_APP_FAILURE  — the generated app has a bug (missing element, JS error, assertion fail)
  BROWSER_INFRA_FAILURE — Playwright/Docker/network infrastructure issue, NOT app's fault
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import get_settings

from app.services.workspace import workspace_mount

logger = logging.getLogger(__name__)

# ─── Classification Constants ────────────────────────────────────────────────
BROWSER_PASS = "BROWSER_PASS"
BROWSER_APP_FAILURE = "BROWSER_APP_FAILURE"
BROWSER_INFRA_FAILURE = "BROWSER_INFRA_FAILURE"

# Max infrastructure retries before giving up
MAX_INFRA_RETRIES = 2


@dataclass
class BrowserTestResult:
    """Structured result from browser E2E verification."""
    passed: bool = False
    classification: str = BROWSER_INFRA_FAILURE  # default to infra failure until proven otherwise
    url: str = ""
    smoke_test_passed: bool = False
    console_errors: list[str] = field(default_factory=list)
    page_title: str = ""
    has_visible_content: bool = False
    test_results: list[dict] = field(default_factory=list)
    error: str | None = None
    total_tests: int = 0
    passing_tests: int = 0
    failing_tests: int = 0
    duration_ms: float = 0.0
    container_stdout: str = ""
    screenshot_path: str | None = None
    infra_attempts: int = 0

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "classification": self.classification,
            "url": self.url,
            "smoke_test_passed": self.smoke_test_passed,
            "console_errors": self.console_errors,
            "page_title": self.page_title,
            "has_visible_content": self.has_visible_content,
            "test_results": self.test_results,
            "error": self.error,
            "total_tests": self.total_tests,
            "passing_tests": self.passing_tests,
            "failing_tests": self.failing_tests,
            "duration_ms": round(self.duration_ms, 1),
            "screenshot_path": self.screenshot_path,
            "infra_attempts": self.infra_attempts,
        }


async def run_browser_verification(
    project_id: str,
    local_url: str,
    *,
    acceptance_tests: list[dict] | None = None,
    app_container_name: str | None = None,
    internal_port: int | None = None,
) -> BrowserTestResult:
    """
    Spin up a forgemind-browser container, run Playwright verification,
    collect results, destroy container.

    Infrastructure failures (container crash, Playwright unavailable, Docker
    errors) are retried up to MAX_INFRA_RETRIES times. Application failures
    (assertion failed, selector missing) are NOT retried — they are real bugs.

    Args:
        project_id: UUID string for labeling/logging.
        local_url: The host-visible URL (http://localhost:PORT).
        acceptance_tests: Optional structured test steps from the Architect Agent.
        app_container_name: Docker container name of the running app.
        internal_port: The port the app listens on inside the container.

    Returns:
        BrowserTestResult with pass/fail, classification, test step results.
    """
    settings = get_settings()
    start = time.monotonic()

    # Build the URL the browser container will use.
    # The browser container is on sandbox-net, so it needs the Docker hostname.
    if app_container_name and internal_port:
        browser_url = f"http://{app_container_name}:{internal_port}"
    elif app_container_name:
        import re
        port_match = re.search(r":(\d+)", local_url)
        port = port_match.group(1) if port_match else "3000"
        browser_url = f"http://{app_container_name}:{port}"
    else:
        browser_url = local_url

    logger.info(
        "browser_test: project=%s browser_url=%s (host_url=%s)",
        project_id, browser_url, local_url,
    )

    # Screenshot directory on the shared volume — survives container deletion
    screenshot_dir = f"{settings.sandbox_workspace_root}/{project_id}/.browser_test"

    # Build test config
    test_config = {
        "url": browser_url,
        "timeout_ms": settings.browser_test_timeout * 1000,
        "tests": acceptance_tests or [],
        "screenshot_dir": screenshot_dir,
    }

    result = BrowserTestResult(url=local_url)
    last_infra_error = ""

    # Retry loop for infrastructure failures only
    for attempt in range(1, MAX_INFRA_RETRIES + 2):  # attempt 1, 2, 3
        result.infra_attempts = attempt

        attempt_result = await _run_single_browser_attempt(
            project_id=project_id,
            test_config=test_config,
            settings=settings,
        )

        # Merge attempt result into the main result
        result.passed = attempt_result.get("passed", False)
        result.classification = attempt_result.get("classification", BROWSER_INFRA_FAILURE)
        result.smoke_test_passed = attempt_result.get("smoke_test_passed", False)
        result.console_errors = attempt_result.get("console_errors", [])
        result.page_title = attempt_result.get("page_title", "")
        result.has_visible_content = attempt_result.get("has_visible_content", False)
        result.test_results = attempt_result.get("test_results", [])
        result.error = attempt_result.get("error")
        result.total_tests = attempt_result.get("total_tests", 0)
        result.passing_tests = attempt_result.get("passing_tests", 0)
        result.failing_tests = attempt_result.get("failing_tests", 0)
        result.container_stdout = attempt_result.get("container_stdout", "")
        result.screenshot_path = attempt_result.get("screenshot_path")

        # If it's not an infra failure, stop retrying
        if result.classification != BROWSER_INFRA_FAILURE:
            break

        # Infra failure — retry if attempts remain
        last_infra_error = result.error or "Unknown infra error"
        if attempt <= MAX_INFRA_RETRIES:
            logger.warning(
                "browser_test: project=%s INFRA_FAILURE attempt=%d/%d: %s — retrying",
                project_id, attempt, MAX_INFRA_RETRIES + 1, last_infra_error[:200],
            )
            await asyncio.sleep(2)  # Brief pause before retry

    result.duration_ms = (time.monotonic() - start) * 1000
    logger.info(
        "browser_test: project=%s result=%s classification=%s (%.0fms, %d/%d tests, %d attempts)",
        project_id,
        "PASS" if result.passed else "FAIL",
        result.classification,
        result.duration_ms,
        result.passing_tests,
        result.total_tests,
        result.infra_attempts,
    )
    return result


async def _run_single_browser_attempt(
    project_id: str,
    test_config: dict,
    settings: Any,
) -> dict:
    """
    Run a single browser verification attempt. Returns a dict with all result fields.
    Handles container lifecycle: create → run → wait → collect → destroy.
    """
    attempt_result: dict = {
        "passed": False,
        "classification": BROWSER_INFRA_FAILURE,
        "error": None,
        "container_stdout": "",
    }

    try:
        import docker

        loop = asyncio.get_running_loop()
        client = docker.DockerClient(
            base_url="unix:///var/run/docker.sock",
            version="auto",
        )

        # Write test config to the shared volume
        from app.services.workspace import artifact_path
        root = Path(settings.sandbox_workspace_root) / project_id
        config_dir = artifact_path(str(root), ".browser_test")
        config_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(str(config_dir), 0o1777)
        config_path = artifact_path(str(root), ".browser_test/test_config.json")
        config_path.write_text(json.dumps(test_config))
        os.chmod(str(config_path), 0o644)

        container_name = f"browser-{project_id[:12]}"

        # Remove stale browser container
        try:
            stale = await loop.run_in_executor(
                None, lambda: client.containers.get(container_name),
            )
            await loop.run_in_executor(
                None, lambda: stale.remove(force=True),
            )
        except Exception:
            pass

        # Ensure sandbox network exists
        network_name = settings.sandbox_network_name
        try:
            await loop.run_in_executor(
                None, lambda: client.networks.get(network_name),
            )
        except Exception:
            await loop.run_in_executor(
                None, lambda: client.networks.create(
                    name=network_name,
                    driver="bridge",
                    internal=False,
                ),
            )

        # Config path inside the container (on the shared volume)
        config_path_in_container = (
            f"{settings.sandbox_workspace_root}/{project_id}"
            f"/.browser_test/test_config.json"
        )

        logger.info(
            "browser_test: project=%s starting browser container (image=%s)",
            project_id, settings.browser_image,
        )

        # Run browser container
        # ENTRYPOINT is ["python3", "/verifier/browser_verifier.py"]
        # command is passed as the argument (config file path)
        container = await loop.run_in_executor(None, lambda: client.containers.run(
            image=settings.browser_image,
            command=config_path_in_container,  # Arg to ENTRYPOINT
            detach=True,
            remove=False,
            name=container_name,
            network=network_name,
            mem_limit="1g",
            nano_cpus=int(1.0 * 1e9),
            security_opt=["no-new-privileges"],
            cap_drop=["ALL"],
            pids_limit=512,
            mounts=[workspace_mount(settings.sandbox_workspace_root, project_id)],
            environment={
                "PLAYWRIGHT_BROWSERS_PATH": "/ms-playwright",
            },
            working_dir="/verifier",
        ))

        # Wait for the container to complete (with timeout)
        try:
            exit_info = await asyncio.wait_for(
                loop.run_in_executor(
                    None, lambda: container.wait(timeout=settings.browser_test_timeout + 30),
                ),
                timeout=settings.browser_test_timeout + 60,
            )
            exit_code = exit_info.get("StatusCode", -1)
        except (asyncio.TimeoutError, Exception) as exc:
            logger.error(
                "browser_test: project=%s container timed out: %s",
                project_id, exc,
            )
            try:
                await loop.run_in_executor(None, lambda: container.kill())
            except Exception:
                pass
            exit_code = -1

        # Collect stdout/stderr
        stdout = await loop.run_in_executor(
            None, lambda: container.logs(stdout=True, stderr=False),
        )
        stderr = await loop.run_in_executor(
            None, lambda: container.logs(stdout=False, stderr=True),
        )

        stdout_text = stdout.decode("utf-8", errors="replace") if isinstance(stdout, bytes) else str(stdout)
        stderr_text = stderr.decode("utf-8", errors="replace") if isinstance(stderr, bytes) else str(stderr)
        attempt_result["container_stdout"] = stdout_text

        # Parse JSON output
        if exit_code == 0 and stdout_text.strip():
            try:
                json_output = _extract_json(stdout_text)
                if json_output:
                    attempt_result["passed"] = json_output.get("passed", False)
                    attempt_result["classification"] = json_output.get("classification", BROWSER_INFRA_FAILURE)
                    attempt_result["smoke_test_passed"] = json_output.get("smoke_test_passed", False)
                    attempt_result["console_errors"] = json_output.get("console_errors", [])
                    attempt_result["page_title"] = json_output.get("page_title", "")
                    attempt_result["has_visible_content"] = json_output.get("has_visible_content", False)
                    attempt_result["test_results"] = json_output.get("test_results", [])
                    attempt_result["total_tests"] = json_output.get("total_tests", 0)
                    attempt_result["passing_tests"] = json_output.get("passing_tests", 0)
                    attempt_result["failing_tests"] = json_output.get("failing_tests", 0)
                    attempt_result["error"] = json_output.get("error")
                    attempt_result["screenshot_path"] = json_output.get("screenshot_path")
                else:
                    attempt_result["classification"] = BROWSER_INFRA_FAILURE
                    attempt_result["error"] = f"No JSON output from browser container. stdout: {stdout_text[:500]}"
            except json.JSONDecodeError as exc:
                attempt_result["classification"] = BROWSER_INFRA_FAILURE
                attempt_result["error"] = f"Invalid JSON from browser: {exc}. stdout: {stdout_text[:500]}"
        elif exit_code != 0:
            # Container crashed — check if it's infra or app
            # Python traceback in stderr = infra failure (verifier itself crashed)
            if "Traceback" in stderr_text or "ModuleNotFoundError" in stderr_text or "FileNotFoundError" in stderr_text:
                attempt_result["classification"] = BROWSER_INFRA_FAILURE
                attempt_result["error"] = f"Browser verifier crashed (exit={exit_code}). stderr: {stderr_text[:500]}"
            else:
                # Try to parse stdout — the verifier may have output valid JSON before crashing
                try:
                    json_output = _extract_json(stdout_text)
                    if json_output:
                        attempt_result["passed"] = json_output.get("passed", False)
                        attempt_result["classification"] = json_output.get("classification", BROWSER_APP_FAILURE)
                        attempt_result["error"] = json_output.get("error")
                    else:
                        attempt_result["classification"] = BROWSER_INFRA_FAILURE
                        attempt_result["error"] = f"Browser container exited with code {exit_code}. stderr: {stderr_text[:500]}"
                except Exception:
                    attempt_result["classification"] = BROWSER_INFRA_FAILURE
                    attempt_result["error"] = f"Browser container exited with code {exit_code}. stderr: {stderr_text[:500]}"

        # Cleanup browser container immediately
        try:
            await loop.run_in_executor(None, lambda: container.remove(force=True))
            logger.info("browser_test: project=%s browser container removed", project_id)
        except Exception:
            pass

        # Cleanup temp config (leave screenshot)
        try:
            config_path.unlink(missing_ok=True)
        except Exception:
            pass

    except ImportError as exc:
        attempt_result["classification"] = BROWSER_INFRA_FAILURE
        attempt_result["error"] = f"Docker SDK not available: {exc}"
    except Exception as exc:
        logger.exception(
            "browser_test: project=%s unexpected error: %s", project_id, exc,
        )
        attempt_result["classification"] = BROWSER_INFRA_FAILURE
        attempt_result["error"] = f"Browser test orchestration error: {exc}"

    return attempt_result


def _extract_json(text: str) -> dict | None:
    """Extract the last valid JSON object from mixed stdout output."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    lines = text.split("\n")
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i].strip()
        if line.startswith("{"):
            candidate = "\n".join(lines[i:])
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue

    return None
