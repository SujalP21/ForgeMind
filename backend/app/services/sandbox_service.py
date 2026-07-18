"""
Sandbox Service — Docker container lifecycle for code execution.

Architecture reference: Section 2.4, Section 8

Provides:
- Isolated Docker container management per project
- Command execution with timeout and resource limits
- Container pool with warm containers for fast startup
- npm install, test, build wrappers
- Security constraints (network isolation, non-root, memory/CPU caps)
- Automatic cleanup of idle containers
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)


# ─── Execution result ────────────────────────────────────────────────────────

@dataclass
class SandboxResult:
    """Standardised result from sandbox command execution."""
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool = False
    command: str = ""

    @property
    def success(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def to_dict(self) -> dict:
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": round(self.duration_ms, 1),
            "timed_out": self.timed_out,
            "success": self.success,
        }


# ─── Container info ──────────────────────────────────────────────────────────

@dataclass
class ContainerInfo:
    """Tracks a live sandbox container."""
    container_id: str
    project_id: str
    created_at: float = field(default_factory=time.monotonic)
    last_used: float = field(default_factory=time.monotonic)
    is_active: bool = True


# ─── Pool configuration ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class PoolConfig:
    """Sandbox container pool settings from architecture Section 8.3."""
    min_idle: int = 2
    max_total: int = 10
    idle_timeout_seconds: int = 300
    base_image: str = "multi-agent-sandbox:latest"


# ═══════════════════════════════════════════════════════════════════════════════
# SANDBOX SERVICE
# ═══════════════════════════════════════════════════════════════════════════════

class SandboxService:
    """
    Manages isolated Docker containers for code execution.

    Security constraints (from Section 8.4):
    - Network isolation: Docker network 'none' (except npm registry proxy)
    - Filesystem: bind-mount only the project directory to /workspace
    - Resource limits: --memory=512m --cpus=1
    - User: non-root (sandbox user) inside container
    - Timeout: kill after configured seconds
    - No privileges: --security-opt=no-new-privileges
    - Dependencies: npm install --ignore-scripts
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._pool_config = PoolConfig(
            base_image=self._settings.sandbox_image,
        )
        # Active containers keyed by project_id
        self._containers: dict[str, ContainerInfo] = {}
        self._docker = None

    def _get_docker_client(self) -> Any:
        """Lazily initialise Docker client."""
        if self._docker is None:
            try:
                import docker
                self._docker = docker.from_env()
                logger.info("sandbox: Docker client initialised")
            except ImportError:
                logger.error(
                    "sandbox: 'docker' package not installed. "
                    "Install with: pip install docker"
                )
                raise RuntimeError("Docker SDK not available")
            except Exception as exc:
                logger.error("sandbox: failed to connect to Docker daemon: %s", exc)
                raise RuntimeError(f"Docker daemon not reachable: {exc}")
        return self._docker

    # ─── Container lifecycle ─────────────────────────────────────────────────

    async def create_container(self, project_id: str) -> str:
        """
        Create and start a sandbox container for a project.

        Returns container_id string.
        """
        # Reuse existing container if one exists for this project
        if project_id in self._containers:
            info = self._containers[project_id]
            info.last_used = time.monotonic()
            logger.debug("sandbox: reusing container %s for project %s", info.container_id, project_id)
            return info.container_id

        if len(self._containers) >= self._pool_config.max_total:
            # Clean up idle containers to make room
            cleaned = await self.cleanup_idle(max_idle_seconds=60)
            if len(self._containers) >= self._pool_config.max_total:
                raise RuntimeError(
                    f"sandbox: pool exhausted ({self._pool_config.max_total} containers). "
                    f"Cleaned {cleaned} idle containers but pool is still full."
                )

        client = self._get_docker_client()
        workspace_root = self._settings.sandbox_workspace_root
        project_path = str(Path(workspace_root) / project_id)

        # Ensure project directory exists
        Path(project_path).mkdir(parents=True, exist_ok=True)

        loop = asyncio.get_running_loop()
        container = await loop.run_in_executor(None, lambda: client.containers.run(
            image=self._pool_config.base_image,
            command="tail -f /dev/null",  # Keep container alive
            detach=True,
            remove=False,
            name=f"sandbox-{project_id[:12]}",
            mem_limit=f"{self._settings.sandbox_max_memory_mb}m",
            nano_cpus=int(self._settings.sandbox_max_cpu_percent / 100.0 * 1e9),
            network_mode="none",
            security_opt=["no-new-privileges"],
            user="sandbox",
            volumes={
                project_path: {"bind": "/workspace", "mode": "rw"},
            },
            working_dir="/workspace",
            environment={
                "NODE_ENV": "development",
                "CI": "true",
            },
        ))

        container_id = container.id
        self._containers[project_id] = ContainerInfo(
            container_id=container_id,
            project_id=project_id,
        )

        logger.info(
            "sandbox: created container %s for project %s (image=%s)",
            container_id[:12], project_id, self._pool_config.base_image,
        )
        return container_id

    async def execute(
        self,
        container_id: str,
        command: str,
        timeout: int | None = None,
    ) -> SandboxResult:
        """
        Execute a command inside the sandbox container.

        Returns SandboxResult with exit_code, stdout, stderr, timing.
        """
        client = self._get_docker_client()
        resolved_timeout = timeout or self._settings.sandbox_timeout_seconds

        start = time.monotonic()
        timed_out = False

        try:
            loop = asyncio.get_running_loop()
            container = await loop.run_in_executor(
                None, lambda: client.containers.get(container_id),
            )

            # Execute with timeout
            exec_result = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: container.exec_run(
                        cmd=["sh", "-c", command],
                        workdir="/workspace",
                        user="sandbox",
                        demux=True,
                    ),
                ),
                timeout=resolved_timeout,
            )

            exit_code = exec_result.exit_code
            stdout_raw, stderr_raw = exec_result.output
            stdout = (stdout_raw or b"").decode("utf-8", errors="replace")
            stderr = (stderr_raw or b"").decode("utf-8", errors="replace")

        except asyncio.TimeoutError:
            timed_out = True
            exit_code = -1
            stdout = ""
            stderr = f"Command timed out after {resolved_timeout}s"
            logger.warning(
                "sandbox: command timed out in container %s: %s",
                container_id[:12], command,
            )

        except Exception as exc:
            exit_code = -1
            stdout = ""
            stderr = str(exc)
            logger.error(
                "sandbox: execution error in container %s: %s",
                container_id[:12], exc,
            )

        elapsed = (time.monotonic() - start) * 1000

        # Update last_used for the container
        for info in self._containers.values():
            if info.container_id == container_id:
                info.last_used = time.monotonic()
                break

        result = SandboxResult(
            exit_code=exit_code,
            stdout=stdout[:50_000],   # Cap output to prevent memory issues
            stderr=stderr[:50_000],
            duration_ms=elapsed,
            timed_out=timed_out,
            command=command,
        )

        logger.info(
            "sandbox: executed '%s' in %s — exit=%d duration=%.0fms",
            command[:60], container_id[:12], exit_code, elapsed,
        )

        return result

    # ─── Convenience wrappers ────────────────────────────────────────────────

    async def install_dependencies(self, container_id: str) -> SandboxResult:
        """Run npm install --ignore-scripts inside the sandbox."""
        return await self.execute(container_id, "npm install --ignore-scripts")

    async def run_tests(self, container_id: str) -> SandboxResult:
        """Run test suite inside the sandbox with coverage."""
        return await self.execute(container_id, "npm test -- --coverage --watchAll=false")

    async def run_build(self, container_id: str) -> SandboxResult:
        """Run production build inside the sandbox."""
        return await self.execute(container_id, "npm run build")

    async def run_lint(self, container_id: str) -> SandboxResult:
        """Run linter inside the sandbox."""
        return await self.execute(container_id, "npx eslint . --ext .js,.jsx,.ts,.tsx 2>&1 || true")

    # ─── Container cleanup ───────────────────────────────────────────────────

    async def destroy_container(self, container_id: str) -> None:
        """Stop and remove a sandbox container."""
        client = self._get_docker_client()

        try:
            loop = asyncio.get_running_loop()
            container = await loop.run_in_executor(
                None, lambda: client.containers.get(container_id),
            )
            await loop.run_in_executor(None, lambda: container.stop(timeout=5))
            await loop.run_in_executor(None, lambda: container.remove(force=True))

            logger.info("sandbox: destroyed container %s", container_id[:12])
        except Exception as exc:
            logger.warning(
                "sandbox: failed to destroy container %s: %s",
                container_id[:12], exc,
            )

        # Remove from tracking
        to_remove = [
            pid for pid, info in self._containers.items()
            if info.container_id == container_id
        ]
        for pid in to_remove:
            del self._containers[pid]

    async def destroy_project_container(self, project_id: str) -> None:
        """Destroy the container for a specific project."""
        info = self._containers.get(project_id)
        if info:
            await self.destroy_container(info.container_id)

    async def cleanup_idle(self, max_idle_seconds: int = 300) -> int:
        """Destroy containers idle for longer than max_idle_seconds."""
        now = time.monotonic()
        idle_projects: list[str] = []

        for project_id, info in self._containers.items():
            idle_duration = now - info.last_used
            if idle_duration > max_idle_seconds:
                idle_projects.append(project_id)

        for pid in idle_projects:
            info = self._containers.get(pid)
            if info:
                await self.destroy_container(info.container_id)

        if idle_projects:
            logger.info("sandbox: cleaned up %d idle containers", len(idle_projects))

        return len(idle_projects)

    # ─── Pool status ─────────────────────────────────────────────────────────

    def get_pool_status(self) -> dict:
        """Get sandbox pool status for observability."""
        return {
            "active_containers": len(self._containers),
            "max_total": self._pool_config.max_total,
            "base_image": self._pool_config.base_image,
            "containers": [
                {
                    "project_id": info.project_id,
                    "container_id": info.container_id[:12],
                    "idle_seconds": round(time.monotonic() - info.last_used, 1),
                }
                for info in self._containers.values()
            ],
        }


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL FACADE — called by orchestrator nodes.py
# ═══════════════════════════════════════════════════════════════════════════════

async def run_test_suite(
    project_id: str,
    frontend_files: list[str] | None = None,
    backend_files: list[str] | None = None,
) -> dict:
    """
    Module-level facade for the orchestrator ``test_execution_node``.

    Delegates to :class:`SandboxService` methods:
    1. Creates (or reuses) a container for the project.
    2. Installs dependencies.
    3. Runs the test suite.
    4. Parses raw output into a ``TestResult``-compatible dict.
    5. Cleans up the container.

    Called as::

        from app.services.sandbox_service import run_test_suite
        test_results = await run_test_suite(
            project_id=project_id,
            frontend_files=state.get("frontend_files", []),
            backend_files=state.get("backend_files", []),
        )

    Returns:
        dict matching ``TestResult`` TypedDict:
        ``{passed, total, passing, failing, coverage_pct, failures, raw_output}``
    """
    sandbox = SandboxService()
    container_id = await sandbox.create_container(project_id)

    try:
        # Install dependencies first
        install_result = await sandbox.install_dependencies(container_id)
        if not install_result.success:
            logger.warning(
                "sandbox: project=%s npm install failed (exit=%d), running tests anyway",
                project_id, install_result.exit_code,
            )

        # Run test suite
        test_result = await sandbox.run_tests(container_id)
        return _parse_test_output(test_result)

    finally:
        await sandbox.destroy_container(container_id)


def _parse_test_output(result: SandboxResult) -> dict:
    """
    Parse raw ``npm test`` output into a ``TestResult``-compatible dict.

    Handles common test runner formats (Jest, Vitest, Mocha).
    Falls back to exit-code-based pass/fail if output parsing fails.
    """
    import re

    raw = result.stdout + "\n" + result.stderr
    passed = result.success
    total = 0
    passing = 0
    failing = 0
    coverage_pct: float | None = None
    failures: list[dict] = []

    # ── Jest / Vitest output parsing ─────────────────────────────────────
    # Pattern: "Tests:  3 passed, 1 failed, 4 total"
    tests_match = re.search(
        r"Tests:\s+(?:(\d+)\s+passed)?[,\s]*(?:(\d+)\s+failed)?[,\s]*(\d+)\s+total",
        raw,
    )
    if tests_match:
        passing = int(tests_match.group(1) or 0)
        failing = int(tests_match.group(2) or 0)
        total = int(tests_match.group(3) or 0)
        passed = failing == 0 and result.exit_code == 0
    else:
        # Pattern: "X passing" / "Y failing" (Mocha-style)
        passing_match = re.search(r"(\d+)\s+passing", raw)
        failing_match = re.search(r"(\d+)\s+failing", raw)
        if passing_match:
            passing = int(passing_match.group(1))
        if failing_match:
            failing = int(failing_match.group(1))
        total = passing + failing
        if total > 0:
            passed = failing == 0 and result.exit_code == 0

    # ── Coverage parsing ─────────────────────────────────────────────────
    # Pattern: "All files  |  85.71 |" or "Statements   : 85.71%"
    cov_match = re.search(
        r"(?:All files|Statements)\s*[|:]\s*([\d.]+)\s*%?",
        raw,
    )
    if cov_match:
        try:
            coverage_pct = float(cov_match.group(1))
        except ValueError:
            pass

    # ── Failure detail extraction ────────────────────────────────────────
    # Pattern: "FAIL src/App.test.js" or "● test name"
    fail_blocks = re.findall(r"FAIL\s+(\S+)", raw)
    fail_names = re.findall(r"●\s+(.+?)(?:\n|$)", raw)

    for i, name in enumerate(fail_names[:20]):  # Cap at 20
        failures.append({
            "test_name": name.strip(),
            "error": "",
            "file": fail_blocks[i] if i < len(fail_blocks) else "",
            "line": 0,
        })

    # If we detected failures from exit code but couldn't parse names
    if failing > 0 and not failures:
        failures.append({
            "test_name": "unknown",
            "error": "Test runner reported failures (see raw_output)",
            "file": "",
            "line": 0,
        })

    return {
        "passed": passed,
        "total": total if total > 0 else (1 if passed else 0),
        "passing": passing,
        "failing": failing,
        "coverage_pct": coverage_pct,
        "failures": failures,
        "raw_output": raw[:50_000],  # Cap output size
    }
