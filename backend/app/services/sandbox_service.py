"""
Sandbox Service — Docker container lifecycle for code execution.

Architecture reference: Section 2.4, Section 8

Provides:
- Isolated Docker container management per project
- Command execution with timeout and resource limits
- Multi-phase pipeline: INSTALL → TEST → BUILD (stop-on-failure)
- Language-agnostic runner dispatch (Node, Python, Java/Maven, Gradle)
- Dependency caching via manifest/lockfile fingerprinting
- Security constraints (dedicated network, non-root, cap-drop, memory/CPU caps)
- Automatic cleanup of idle containers
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.services.sandbox_runners import (
    BaseRunner,
    DependencyFingerprint,
    ExecutionPhase,
    PhaseCommand,
    compute_fingerprint,
    detect_runner,
)

from app.services.workspace import workspace_mount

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
    phase: str = ""  # ExecutionPhase value: "INSTALL" | "TEST" | "BUILD"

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
            "phase": self.phase,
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


@dataclass
class AppContainerInfo:
    """Tracks a running application container with port mapping."""
    container_id: str
    project_id: str
    container_name: str
    internal_port: int
    host_port: int
    local_url: str
    start_command: str
    started_at: float = field(default_factory=time.monotonic)
    ttl_seconds: int = 1800  # 30 min default

    def to_dict(self) -> dict:
        return {
            "container_id": self.container_id[:12],
            "project_id": self.project_id,
            "container_name": self.container_name,
            "internal_port": self.internal_port,
            "host_port": self.host_port,
            "local_url": self.local_url,
            "start_command": self.start_command,
        }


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
    - Network: Dedicated Docker bridge network ``sandbox-net``
      (containers can reach package registries but are isolated from
      the host network and from each other).
    - Capabilities: ``cap_drop=ALL`` — no Linux capabilities.
    - Filesystem: shared named volume for project workspace only.
    - Resource limits: memory cap, CPU cap, PID limit.
    - User: non-root (sandbox_user) inside container.
    - Timeout: per-phase kill after configured seconds.
    - No privileges: --security-opt=no-new-privileges.
    - Ephemeral: containers destroyed after pipeline completes.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._pool_config = PoolConfig(
            base_image=self._settings.sandbox_image,
        )
        # Active containers keyed by project_id
        self._containers: dict[str, ContainerInfo] = {}
        # App containers keyed by project_id (separate from test containers)
        self._app_containers: dict[str, AppContainerInfo] = {}
        self._docker = None
        # Dependency cache: cache_key → True (installed)
        self._dep_cache: dict[tuple[str, str], bool] = {}

    def _get_docker_client(self) -> Any:
        """Lazily initialise Docker client with diagnostic logging."""
        if self._docker is None:
            import pwd

            # ── Diagnostic: process identity ──
            uid, gid = os.getuid(), os.getgid()
            groups = os.getgroups()
            try:
                username = pwd.getpwuid(uid).pw_name
            except KeyError:
                username = f"<unknown uid={uid}>"

            logger.info(
                "sandbox: Docker client init — uid=%d gid=%d user=%s groups=%s",
                uid, gid, username, groups,
            )

            # ── Diagnostic: environment ──
            home = os.environ.get("HOME", "<unset>")
            docker_host = os.environ.get("DOCKER_HOST", "<unset>")
            cwd = os.getcwd()
            logger.info(
                "sandbox: env — HOME=%s DOCKER_HOST=%s cwd=%s",
                home, docker_host, cwd,
            )

            # ── Diagnostic: socket checks ──
            socket_path = "/var/run/docker.sock"
            sock_exists = os.path.exists(socket_path)
            sock_readable = os.access(socket_path, os.R_OK)
            sock_writable = os.access(socket_path, os.W_OK)
            logger.info(
                "sandbox: socket — path=%s exists=%s readable=%s writable=%s",
                socket_path, sock_exists, sock_readable, sock_writable,
            )

            # ── Connect ──
            try:
                import docker
                # Use explicit base_url instead of from_env() to bypass
                # DOCKER_HOST / DOCKER_TLS_VERIFY env-var interference.
                self._docker = docker.DockerClient(
                    base_url=f"unix://{socket_path}",
                    version="auto",
                )
                server_version = self._docker.version().get("Version", "?")
                logger.info(
                    "sandbox: Docker client connected — server=%s",
                    server_version,
                )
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

    # ─── Network management ──────────────────────────────────────────────────

    def _ensure_network(self) -> str:
        """
        Create or reuse the dedicated sandbox Docker network.

        Returns the network name.
        """
        client = self._get_docker_client()
        net_name = self._settings.sandbox_network_name

        try:
            client.networks.get(net_name)
            logger.debug("sandbox: network '%s' already exists", net_name)
        except Exception:
            try:
                client.networks.create(
                    name=net_name,
                    driver="bridge",
                    internal=False,  # Allow outbound internet (package registries)
                    labels={"managed-by": "multi-agent-sandbox"},
                )
                logger.info("sandbox: created Docker network '%s'", net_name)
            except Exception as exc:
                # Race condition: another process created it
                logger.debug("sandbox: network create race — %s", exc)

        return net_name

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

        # Ensure project directory exists and is world-writable.
        # The backend writes as 'app' (uid=100), the sandbox reads/writes
        # as 'sandbox_user' (uid=1001) — both need rw access.
        Path(project_path).mkdir(parents=True, exist_ok=True)
        os.chmod(project_path, 0o1777)

        container_name = f"sandbox-{project_id[:12]}"

        # Remove any leftover container from a previous failed attempt
        # to prevent 409 Conflict ("container name already in use").
        try:
            loop = asyncio.get_running_loop()
            stale = await loop.run_in_executor(
                None, lambda: client.containers.get(container_name),
            )
            await loop.run_in_executor(
                None, lambda: stale.remove(force=True),
            )
            logger.warning(
                "sandbox: removed stale container %s before creating new one",
                container_name,
            )
        except Exception:
            pass  # Container doesn't exist — expected path

        # Ensure the dedicated sandbox network exists
        network_name = self._ensure_network()

        loop = asyncio.get_running_loop()
        # Mount the shared named volume (project_workspaces) at the same
        # path the backend uses (/tmp/projects).  The sandbox then accesses
        # /tmp/projects/<project_id> — identical to the backend's view.
        project_workspace_dir = f"{workspace_root}/{project_id}"
        container = await loop.run_in_executor(None, lambda: client.containers.run(
            image=self._pool_config.base_image,
            command="tail -f /dev/null",  # Keep container alive
            detach=True,
            remove=False,
            name=container_name,
            mem_limit=f"{self._settings.sandbox_max_memory_mb}m",
            nano_cpus=int(self._settings.sandbox_max_cpu_percent / 100.0 * 1e9),
            # ── Network: dedicated bridge (allows package downloads) ──
            network=network_name,
            # ── Security hardening ──
            security_opt=["no-new-privileges"],
            cap_drop=["ALL"],            # Drop all Linux capabilities
            pids_limit=256,              # Prevent fork bombs
            user="sandbox_user",
            mounts=[workspace_mount(workspace_root, project_id)],
            volumes={
                "sandbox_npm_cache": {"bind": "/home/sandbox_user/.npm", "mode": "rw"},
            },
            working_dir=project_workspace_dir,
            environment={
                "NODE_ENV": "development",
                "CI": "true",
                # Suppress noisy npm messages
                "npm_config_fund": "false",
                "npm_config_audit": "false",
                "npm_config_update_notifier": "false",
            },
        ))

        container_id = container.id
        self._containers[project_id] = ContainerInfo(
            container_id=container_id,
            project_id=project_id,
        )

        # ── Fix npm cache volume ownership ──
        # Docker creates named volumes as root.  sandbox_user (uid 1001)
        # needs write access to /home/sandbox_user/.npm.  We exec a one-shot
        # chown as root (the container itself runs as sandbox_user, but
        # exec_run can override the user for a single command).
        try:
            await loop.run_in_executor(
                None,
                lambda: container.exec_run(
                    cmd=["chown", "-R", "1001:1001", "/home/sandbox_user/.npm"],
                    user="root",
                ),
            )
        except Exception as exc:
            # Non-fatal: npm will still work, just without persistent cache
            logger.warning("sandbox: failed to fix npm cache ownership: %s", exc)

        logger.info(
            "sandbox: created container %s for project %s (image=%s, network=%s)",
            container_id[:12], project_id, self._pool_config.base_image, network_name,
        )
        return container_id

    async def execute(
        self,
        container_id: str,
        command: str,
        timeout: int | None = None,
        phase: str = "",
    ) -> SandboxResult:
        """
        Execute a command inside the sandbox container.

        Returns SandboxResult with exit_code, stdout, stderr, timing, phase.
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
                        user="sandbox_user",
                        demux=True,
                        environment={"HOME": "/home/sandbox_user"},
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
            phase=phase,
        )

        # ── Structured per-phase logging ──
        status = "OK" if result.success else "FAIL"
        phase_label = f"[{phase}] " if phase else ""
        logger.info(
            "sandbox: %s%s '%s' in %s — exit=%d duration=%.0fms",
            phase_label, status, command[:80], container_id[:12], exit_code, elapsed,
        )
        if not result.success:
            logger.info(
                "sandbox: %sstdout (last 2000 chars):\n%s",
                phase_label, stdout[-2000:],
            )
            logger.info(
                "sandbox: %sstderr (last 2000 chars):\n%s",
                phase_label, stderr[-2000:],
            )

        return result

    # ─── Dependency caching ──────────────────────────────────────────────────

    async def _read_file_in_container(
        self, container_id: str, filepath: str,
    ) -> bytes | None:
        """Read a file inside the container. Returns None if not found."""
        result = await self.execute(
            container_id,
            f"cat {filepath} 2>/dev/null",
            timeout=10,
        )
        if result.success:
            return result.stdout.encode("utf-8")
        return None

    async def _list_root_files(self, container_id: str) -> list[str]:
        """List files in the container working directory."""
        result = await self.execute(
            container_id,
            "ls -1 2>/dev/null",
            timeout=10,
        )
        if result.success:
            return [f.strip() for f in result.stdout.splitlines() if f.strip()]
        return []

    async def _detect_runner(self, container_id: str) -> BaseRunner:
        """Detect the appropriate language runner for the project."""
        files = await self._list_root_files(container_id)
        return detect_runner(files)

    async def _compute_dep_fingerprint(
        self,
        container_id: str,
        runner: BaseRunner,
    ) -> DependencyFingerprint:
        """Compute dependency fingerprint for caching."""
        file_contents: dict[str, bytes] = {}

        # Read manifest files
        for mf in runner.manifest_files:
            data = await self._read_file_in_container(container_id, mf)
            if data is not None:
                file_contents[mf] = data

        # Read lockfiles
        for lf in runner.lockfile_names:
            data = await self._read_file_in_container(container_id, lf)
            if data is not None:
                file_contents[lf] = data

        return compute_fingerprint(runner, file_contents)

    def _is_cached(self, project_id: str, fingerprint: DependencyFingerprint) -> bool:
        """Check if dependencies for this fingerprint are already installed."""
        return self._dep_cache.get((project_id, fingerprint.cache_key), False)

    def _mark_cached(self, project_id: str, fingerprint: DependencyFingerprint) -> None:
        """Mark dependencies as installed for this fingerprint."""
        self._dep_cache[project_id, fingerprint.cache_key] = True
        logger.info(
            "sandbox: cached dependency fingerprint %s",
            fingerprint.cache_key,
        )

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
            "app_containers": [
                {
                    "project_id": info.project_id,
                    "container_id": info.container_id[:12],
                    "local_url": info.local_url,
                    "ttl_remaining_seconds": max(0, round(
                        info.ttl_seconds - (time.monotonic() - info.started_at), 0
                    )),
                }
                for info in self._app_containers.values()
            ],
        }

    # ─── Application container lifecycle ─────────────────────────────────────

    async def start_application(
        self,
        project_id: str,
        start_command: str,
        internal_port: int,
        *,
        ttl_seconds: int | None = None,
    ) -> "AppContainerInfo":
        """
        Start the generated application inside a NEW Docker container
        with port mapping so the host can access it.

        This is a SEPARATE container from the test/build container.
        The test container uses exec_run for one-shot commands;
        the app container runs the server as its main process.

        Args:
            project_id: UUID string.
            start_command: Shell command to start the app server.
            internal_port: Port the app listens on inside the container.
            ttl_seconds: Time-to-live for the container. Defaults to config value.

        Returns:
            AppContainerInfo with local_url, host_port, container_id.
        """
        settings = self._settings
        resolved_ttl = ttl_seconds or settings.local_app_ttl_seconds

        # Stop any existing app container for this project
        if project_id in self._app_containers:
            await self.stop_app_container(project_id)

        client = self._get_docker_client()
        workspace_root = settings.sandbox_workspace_root
        project_workspace_dir = f"{workspace_root}/{project_id}"

        container_name = f"app-{project_id[:12]}"
        network_name = self._ensure_network()

        # Remove stale app container
        try:
            loop = asyncio.get_running_loop()
            stale = await loop.run_in_executor(
                None, lambda: client.containers.get(container_name),
            )
            await loop.run_in_executor(
                None, lambda: stale.remove(force=True),
            )
            logger.warning(
                "sandbox: removed stale app container %s", container_name,
            )
        except Exception:
            pass

        loop = asyncio.get_running_loop()

        # Create container with port mapping
        # Docker auto-assigns host port when we pass {internal_port: None}
        container = await loop.run_in_executor(None, lambda: client.containers.run(
            image=self._pool_config.base_image,
            command=f"sh -c '{start_command}'",
            detach=True,
            remove=False,
            name=container_name,
            labels={"forgemind.app": "true", "forgemind.project_id": project_id,
                    "forgemind.workspace": settings.sandbox_workspace_volume,
                    "forgemind.expires_at": str(time.time() + resolved_ttl)},
            mem_limit=f"{settings.sandbox_max_memory_mb}m",
            nano_cpus=int(settings.sandbox_max_cpu_percent / 100.0 * 1e9),
            network=network_name,
            security_opt=["no-new-privileges"],
            cap_drop=["ALL"],
            pids_limit=256,
            user="sandbox_user",
            ports={f"{internal_port}/tcp": ("127.0.0.1", None)},  # Auto-assign host port
            mounts=[workspace_mount(workspace_root, project_id)],
            working_dir=project_workspace_dir,
            environment={
                "NODE_ENV": "production",
                "CI": "true",
                "PORT": str(internal_port),
                "HOST": "0.0.0.0",
                "npm_config_fund": "false",
                "npm_config_audit": "false",
                "npm_config_update_notifier": "false",
            },
        ))

        container_id = container.id

        # Inspect to get the actual host-mapped port
        container.reload()
        port_bindings = container.attrs.get("NetworkSettings", {}).get("Ports", {})
        port_key = f"{internal_port}/tcp"
        host_port = None

        if port_key in port_bindings and port_bindings[port_key]:
            host_port = int(port_bindings[port_key][0]["HostPort"])

        if host_port is None:
            # Fallback: try inspecting again after a brief delay
            await asyncio.sleep(0.5)
            container.reload()
            port_bindings = container.attrs.get("NetworkSettings", {}).get("Ports", {})
            if port_key in port_bindings and port_bindings[port_key]:
                host_port = int(port_bindings[port_key][0]["HostPort"])

        if host_port is None:
            logger.error(
                "sandbox: could not determine host port for app container %s",
                container_id[:12],
            )
            # Clean up the container
            await loop.run_in_executor(None, lambda: container.remove(force=True))
            raise RuntimeError(
                f"Failed to map port {internal_port} for app container"
            )

        local_url = f"http://localhost:{host_port}"

        info = AppContainerInfo(
            container_id=container_id,
            project_id=project_id,
            container_name=container_name,
            internal_port=internal_port,
            host_port=host_port,
            local_url=local_url,
            start_command=start_command,
            started_at=time.monotonic(),
            ttl_seconds=resolved_ttl,
        )
        self._app_containers[project_id] = info

        logger.info(
            "sandbox: started app container %s for project %s "
            "(port %d->%d, url=%s, ttl=%ds)",
            container_id[:12], project_id,
            internal_port, host_port, local_url, resolved_ttl,
        )
        return info

    async def stop_app_container(self, project_id: str) -> None:
        """Stop and remove the app container for a project."""
        info = self._app_containers.pop(project_id, None)
        if not info:
            return

        try:
            client = self._get_docker_client()
            loop = asyncio.get_running_loop()
            container = await loop.run_in_executor(
                None, lambda: client.containers.get(info.container_id),
            )
            await loop.run_in_executor(None, lambda: container.stop(timeout=5))
            await loop.run_in_executor(None, lambda: container.remove(force=True))
            logger.info(
                "sandbox: stopped app container %s for project %s",
                info.container_id[:12], project_id,
            )
        except Exception as exc:
            logger.warning(
                "sandbox: failed to stop app container %s: %s",
                info.container_id[:12] if info else "?", exc,
            )

    async def cleanup_app_containers(self) -> int:
        """Remove app containers that have exceeded their TTL."""
        now = time.monotonic()
        expired: list[str] = []

        for project_id, info in self._app_containers.items():
            elapsed = now - info.started_at
            if elapsed > info.ttl_seconds:
                expired.append(project_id)

        for pid in expired:
            await self.stop_app_container(pid)

        if expired:
            logger.info(
                "sandbox: cleaned up %d expired app containers", len(expired),
            )
        return len(expired)

    def get_app_container_info(self, project_id: str) -> "AppContainerInfo | None":
        """Get info about a running app container."""
        return self._app_containers.get(project_id)

    async def get_app_container_logs(
        self, project_id: str, tail: int = 100,
    ) -> str:
        """Get recent logs from an app container."""
        info = self._app_containers.get(project_id)
        if not info:
            return ""
        try:
            client = self._get_docker_client()
            loop = asyncio.get_running_loop()
            container = await loop.run_in_executor(
                None, lambda: client.containers.get(info.container_id),
            )
            logs = await loop.run_in_executor(
                None, lambda: container.logs(tail=tail, timestamps=False),
            )
            return logs.decode("utf-8", errors="replace") if isinstance(logs, bytes) else str(logs)
        except Exception as exc:
            return f"Failed to get app logs: {exc}"


# ── Module-level singleton ─────────────────────────────────────────────────
# Preserves container tracking and dependency cache across pipeline calls.
# Without this, every call creates a fresh instance with empty _dep_cache
# and _containers — making caching and container reuse dead code.
_sandbox_instance: SandboxService | None = None


def _get_sandbox() -> SandboxService:
    """Return the module-level SandboxService singleton."""
    global _sandbox_instance
    if _sandbox_instance is None:
        _sandbox_instance = SandboxService()
    return _sandbox_instance


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL FACADE — called by orchestrator nodes.py
# ═══════════════════════════════════════════════════════════════════════════════

async def run_project_pipeline(
    project_id: str,
    frontend_files: list[str] | None = None,
    backend_files: list[str] | None = None,
    resume_from: ExecutionPhase | None = None,
) -> dict:
    """
    Execute the full sandbox pipeline: INSTALL → TEST → BUILD.

    Stops on first failure. When ``resume_from`` is set, phases before it
    are skipped (e.g. after a debug patch that only affects test code,
    skip re-installation).

    Called by ``test_execution_node`` in nodes.py.

    Returns:
        {
            "phase": "INSTALL" | "TEST" | "BUILD" | "COMPLETE",
            "passed": bool,
            "total": int,
            "passing": int,
            "failing": int,
            "coverage_pct": float | None,
            "failures": [...],
            "raw_output": str,
            "execution_phase": str,   # Phase that produced the result
            "runner": str,            # Runner name (node, python, etc.)
            "phase_results": {        # Per-phase details
                "INSTALL": {...} | None,
                "TEST": {...} | None,
                "BUILD": {...} | None,
            },
        }
    """
    settings = get_settings()
    sandbox = _get_sandbox()
    container_id = await sandbox.create_container(project_id)

    try:
        # ── Detect language runner ──
        runner = await sandbox._detect_runner(container_id)
        phase_commands = runner.get_phase_commands()
        logger.info(
            "sandbox: project=%s runner=%s phases=%s",
            project_id, runner.name,
            [pc.phase.value for pc in phase_commands],
        )

        # ── Pre-execution artifact validation ──
        # Refuse to execute structurally incomplete projects.
        # This saves container + npm install time when test files are missing.
        if resume_from is None:  # Only validate on fresh runs, not debug retries
            from app.services.validate_artifacts import validate_project_artifacts
            validation = validate_project_artifacts(
                project_id=project_id,
                frontend_files=frontend_files or [],
                backend_files=backend_files or [],
            )
            if not validation.passed:
                blocking = [v for v in validation.violations if v.blocking]
                violation_msg = "; ".join(v.reason for v in blocking)
                logger.error(
                    "sandbox: project=%s VALIDATE phase failed — %d blocking violations",
                    project_id, len(blocking),
                )
                return {
                    "phase": ExecutionPhase.VALIDATE.value,
                    "passed": False,
                    "total": 0,
                    "passing": 0,
                    "failing": len(blocking),
                    "coverage_pct": None,
                    "failures": [
                        {
                            "test_name": f"artifact_validation:{v.artifact}",
                            "error": v.reason,
                            "file": None,
                            "line": None,
                        }
                        for v in blocking
                    ],
                    "raw_output": f"Artifact validation failed: {violation_msg}",
                    "execution_phase": ExecutionPhase.VALIDATE.value,
                    "runner": runner.name,
                    "phase_results": {
                        "VALIDATE": {"passed": False, "violations": validation.to_dict()},
                        "INSTALL": None,
                        "TEST": None,
                        "BUILD": None,
                    },
                }

        # ── Dependency caching ──
        fingerprint = await sandbox._compute_dep_fingerprint(container_id, runner)
        skip_install = False
        if sandbox._is_cached(project_id, fingerprint):
            skip_install = True
            logger.info(
                "sandbox: project=%s skipping install — cache hit (%s, resume_from=%s)",
                project_id, fingerprint.cache_key, resume_from,
            )

        # ── Determine which phases to run ──
        phase_order = [ExecutionPhase.INSTALL, ExecutionPhase.TEST, ExecutionPhase.BUILD]
        if resume_from is not None:
            # Skip phases before resume_from
            try:
                start_idx = phase_order.index(resume_from)
                phases_to_run = set(phase_order[start_idx:])
            except ValueError:
                phases_to_run = set(phase_order)
        else:
            phases_to_run = set(phase_order)

        # ── Runtime compatibility fixes ──
        # Apply environment patches (polyfills, jest config, etc.) before
        # executing the pipeline. These fix known incompatibilities between
        # generated project toolchains and the sandbox runtime.
        if ExecutionPhase.TEST in phases_to_run and runner.name == "node":
            from app.services.runtime_compat import apply_runtime_compat
            project_path = Path(settings.sandbox_workspace_root) / project_id
            compat_report = apply_runtime_compat(project_path)
            if compat_report.had_fixes:
                logger.info(
                    "sandbox: project=%s applied %d runtime compat fixes: %s",
                    project_id,
                    len(compat_report.fixes_applied),
                    compat_report.rules_matched,
                )

        # ── Execute pipeline ──
        phase_results: dict[str, dict | None] = {
            "INSTALL": None,
            "TEST": None,
            "BUILD": None,
        }

        for pc in phase_commands:
            # Skip if not in phases to run
            if pc.phase not in phases_to_run:
                logger.info(
                    "sandbox: project=%s skipping phase %s (resume_from=%s)",
                    project_id, pc.phase.value, resume_from,
                )
                continue

            # Skip install if cached
            if pc.phase == ExecutionPhase.INSTALL and skip_install:
                logger.info(
                    "sandbox: project=%s skipping INSTALL — deps cached",
                    project_id,
                )
                continue

            # ── Pre-install: clean stale dependency directories ──
            # The project_workspaces volume persists node_modules between
            # container runs.  A failed/partial npm install leaves stale
            # rename targets (e.g. .acorn-XXXX) that cause ENOTEMPTY on the
            # next attempt.  Cleaning before install ensures deterministic
            # installs while preserving source files and package-lock.json.
            # Only clean when install will actually execute (not cached).
            if pc.phase == ExecutionPhase.INSTALL and not skip_install:
                await _clean_stale_deps(sandbox, container_id, runner)

            # Resolve per-phase timeout
            phase_timeout = getattr(settings, pc.timeout_key, settings.sandbox_timeout_seconds)

            # Execute the phase
            result = await sandbox.execute(
                container_id,
                pc.command,
                timeout=phase_timeout,
                phase=pc.phase.value,
            )

            phase_results[pc.phase.value] = result.to_dict()

            if not result.success:
                # Phase failed → stop pipeline, return structured failure
                logger.warning(
                    "sandbox: project=%s phase %s FAILED (exit=%d, duration=%.0fms)",
                    project_id, pc.phase.value, result.exit_code, result.duration_ms,
                )
                pipeline_result = _build_pipeline_result(
                    phase=pc.phase,
                    result=result,
                    passed=False,
                    runner_name=runner.name,
                    phase_results=phase_results,
                )

                # Classify INSTALL timeouts as ENVIRONMENT failures so
                # the Debug Agent does not modify application source code.
                if pc.phase == ExecutionPhase.INSTALL and result.timed_out:
                    pipeline_result["failure_class"] = "ENVIRONMENT"
                    pipeline_result["failure_reason"] = "dependency_install_timeout"

                return pipeline_result

            # INSTALL succeeded → update cache
            if pc.phase == ExecutionPhase.INSTALL:
                sandbox._mark_cached(project_id, fingerprint)

        # ── All phases passed ──
        logger.info(
            "sandbox: project=%s pipeline COMPLETE (runner=%s)",
            project_id, runner.name,
        )

        # Use the TEST result for the final output (it has test counts)
        test_phase_result = phase_results.get("TEST")
        if test_phase_result:
            # Re-create a SandboxResult from the TEST phase dict for parsing
            test_sandbox = SandboxResult(
                exit_code=test_phase_result["exit_code"],
                stdout=test_phase_result["stdout"],
                stderr=test_phase_result["stderr"],
                duration_ms=test_phase_result["duration_ms"],
                timed_out=test_phase_result["timed_out"],
                phase="TEST",
            )
            parsed = _parse_test_output(test_sandbox)
            parsed["execution_phase"] = ExecutionPhase.COMPLETE.value
            parsed["runner"] = runner.name
            parsed["phase_results"] = phase_results
            return parsed

        # No test phase (shouldn't happen, but defensive)
        return {
            "phase": ExecutionPhase.COMPLETE.value,
            "passed": True,
            "total": 0,
            "passing": 0,
            "failing": 0,
            "coverage_pct": None,
            "failures": [],
            "raw_output": "",
            "execution_phase": ExecutionPhase.COMPLETE.value,
            "runner": runner.name,
            "phase_results": phase_results,
        }

    finally:
        await sandbox.destroy_container(container_id)


def _build_pipeline_result(
    *,
    phase: ExecutionPhase,
    result: SandboxResult,
    passed: bool,
    runner_name: str,
    phase_results: dict[str, dict | None],
) -> dict:
    """Build a pipeline result dict from a failed phase."""
    raw = result.stdout + "\n" + result.stderr
    tail = raw[-4000:] if len(raw) > 4000 else raw

    failures = [{
        "test_name": f"{phase.value.lower()}_failed",
        "error": tail,
        "file": "",
        "line": 0,
    }]

    # If it was the TEST phase, try to parse test output
    if phase == ExecutionPhase.TEST:
        parsed = _parse_test_output(result)
        parsed["execution_phase"] = phase.value
        parsed["runner"] = runner_name
        parsed["phase_results"] = phase_results
        return parsed

    return {
        "phase": phase.value,
        "passed": False,
        "total": 0,
        "passing": 0,
        "failing": 1,
        "coverage_pct": None,
        "failures": failures,
        "raw_output": raw[:50_000],
        "execution_phase": phase.value,
        "runner": runner_name,
        "phase_results": phase_results,
    }


# ─── Pre-install dependency cleanup ─────────────────────────────────────────

# Dependency directory names per runner that must be cleaned before INSTALL.
# These are populated by npm/pip/maven inside the project workspace and can
# be safely regenerated by the INSTALL command.  Cleaning them prevents
# ENOTEMPTY / EEXIST / EBUSY failures caused by stale rename targets left
# by a previous interrupted installation.
_DEPS_TO_CLEAN: dict[str, list[str]] = {
    "node": ["node_modules"],
    "python": [".venv", "venv", "__pycache__"],
    "java_maven": [".m2"],
    "java_gradle": [".gradle", "build"],
}


async def _clean_stale_deps(
    sandbox: SandboxService,
    container_id: str,
    runner: BaseRunner,
) -> None:
    """
    Remove stale dependency directories before a fresh INSTALL.

    The ``project_workspaces`` Docker named volume persists data between
    container runs.  A failed or interrupted ``npm install`` leaves behind
    partially-renamed directories (e.g. ``node_modules/.acorn-XXXX``) that
    cause ``ENOTEMPTY`` on the next attempt.

    This function:
    - Removes only dependency output dirs (node_modules, .venv, etc.)
    - Preserves all source files, manifests, and lockfiles
    - Is idempotent: safe to call when deps dir doesn't exist
    - Runs inside the container (same filesystem namespace as npm)
    """
    dirs_to_clean = _DEPS_TO_CLEAN.get(runner.name, [])
    if not dirs_to_clean:
        return

    targets = " ".join(dirs_to_clean)
    result = await sandbox.execute(
        container_id,
        f"rm -rf {targets}",
        timeout=30,
    )

    if result.success:
        logger.info(
            "sandbox: cleaned stale deps before install (runner=%s, dirs=%s)",
            runner.name, targets,
        )
    else:
        # Non-fatal — log and continue.  npm install may still succeed if
        # the stale directory was partially cleaned.
        logger.warning(
            "sandbox: failed to clean stale deps (runner=%s): %s",
            runner.name, result.stderr[:200],
        )


# ── Kept for backward-compat — callers that still reference run_test_suite ──
async def run_test_suite(
    project_id: str,
    frontend_files: list[str] | None = None,
    backend_files: list[str] | None = None,
) -> dict:
    """Backward-compatible alias. Delegates to run_project_pipeline."""
    return await run_project_pipeline(
        project_id=project_id,
        frontend_files=frontend_files,
        backend_files=backend_files,
    )


def _parse_test_output(result: SandboxResult) -> dict:
    """
    Parse raw test runner output into a ``TestResult``-compatible dict.

    Handles common test runner formats (Jest, Vitest, Mocha, pytest).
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

    # ── pytest output parsing ────────────────────────────────────────────
    # Pattern: "5 passed, 2 failed" or "3 passed"
    if total == 0:
        pytest_match = re.search(
            r"(\d+)\s+passed(?:.*?(\d+)\s+failed)?",
            raw,
        )
        if pytest_match:
            passing = int(pytest_match.group(1))
            failing = int(pytest_match.group(2) or 0)
            total = passing + failing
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

    # Fallback: non-zero exit code but nothing parsed at all (e.g. npm error)
    if not result.success and not failures:
        # Truncate raw output to include the most useful tail (error messages
        # are usually at the end).
        tail = raw[-4000:] if len(raw) > 4000 else raw
        phase_label = result.phase.lower() if result.phase else "command"
        failures.append({
            "test_name": f"{phase_label}_failed",
            "error": tail,
            "file": "",
            "line": 0,
        })
        failing = max(failing, 1)

    node_pass = re.search(r"(?:#|ℹ) pass (\d+)", raw)
    node_fail = re.search(r"(?:#|ℹ) fail (\d+)", raw)
    if node_pass and node_fail:
        passing, failing = int(node_pass[1]), int(node_fail[1])
        total = passing + failing

    return {
        "passed": passed,
        "total": total if total > 0 else (1 if passed else 0),
        "passing": passing,
        "failing": failing,
        "coverage_pct": coverage_pct,
        "failures": failures,
        "raw_output": raw[:50_000],  # Cap output size
    }
