"""
Language-specific sandbox runners.

Each runner knows how to install dependencies, run tests, and build
for a particular ecosystem (Node/npm, Python/pip, Java/Maven, etc.).

The SandboxService dispatches to the appropriate runner based on
which manifest files exist in the project workspace.

Architecture reference: Section 8 — Sandbox Execution
"""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


# ─── Execution Phases ────────────────────────────────────────────────────────

class ExecutionPhase(str, Enum):
    """Pipeline execution phase — used across sandbox, debug agent, and nodes."""
    VALIDATE = "VALIDATE"
    INSTALL = "INSTALL"
    TEST = "TEST"
    BUILD = "BUILD"
    COMPLETE = "COMPLETE"

    def __str__(self) -> str:
        return self.value


# ─── Phase Commands ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PhaseCommand:
    """A command to execute for a pipeline phase."""
    phase: ExecutionPhase
    command: str
    timeout_key: str  # Settings attribute name for timeout


# ─── Lockfile Fingerprint ────────────────────────────────────────────────────

@dataclass
class DependencyFingerprint:
    """Hash of the manifest/lockfile for dependency caching."""
    manifest_hash: str       # sha256 of package.json / requirements.txt / pom.xml
    lockfile_hash: str = ""  # sha256 of lockfile if present
    runner_name: str = ""

    @property
    def cache_key(self) -> str:
        """Cache key combining manifest + lockfile hashes."""
        if self.lockfile_hash:
            return f"{self.runner_name}:{self.lockfile_hash}"
        return f"{self.runner_name}:{self.manifest_hash}"


# ─── Base Runner ─────────────────────────────────────────────────────────────

class BaseRunner(ABC):
    """
    Abstract base for language-specific sandbox runners.

    Subclasses define how to detect the language ecosystem,
    compute dependency fingerprints, and generate phase commands.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Runner identifier, e.g. 'node', 'python', 'java_maven'."""

    @property
    @abstractmethod
    def manifest_files(self) -> list[str]:
        """
        Files that indicate this runner applies.
        Checked in order; first match wins.
        e.g. ['package.json'] for Node, ['requirements.txt', 'pyproject.toml'] for Python.
        """

    @property
    @abstractmethod
    def lockfile_names(self) -> list[str]:
        """
        Possible lockfile names for dependency caching.
        e.g. ['package-lock.json', 'yarn.lock', 'pnpm-lock.yaml'] for Node.
        """

    @abstractmethod
    def get_install_command(self) -> str:
        """Return the dependency install command."""

    @abstractmethod
    def get_test_command(self) -> str:
        """Return the test execution command."""

    @abstractmethod
    def get_build_command(self) -> str | None:
        """Return the build command, or None if build isn't applicable."""

    def get_phase_commands(self) -> list[PhaseCommand]:
        """Return the ordered list of pipeline phase commands."""
        commands = [
            PhaseCommand(
                phase=ExecutionPhase.INSTALL,
                command=self.get_install_command(),
                timeout_key="sandbox_install_timeout_seconds",
            ),
            PhaseCommand(
                phase=ExecutionPhase.TEST,
                command=self.get_test_command(),
                timeout_key="sandbox_timeout_seconds",
            ),
        ]
        build_cmd = self.get_build_command()
        if build_cmd:
            commands.append(PhaseCommand(
                phase=ExecutionPhase.BUILD,
                command=build_cmd,
                timeout_key="sandbox_build_timeout_seconds",
            ))
        return commands


# ═══════════════════════════════════════════════════════════════════════════════
# CONCRETE RUNNERS
# ═══════════════════════════════════════════════════════════════════════════════


class NodeRunner(BaseRunner):
    """Runner for Node.js / npm / yarn / pnpm projects."""

    @property
    def name(self) -> str:
        return "node"

    @property
    def manifest_files(self) -> list[str]:
        return ["package.json"]

    @property
    def lockfile_names(self) -> list[str]:
        return ["package-lock.json", "yarn.lock", "pnpm-lock.yaml"]

    def get_install_command(self) -> str:
        return "npm install"

    def get_test_command(self) -> str:
        return "npm test -- --coverage --watchAll=false"

    def get_build_command(self) -> str | None:
        # Build is attempted; will gracefully fail if no "build" script exists
        return "npm run build --if-present"


class PythonRunner(BaseRunner):
    """Runner for Python / pip / poetry projects."""

    @property
    def name(self) -> str:
        return "python"

    @property
    def manifest_files(self) -> list[str]:
        return ["requirements.txt", "pyproject.toml", "setup.py", "Pipfile"]

    @property
    def lockfile_names(self) -> list[str]:
        return ["requirements.txt", "poetry.lock", "Pipfile.lock"]

    def get_install_command(self) -> str:
        # pip install with no cache to keep container small
        return "pip install --no-cache-dir -r requirements.txt 2>&1 || pip install -e . 2>&1"

    def get_test_command(self) -> str:
        return "python -m pytest --tb=short -q 2>&1"

    def get_build_command(self) -> str | None:
        return None  # Python projects typically don't have a build step


class MavenRunner(BaseRunner):
    """Runner for Java / Maven projects."""

    @property
    def name(self) -> str:
        return "java_maven"

    @property
    def manifest_files(self) -> list[str]:
        return ["pom.xml"]

    @property
    def lockfile_names(self) -> list[str]:
        return []  # Maven doesn't have lockfiles

    def get_install_command(self) -> str:
        return "mvn dependency:resolve -q 2>&1"

    def get_test_command(self) -> str:
        return "mvn test -q 2>&1"

    def get_build_command(self) -> str | None:
        return "mvn package -DskipTests -q 2>&1"


class GradleRunner(BaseRunner):
    """Runner for Java/Kotlin / Gradle projects."""

    @property
    def name(self) -> str:
        return "java_gradle"

    @property
    def manifest_files(self) -> list[str]:
        return ["build.gradle", "build.gradle.kts"]

    @property
    def lockfile_names(self) -> list[str]:
        return ["gradle.lockfile"]

    def get_install_command(self) -> str:
        return "gradle dependencies --quiet 2>&1"

    def get_test_command(self) -> str:
        return "gradle test --quiet 2>&1"

    def get_build_command(self) -> str | None:
        return "gradle build -x test --quiet 2>&1"


# ─── Runner Registry ─────────────────────────────────────────────────────────

# Ordered by priority — first match wins.
_RUNNERS: list[BaseRunner] = [
    NodeRunner(),
    PythonRunner(),
    MavenRunner(),
    GradleRunner(),
]


def detect_runner(file_listing: list[str]) -> BaseRunner:
    """
    Detect the appropriate runner based on files present in the workspace.

    Args:
        file_listing: List of filenames (basenames) in the project root.

    Returns:
        The first matching runner, or NodeRunner as the default fallback.
    """
    file_set = set(file_listing)
    for runner in _RUNNERS:
        for manifest in runner.manifest_files:
            if manifest in file_set:
                logger.info("sandbox: detected %s project (manifest=%s)", runner.name, manifest)
                return runner

    logger.warning("sandbox: no manifest detected, defaulting to Node runner")
    return _RUNNERS[0]  # NodeRunner default


def compute_fingerprint(
    runner: BaseRunner,
    file_contents: dict[str, bytes],
) -> DependencyFingerprint:
    """
    Compute a dependency fingerprint for cache invalidation.

    Args:
        runner: The active runner.
        file_contents: Mapping of filename → raw bytes for manifest/lockfiles.

    Returns:
        DependencyFingerprint with hashes.
    """
    manifest_hash = ""
    lockfile_hash = ""

    # Hash the primary manifest
    for mf in runner.manifest_files:
        if mf in file_contents:
            manifest_hash = hashlib.sha256(file_contents[mf]).hexdigest()[:16]
            break

    # Hash the lockfile (if present)
    for lf in runner.lockfile_names:
        if lf in file_contents:
            lockfile_hash = hashlib.sha256(file_contents[lf]).hexdigest()[:16]
            break

    return DependencyFingerprint(
        manifest_hash=manifest_hash,
        lockfile_hash=lockfile_hash,
        runner_name=runner.name,
    )
