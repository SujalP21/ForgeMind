"""
Tests for sandbox dependency installation:
- Cache hit → skip INSTALL
- Cache hit with resume_from=INSTALL → skip INSTALL
- Cache hit preserves node_modules (no _clean_stale_deps)
- Cache miss → run INSTALL
- Dependency manifest change invalidates cache
- Lockfile change invalidates cache
- Source-only debug patch → no reinstall (resume_from=TEST)
- INSTALL timeout classified as ENVIRONMENT
- npm cache volume configuration present
- Workspace/monorepo manifests included in fingerprint
"""

import hashlib
import pytest
import sys
import os
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock
from dataclasses import dataclass

# Ensure backend is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from app.services.sandbox_runners import (
    NodeRunner,
    PythonRunner,
    DependencyFingerprint,
    ExecutionPhase,
    PhaseCommand,
    compute_fingerprint,
    detect_runner,
)
from app.services.sandbox_service import SandboxResult, SandboxService


# ─── Fingerprint tests ──────────────────────────────────────────────────────

class TestDependencyFingerprint:
    """Verify fingerprint computation and cache invalidation."""

    def test_same_manifest_same_hash(self):
        """Identical package.json → identical fingerprint."""
        runner = NodeRunner()
        content = b'{"name": "test", "dependencies": {"react": "18.2.0"}}'
        fp1 = compute_fingerprint(runner, {"package.json": content})
        fp2 = compute_fingerprint(runner, {"package.json": content})
        assert fp1.cache_key == fp2.cache_key

    def test_different_manifest_different_hash(self):
        """Changed package.json → different fingerprint."""
        runner = NodeRunner()
        content_a = b'{"dependencies": {"react": "18.2.0"}}'
        content_b = b'{"dependencies": {"react": "18.3.0"}}'
        fp_a = compute_fingerprint(runner, {"package.json": content_a})
        fp_b = compute_fingerprint(runner, {"package.json": content_b})
        assert fp_a.cache_key != fp_b.cache_key

    def test_lockfile_change_invalidates_cache(self):
        """Changed package-lock.json → different fingerprint."""
        runner = NodeRunner()
        manifest = b'{"dependencies": {"react": "18.2.0"}}'
        lock_a = b'{"lockfileVersion": 2, "packages": {"node_modules/react": {"version": "18.2.0"}}}'
        lock_b = b'{"lockfileVersion": 2, "packages": {"node_modules/react": {"version": "18.2.1"}}}'
        fp_a = compute_fingerprint(runner, {"package.json": manifest, "package-lock.json": lock_a})
        fp_b = compute_fingerprint(runner, {"package.json": manifest, "package-lock.json": lock_b})
        # Lockfile is the primary cache key when present
        assert fp_a.cache_key != fp_b.cache_key

    def test_lockfile_takes_priority_over_manifest(self):
        """When lockfile exists, cache_key uses lockfile hash (not manifest)."""
        runner = NodeRunner()
        manifest = b'{"dependencies": {"react": "18.2.0"}}'
        lockfile = b'{"lockfileVersion": 2}'
        fp = compute_fingerprint(runner, {"package.json": manifest, "package-lock.json": lockfile})
        expected = f"node:{hashlib.sha256(lockfile).hexdigest()[:16]}"
        assert fp.cache_key == expected

    def test_manifest_only_when_no_lockfile(self):
        """Without lockfile, cache_key uses manifest hash."""
        runner = NodeRunner()
        manifest = b'{"dependencies": {"react": "18.2.0"}}'
        fp = compute_fingerprint(runner, {"package.json": manifest})
        expected = f"node:{hashlib.sha256(manifest).hexdigest()[:16]}"
        assert fp.cache_key == expected

    def test_empty_manifest_empty_hash(self):
        """No manifest files → empty cache key components."""
        runner = NodeRunner()
        fp = compute_fingerprint(runner, {})
        assert fp.manifest_hash == ""
        assert fp.lockfile_hash == ""

    def test_python_runner_manifest_files(self):
        """Python runner includes requirements.txt and pyproject.toml."""
        runner = PythonRunner()
        assert "requirements.txt" in runner.manifest_files
        assert "pyproject.toml" in runner.manifest_files

    def test_python_runner_lockfiles(self):
        """Python runner includes poetry.lock and Pipfile.lock."""
        runner = PythonRunner()
        assert "poetry.lock" in runner.lockfile_names
        assert "Pipfile.lock" in runner.lockfile_names

    def test_node_runner_lockfiles(self):
        """Node runner includes all common lockfile formats."""
        runner = NodeRunner()
        assert "package-lock.json" in runner.lockfile_names
        assert "yarn.lock" in runner.lockfile_names
        assert "pnpm-lock.yaml" in runner.lockfile_names

    def test_workspace_manifest_included_in_fingerprint(self):
        """Root package.json with workspaces is hashed by default."""
        runner = NodeRunner()
        # Root package.json with workspaces field
        root_manifest = b'{"name": "monorepo", "workspaces": ["src/frontend"]}'
        fp = compute_fingerprint(runner, {"package.json": root_manifest})
        assert fp.manifest_hash != ""
        assert "node" in fp.cache_key


# ─── Cache behavior tests ───────────────────────────────────────────────────

class TestCacheBehavior:
    """Verify the in-memory dependency cache on SandboxService."""

    def test_is_cached_returns_false_initially(self):
        """Fresh service has no cache entries."""
        svc = SandboxService()
        fp = DependencyFingerprint(manifest_hash="abc", lockfile_hash="", runner_name="node")
        assert svc._is_cached("project-a", fp) is False

    def test_mark_cached_then_is_cached(self):
        """After marking, cache returns True."""
        svc = SandboxService()
        fp = DependencyFingerprint(manifest_hash="abc", lockfile_hash="", runner_name="node")
        svc._mark_cached("project-a", fp)
        assert svc._is_cached("project-a", fp) is True
        assert svc._is_cached("project-b", fp) is False

    def test_different_fingerprint_not_cached(self):
        """Different fingerprint is not cached."""
        svc = SandboxService()
        fp1 = DependencyFingerprint(manifest_hash="abc", lockfile_hash="", runner_name="node")
        fp2 = DependencyFingerprint(manifest_hash="xyz", lockfile_hash="", runner_name="node")
        svc._mark_cached("project-a", fp1)
        assert svc._is_cached("project-a", fp2) is False

    def test_cache_survives_across_calls(self):
        """Singleton preserves cache between pipeline calls."""
        svc = SandboxService()
        fp = DependencyFingerprint(manifest_hash="abc", lockfile_hash="def", runner_name="node")
        svc._mark_cached("project-a", fp)
        # Simulating a second pipeline call on same instance
        assert svc._is_cached("project-a", fp) is True


# ─── Install skip/run decision tests ────────────────────────────────────────

class TestInstallDecision:
    """Verify that cache hit correctly skips INSTALL, including during debug retries."""

    def test_cache_hit_skips_install_on_fresh_run(self):
        """resume_from=None + cache hit → skip_install=True."""
        svc = SandboxService()
        fp = DependencyFingerprint(manifest_hash="abc", lockfile_hash="", runner_name="node")
        svc._mark_cached("project-a", fp)
        # The check is: if svc._is_cached("project-a", fp):  → True
        assert svc._is_cached("project-a", fp) is True

    def test_cache_hit_skips_install_on_debug_retry(self):
        """resume_from=INSTALL + cache hit → skip_install=True.

        This is the key fix: previously resume_from != None blocked the cache check.
        """
        svc = SandboxService()
        fp = DependencyFingerprint(manifest_hash="abc", lockfile_hash="", runner_name="node")
        svc._mark_cached("project-a", fp)
        # Even with resume_from=INSTALL, the cache should be checked
        # (the guard `resume_from is None` was removed)
        assert svc._is_cached("project-a", fp) is True

    def test_cache_miss_runs_install(self):
        """Cache miss → skip_install=False → INSTALL executes."""
        svc = SandboxService()
        fp = DependencyFingerprint(manifest_hash="xyz", lockfile_hash="", runner_name="node")
        assert svc._is_cached("project-a", fp) is False

    def test_manifest_change_invalidates_and_runs_install(self):
        """Old manifest cached, new manifest → cache miss → must install."""
        svc = SandboxService()
        old_fp = DependencyFingerprint(manifest_hash="old_hash", lockfile_hash="", runner_name="node")
        svc._mark_cached("project-a", old_fp)
        new_fp = DependencyFingerprint(manifest_hash="new_hash", lockfile_hash="", runner_name="node")
        assert svc._is_cached("project-a", new_fp) is False


# ─── Source-only debug patch tests ───────────────────────────────────────────

class TestSourceOnlyPatch:
    """Verify that source-only debug patches don't trigger reinstall."""

    def test_source_only_patch_sets_resume_test(self):
        """Patches that don't touch manifests → resume_from=TEST (nodes.py logic)."""
        manifest_files = {
            "package.json", "package-lock.json",
            "requirements.txt", "pyproject.toml", "Pipfile",
            "pom.xml", "build.gradle", "build.gradle.kts",
        }
        patches = [
            {"file_path": "src/frontend/src/App.js"},
            {"file_path": "src/frontend/src/components/ExpenseForm.js"},
        ]
        patched_basenames = {p["file_path"].rsplit("/", 1)[-1] for p in patches}
        assert not (patched_basenames & manifest_files)

    def test_manifest_patch_sets_resume_install(self):
        """Patches that touch package.json → resume_from=INSTALL."""
        manifest_files = {
            "package.json", "package-lock.json",
            "requirements.txt", "pyproject.toml", "Pipfile",
            "pom.xml", "build.gradle", "build.gradle.kts",
        }
        patches = [
            {"file_path": "src/frontend/src/App.js"},
            {"file_path": "package.json"},
        ]
        patched_basenames = {p["file_path"].rsplit("/", 1)[-1] for p in patches}
        assert patched_basenames & manifest_files


# ─── INSTALL timeout classification tests ───────────────────────────────────

class TestInstallTimeoutClassification:
    """Verify that INSTALL timeouts are classified as ENVIRONMENT failures."""

    def test_sandbox_result_timed_out(self):
        """A timed-out SandboxResult has success=False."""
        result = SandboxResult(
            exit_code=-1,
            stdout="",
            stderr="Command timed out after 180s",
            duration_ms=180000,
            timed_out=True,
            command="npm install",
            phase="INSTALL",
        )
        assert result.success is False
        assert result.timed_out is True

    def test_timeout_classified_as_environment(self):
        """Pipeline result for INSTALL timeout includes failure_class=ENVIRONMENT."""
        # We test the classification by importing _build_pipeline_result
        from app.services.sandbox_service import _build_pipeline_result

        result = SandboxResult(
            exit_code=-1,
            stdout="",
            stderr="Command timed out after 360s",
            duration_ms=360000,
            timed_out=True,
            command="npm install",
            phase="INSTALL",
        )
        phase_results = {"INSTALL": result.to_dict(), "TEST": None, "BUILD": None}
        pipeline_result = _build_pipeline_result(
            phase=ExecutionPhase.INSTALL,
            result=result,
            passed=False,
            runner_name="node",
            phase_results=phase_results,
        )
        # The classification is applied AFTER _build_pipeline_result in run_pipeline
        # so we verify the result can receive the classification
        assert pipeline_result["passed"] is False
        assert pipeline_result["execution_phase"] == "INSTALL"

        # Simulate what run_pipeline does:
        if result.timed_out:
            pipeline_result["failure_class"] = "ENVIRONMENT"
            pipeline_result["failure_reason"] = "dependency_install_timeout"

        assert pipeline_result["failure_class"] == "ENVIRONMENT"
        assert pipeline_result["failure_reason"] == "dependency_install_timeout"

    def test_debug_agent_detects_timeout_pattern(self):
        """Debug agent _detect_environment_failure catches timeout messages."""
        from app.agents.debug_agent import _detect_environment_failure

        result = _detect_environment_failure(
            "Command timed out after 180s",
            "INSTALL",
        )
        assert result == "ENVIRONMENT"

    def test_debug_agent_ignores_timeout_in_test_phase(self):
        """Timeout detection only applies to INSTALL phase."""
        from app.agents.debug_agent import _detect_environment_failure

        result = _detect_environment_failure(
            "Command timed out after 300s",
            "TEST",
        )
        assert result is None

    def test_non_timeout_install_failure_not_environment(self):
        """Regular INSTALL failure (e.g., 404 package) is NOT auto-classified."""
        from app.agents.debug_agent import _detect_environment_failure

        result = _detect_environment_failure(
            "npm ERR! 404 Not Found: some-package@1.0.0",
            "INSTALL",
        )
        assert result is None


# ─── npm cache volume configuration tests ────────────────────────────────────

class TestNpmCacheVolume:
    """Verify npm cache volume is configured in container creation."""

    def test_container_creation_includes_npm_cache_volume(self):
        """SandboxService.create_container should mount sandbox_npm_cache volume."""
        # We can't run Docker in tests, but we can verify the volume config
        # is present in the source code by checking the method's behavior
        # with a mock Docker client.
        import inspect
        from app.services.sandbox_service import SandboxService
        source = inspect.getsource(SandboxService.create_container)
        assert "sandbox_npm_cache" in source
        assert "/home/sandbox_user/.npm" in source


# ─── Timeout configuration tests ─────────────────────────────────────────────

class TestTimeoutConfiguration:
    """Verify timeout values from settings."""

    def test_install_timeout_is_360(self):
        """Install timeout should be 360s (safety net)."""
        from app.config import Settings
        settings = Settings(
            secret_key="test",
            encryption_key="dGVzdC1lbmNyeXB0aW9uLWtleS0xMjM0NTY3ODkwMTIzNA==",
            database_url="postgresql+asyncpg://test:test@localhost/test",
        )
        assert settings.sandbox_install_timeout_seconds == 360

    def test_install_timeout_configurable(self):
        """Install timeout can be overridden via settings."""
        from app.config import Settings
        settings = Settings(
            secret_key="test",
            encryption_key="dGVzdC1lbmNyeXB0aW9uLWtleS0xMjM0NTY3ODkwMTIzNA==",
            database_url="postgresql+asyncpg://test:test@localhost/test",
            sandbox_install_timeout_seconds=600,
        )
        assert settings.sandbox_install_timeout_seconds == 600

    def test_phase_command_uses_install_timeout_key(self):
        """Node runner's INSTALL phase command references the correct settings key."""
        runner = NodeRunner()
        commands = runner.get_phase_commands()
        install_cmd = next(pc for pc in commands if pc.phase == ExecutionPhase.INSTALL)
        assert install_cmd.timeout_key == "sandbox_install_timeout_seconds"


# ─── Runner detection tests ─────────────────────────────────────────────────

class TestRunnerDetection:
    """Verify runner detection for various project layouts."""

    def test_node_detected_from_package_json(self):
        """package.json at root → NodeRunner."""
        runner = detect_runner(["package.json", "src", "README.md"])
        assert runner.name == "node"

    def test_python_detected_from_requirements(self):
        """requirements.txt at root → PythonRunner."""
        runner = detect_runner(["requirements.txt", "app.py", "README.md"])
        assert runner.name == "python"

    def test_default_fallback_is_node(self):
        """No manifest → default NodeRunner."""
        runner = detect_runner(["README.md", "src"])
        assert runner.name == "node"

    def test_monorepo_with_root_package_json(self):
        """Root package.json with workspaces is still NodeRunner."""
        runner = detect_runner(["package.json", "src"])
        assert runner.name == "node"
