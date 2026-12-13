"""
Artifact validation — deterministic, zero-LLM-cost structural checks.

This module verifies that generated code artifacts are structurally complete
before they enter the Review Council or Execution Engine.  It catches the
class of failures where an LLM generates ``package.json`` with a test
runner but no test files, or references an entry point that doesn't exist.

Checks are pure Python (no container, no LLM call, <5 ms).

Architecture reference: Section 4.2 — Graph Definition
Insert between ``join_code`` and ``review_council``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.config import get_settings

logger = logging.getLogger(__name__)

# ─── Default npm test stub that must be rejected ─────────────────────────────
_NPM_TEST_STUBS: frozenset[str] = frozenset({
    'echo "Error: no test specified" && exit 1',
    "echo \"Error: no test specified\" && exit 1",
    'echo "Error: no test specified"',
})

# ─── Test file patterns per ecosystem ────────────────────────────────────────
_NODE_TEST_PATTERNS: list[re.Pattern] = [
    re.compile(r".*[/\\]__tests__[/\\].*\.[jt]sx?$"),       # __tests__/ dir
    re.compile(r".*\.(test|spec)\.[jt]sx?$"),                # *.test.js, *.spec.ts
    re.compile(r"^test[/\\].*\.[jt]sx?$"),                   # test/ dir
    re.compile(r"^tests[/\\].*\.[jt]sx?$"),                  # tests/ dir
]

_PYTHON_TEST_PATTERNS: list[re.Pattern] = [
    re.compile(r"^tests?[/\\]test_.*\.py$"),                 # test_*.py in tests/
    re.compile(r"^tests?[/\\].*_test\.py$"),                 # *_test.py in tests/
    re.compile(r".*[/\\]test_.*\.py$"),                      # test_*.py anywhere
]

# Known test runners per ecosystem
_NODE_TEST_RUNNERS: frozenset[str] = frozenset({
    "jest", "vitest", "mocha", "ava", "tap", "jasmine",
    "@jest/core", "jest-cli",
    "@vitest/runner",
})

_PYTHON_TEST_RUNNERS: frozenset[str] = frozenset({
    "pytest", "unittest", "nose2", "tox",
})

# ─── Import scanning patterns ────────────────────────────────────────────────
# Match bare specifiers only (not ./relative or ../parent paths).
# A bare specifier like "jsdom" or "@testing-library/react" must resolve
# from node_modules, meaning it must be declared in package.json.

_REQUIRE_PATTERN = re.compile(
    r"""require\s*\(\s*['"]([^'"\./@][^'"]*|@[^'"]+)['"]\s*\)"""
)
_IMPORT_FROM_PATTERN = re.compile(
    r"""import\s+.*?\s+from\s+['"]([^'"\./@][^'"]*|@[^'"]+)['"]"""  
)
_IMPORT_BARE_PATTERN = re.compile(
    r"""import\s+['"]([^'"\./@][^'"]*|@[^'"]+)['"]"""  
)
_DYNAMIC_IMPORT_PATTERN = re.compile(
    r"""import\s*\(\s*['"]([^'"\./@][^'"]*|@[^'"]+)['"]\s*\)"""
)

# Node.js built-in modules — must not be flagged as missing deps
_NODE_BUILTINS: frozenset[str] = frozenset({
    "assert", "buffer", "child_process", "cluster", "console", "constants",
    "crypto", "dgram", "dns", "domain", "events", "fs", "http", "http2",
    "https", "module", "net", "os", "path", "perf_hooks", "process",
    "punycode", "querystring", "readline", "repl", "stream", "string_decoder",
    "sys", "timers", "tls", "tty", "url", "util", "v8", "vm", "worker_threads",
    "zlib",
    # node: protocol variants are stripped at scan time
})

# File extensions to scan for imports
_JS_EXTENSIONS: frozenset[str] = frozenset({
    ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
})


# ─── Validation Result ──────────────────────────────────────────────────────

@dataclass
class ValidationViolation:
    """A single structural violation found during validation."""
    artifact: str           # e.g. "test_file", "package_json", "entry_point"
    reason: str             # Human-readable explanation
    suggestion: str         # Actionable fix
    target_agent: str       # "frontend" | "backend"
    blocking: bool = True   # If True, project cannot proceed

    def to_dict(self) -> dict:
        return {
            "artifact": self.artifact,
            "reason": self.reason,
            "suggestion": self.suggestion,
            "target_agent": self.target_agent,
            "blocking": self.blocking,
        }


@dataclass
class ValidationResult:
    """Aggregate result of all validation checks."""
    passed: bool
    violations: list[ValidationViolation] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "violations": [v.to_dict() for v in self.violations],
            "violation_count": len(self.violations),
            "blocking_count": sum(1 for v in self.violations if v.blocking),
        }


# ─── Validation Engine ──────────────────────────────────────────────────────

def validate_project_artifacts(
    project_id: str,
    frontend_files: list[str],
    backend_files: list[str],
) -> ValidationResult:
    """
    Validate that generated project artifacts are structurally complete.

    Performs deterministic checks — no LLM, no container, no network.

    Args:
        project_id: UUID str of the project.
        frontend_files: List of relative paths written by Frontend Agent.
        backend_files: List of relative paths written by Backend Agent.

    Returns:
        ValidationResult with pass/fail and any violations.
    """
    settings = get_settings()
    workspace_root = settings.sandbox_workspace_root
    project_dir = Path(workspace_root) / project_id

    all_files = frontend_files + backend_files
    violations: list[ValidationViolation] = []

    logger.info(
        "validate: project=%s checking %d files (%d frontend + %d backend)",
        project_id, len(all_files), len(frontend_files), len(backend_files),
    )

    # ── Check 1: package.json exists ─────────────────────────────────────
    pkg_json_path = project_dir / "package.json"
    has_package_json = _file_in_list("package.json", all_files) or pkg_json_path.exists()

    if has_package_json:
        # ── Check 2: package.json is valid JSON ──────────────────────────
        pkg_data = _read_package_json(pkg_json_path)
        if pkg_data is None:
            violations.append(ValidationViolation(
                artifact="package_json",
                reason="package.json exists but is not valid JSON",
                suggestion="Regenerate package.json with valid JSON syntax",
                target_agent="frontend",
            ))
        else:
            # ── Check 3: test script is not the npm stub ─────────────────
            test_script = (pkg_data.get("scripts") or {}).get("test", "")
            if test_script.strip() in _NPM_TEST_STUBS or not test_script.strip():
                violations.append(ValidationViolation(
                    artifact="test_script",
                    reason=(
                        f'package.json scripts.test is the default npm stub '
                        f'or empty: "{test_script}"'
                    ),
                    suggestion=(
                        'Set scripts.test to a real test runner command '
                        '(e.g. "jest", "vitest run", "mocha")'
                    ),
                    target_agent="frontend",
                ))

            # ── Check 4: test runner in devDependencies ──────────────────
            dev_deps = set(pkg_data.get("devDependencies", {}).keys())
            all_deps = dev_deps | set(pkg_data.get("dependencies", {}).keys())
            has_test_runner = bool(all_deps & _NODE_TEST_RUNNERS) or bool(re.match(r"^node\s+--test(?:\s|$)", test_script))

            if not has_test_runner:
                violations.append(ValidationViolation(
                    artifact="test_runner_dep",
                    reason=(
                        "package.json does not include any known test runner "
                        f"in dependencies or devDependencies. Known runners: "
                        f"{', '.join(sorted(_NODE_TEST_RUNNERS))}"
                    ),
                    suggestion=(
                        "Add a test runner to devDependencies with a pinned version, "
                        'e.g. "jest": "29.7.0" or "vitest": "1.6.0"'
                    ),
                    target_agent="frontend",
                ))

        # ── Check 5: test files exist ────────────────────────────────────
        node_test_files = _find_matching_files(all_files, _NODE_TEST_PATTERNS)
        if not node_test_files:
            # Also check the filesystem in case files exist but aren't in the list
            fs_test_files = _scan_for_test_files(project_dir, _NODE_TEST_PATTERNS)
            if not fs_test_files:
                violations.append(ValidationViolation(
                    artifact="test_file",
                    reason=(
                        "package.json defines a test script but no test files exist. "
                        "Jest/Vitest will fail with 'No tests found, exiting with code 1'. "
                        f"Searched patterns: **/__tests__/**/*.[jt]s?(x), "
                        f"**/*.(test|spec).[jt]s?(x), test/**/*.[jt]s?(x)"
                    ),
                    suggestion=(
                        "Generate at least one test file: test/app.test.js for vanilla JS, "
                        "or src/__tests__/App.test.js for React. The test must import "
                        "project code and have meaningful assertions."
                    ),
                    target_agent="frontend",
                ))
            else:
                logger.info(
                    "validate: project=%s found %d test files on filesystem (not in file list)",
                    project_id, len(fs_test_files),
                )

        # ── Check 6: import-dependency reconciliation ────────────────────
        if pkg_data is not None:
            declared_deps = set(pkg_data.get("dependencies", {}).keys())
            declared_deps |= set(pkg_data.get("devDependencies", {}).keys())
            declared_deps |= set(pkg_data.get("peerDependencies", {}).keys())

            imported_packages = _scan_node_imports(project_dir)
            missing = _reconcile_imports_vs_manifest(imported_packages, declared_deps)

            for pkg, files in sorted(missing.items()):
                file_list_str = ", ".join(sorted(files)[:5])
                violations.append(ValidationViolation(
                    artifact="missing_dependency",
                    reason=(
                        f'"{pkg}" is imported in {file_list_str} but is not '
                        f'declared in package.json dependencies or devDependencies'
                    ),
                    suggestion=(
                        f'Add "{pkg}" to devDependencies (if test/build-only) '
                        f'or dependencies (if runtime) in package.json with a pinned version'
                    ),
                    target_agent="frontend",
                ))

            if missing:
                logger.warning(
                    "validate: project=%s import-dep reconciliation found %d missing packages: %s",
                    project_id, len(missing), sorted(missing.keys()),
                )

        # ── Check 7: jsdom without setup file (non-blocking) ─────────────
        # The RuntimeCompatManager in sandbox_service handles this automatically,
        # but we emit a warning for visibility.
        if pkg_data is not None:
            dev_deps = set(pkg_data.get("devDependencies", {}).keys())
            all_deps_check7 = dev_deps | set(pkg_data.get("dependencies", {}).keys())
            jest_config = pkg_data.get("jest", {}) if isinstance(pkg_data.get("jest"), dict) else {}

            has_jsdom = (
                "jest-environment-jsdom" in all_deps_check7
                or "jsdom" in all_deps_check7
                or jest_config.get("testEnvironment") == "jsdom"
            )

            if has_jsdom:
                # Check for existing setup file
                setup_exists = any(
                    _file_in_list(name, all_files) or (project_dir / name).exists()
                    for name in (
                        "jest.setup.js", "jest.setup.ts", "jest.setup.cjs",
                        "src/setupTests.js", "src/setupTests.ts",
                    )
                )
                has_setup_config = bool(
                    jest_config.get("setupFiles")
                    or jest_config.get("setupFilesAfterFramework")
                )

                if not setup_exists and not has_setup_config:
                    violations.append(ValidationViolation(
                        artifact="jest_setup_missing",
                        reason=(
                            "jest-environment-jsdom is configured but no jest.setup.js "
                            "exists. This can cause 'ReferenceError: TextEncoder is not "
                            "defined' at runtime. The sandbox will auto-inject a polyfill, "
                            "but generating one is recommended."
                        ),
                        suggestion=(
                            "Generate a jest.setup.js that polyfills TextEncoder/TextDecoder "
                            "from Node's 'util' module, and reference it via jest.setupFiles "
                            "in package.json."
                        ),
                        target_agent="frontend",
                        blocking=False,  # Sandbox handles this automatically
                    ))

    # ── Check for Python projects ────────────────────────────────────────
    requirements_path = project_dir / "requirements.txt"
    pyproject_path = project_dir / "pyproject.toml"
    has_python_manifest = (
        _file_in_list("requirements.txt", all_files)
        or _file_in_list("pyproject.toml", all_files)
        or requirements_path.exists()
        or pyproject_path.exists()
    )

    if has_python_manifest:
        python_test_files = _find_matching_files(all_files, _PYTHON_TEST_PATTERNS)
        if not python_test_files:
            fs_test_files = _scan_for_test_files(project_dir, _PYTHON_TEST_PATTERNS)
            if not fs_test_files:
                violations.append(ValidationViolation(
                    artifact="test_file",
                    reason=(
                        "Python project detected but no test files found. "
                        "Searched patterns: tests/test_*.py, tests/*_test.py"
                    ),
                    suggestion=(
                        "Generate at least one test file: tests/test_app.py "
                        "with meaningful pytest assertions."
                    ),
                    target_agent=_guess_python_agent(backend_files),
                ))

    # ── Determine overall result ─────────────────────────────────────────
    blocking_count = sum(1 for v in violations if v.blocking)
    passed = blocking_count == 0

    result = ValidationResult(passed=passed, violations=violations)

    if passed:
        logger.info("validate: project=%s PASSED (%d non-blocking issues)", project_id, len(violations))
    else:
        logger.warning(
            "validate: project=%s FAILED — %d blocking violations: %s",
            project_id,
            blocking_count,
            [v.artifact for v in violations if v.blocking],
        )

    return result


# ─── Private helpers ─────────────────────────────────────────────────────────

def _file_in_list(filename: str, file_list: list[str]) -> bool:
    """Check if a filename (basename or exact path) is in the file list."""
    for f in file_list:
        if f == filename or f.endswith(f"/{filename}") or f.endswith(f"\\{filename}"):
            return True
    return False


def _read_package_json(path: Path) -> dict | None:
    """Read and parse package.json, returning None if invalid."""
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("validate: failed to read package.json at %s: %s", path, exc)
    return None


def _find_matching_files(
    file_list: list[str],
    patterns: list[re.Pattern],
) -> list[str]:
    """Return files from the list matching any of the given patterns."""
    matches = []
    for f in file_list:
        # Normalise to forward slashes for matching
        normalised = f.replace("\\", "/")
        for pattern in patterns:
            if pattern.match(normalised):
                matches.append(f)
                break
    return matches


def _scan_for_test_files(
    project_dir: Path,
    patterns: list[re.Pattern],
) -> list[str]:
    """Walk the project directory looking for test files."""
    matches = []
    if not project_dir.exists():
        return matches

    for root, _dirs, files in os.walk(project_dir):
        for fname in files:
            full_path = Path(root) / fname
            rel_path = full_path.relative_to(project_dir).as_posix()
            for pattern in patterns:
                if pattern.match(rel_path):
                    matches.append(rel_path)
                    break
    return matches


def _guess_python_agent(backend_files: list[str]) -> str:
    """Guess which agent owns Python files."""
    if backend_files:
        return "backend"
    return "frontend"


# ─── Import-Dependency Reconciliation ────────────────────────────────────────

def _scan_node_imports(project_dir: Path) -> dict[str, set[str]]:
    """
    Scan all JS/TS files in project_dir for external imports.

    Returns a dict mapping root package name → set of files that import it.
    Only bare specifiers are returned (not ./relative paths).
    Node built-in modules are excluded.

    Examples:
        require("jsdom")                 → {"jsdom": {"test/app.test.js"}}
        import React from "react"        → {"react": {"src/App.jsx"}}
        import "@testing-library/react"  → {"@testing-library/react": {...}}
        require("./utils")               → excluded (relative)
        require("fs")                    → excluded (builtin)
    """
    imports: dict[str, set[str]] = {}

    if not project_dir.exists():
        return imports

    for root, dirs, files in os.walk(project_dir):
        # Skip node_modules and hidden directories
        dirs[:] = [
            d for d in dirs
            if d != "node_modules" and not d.startswith(".")
        ]
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in _JS_EXTENSIONS or (Path(root) / fname).is_symlink():
                continue

            full_path = Path(root) / fname
            rel_path = full_path.relative_to(project_dir).as_posix()

            try:
                content = full_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            # Extract all import specifiers from this file
            specifiers: set[str] = set()
            for pattern in (
                _REQUIRE_PATTERN,
                _IMPORT_FROM_PATTERN,
                _IMPORT_BARE_PATTERN,
                _DYNAMIC_IMPORT_PATTERN,
            ):
                specifiers.update(pattern.findall(content))

            for spec in specifiers:
                if spec.startswith("node:"):
                    continue  # Runtime built-ins are never npm dependencies.
                root_pkg = _get_root_package(spec)
                if root_pkg and root_pkg not in _NODE_BUILTINS:
                    imports.setdefault(root_pkg, set()).add(rel_path)

    return imports


def _get_root_package(specifier: str) -> str:
    """
    Extract the root package name from an import specifier.

    "jsdom"                     → "jsdom"
    "jsdom/lib/jsdom"           → "jsdom"
    "@testing-library/react"    → "@testing-library/react"
    "@scope/pkg/sub"            → "@scope/pkg"
    "node:fs"                   → "fs"
    """
    # Strip node: protocol prefix
    if specifier.startswith("node:"):
        specifier = specifier[5:]

    if specifier.startswith("@"):
        # Scoped package: @scope/name or @scope/name/sub
        parts = specifier.split("/")
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
        return specifier
    else:
        # Regular package: name or name/sub
        return specifier.split("/")[0]


def _reconcile_imports_vs_manifest(
    imported: dict[str, set[str]],
    declared: set[str],
) -> dict[str, set[str]]:
    """
    Compare imported packages against declared dependencies.

    Returns dict of missing packages → files that import them.
    """
    missing: dict[str, set[str]] = {}
    for pkg, files in imported.items():
        if pkg not in declared:
            missing[pkg] = files
    return missing
