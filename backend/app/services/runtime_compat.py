"""
Runtime Compatibility Manager — ensures sandbox environments are compatible
with generated project toolchains.

Architecture reference: Sandbox Compatibility Layer

Design principles:
- Generic, rule-based system — NOT one-off patches per issue.
- Each CompatRule has a detection condition and a fix action.
- Rules are applied idempotently — safe to re-run.
- Zero LLM cost, ~2ms per project.
- Extensible: adding a new compatibility fix = adding a new CompatRule.

Known compatibility issues handled:
- jest-environment-jsdom: TextEncoder/TextDecoder not defined
- jest-environment-jsdom: structuredClone not defined
- jest-environment-jsdom: fetch not defined (Node 18+)
- CSS/asset imports in Jest: require moduleNameMapper
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# COMPAT RULE DEFINITION
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class CompatFix:
    """A single fix applied by a compatibility rule."""
    file_path: str        # Relative path in the project (e.g. "jest.setup.js")
    content: str          # Complete file content to write
    description: str      # Human-readable explanation of what was fixed


@dataclass(frozen=True)
class CompatRule:
    """
    A runtime compatibility rule.

    Each rule has:
    - name: unique identifier for logging and dedup
    - description: human-readable explanation
    - detect: function(project_dir, pkg_data) → bool
    - fix: function(project_dir, pkg_data) → list[CompatFix]
    """
    name: str
    description: str
    detect: Callable[[Path, dict | None], bool]
    fix: Callable[[Path, dict | None], list[CompatFix]]


@dataclass
class CompatReport:
    """Result of running the compatibility manager on a project."""
    fixes_applied: list[CompatFix] = field(default_factory=list)
    rules_matched: list[str] = field(default_factory=list)
    rules_skipped: list[str] = field(default_factory=list)

    @property
    def had_fixes(self) -> bool:
        return len(self.fixes_applied) > 0

    def to_dict(self) -> dict:
        return {
            "had_fixes": self.had_fixes,
            "fixes_applied": [
                {"file": f.file_path, "description": f.description}
                for f in self.fixes_applied
            ],
            "rules_matched": self.rules_matched,
            "rules_skipped": self.rules_skipped,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# DETECTION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _has_jsdom_env(project_dir: Path, pkg_data: dict | None) -> bool:
    """Check if the project uses jest-environment-jsdom."""
    if pkg_data is None:
        return False

    # Check devDependencies
    dev_deps = set(pkg_data.get("devDependencies", {}).keys())
    all_deps = dev_deps | set(pkg_data.get("dependencies", {}).keys())
    if "jest-environment-jsdom" in all_deps or "jsdom" in all_deps:
        return True

    # Check jest config in package.json
    jest_config = pkg_data.get("jest", {})
    if isinstance(jest_config, dict):
        if jest_config.get("testEnvironment") == "jsdom":
            return True

    # Check for standalone jest.config.js
    for config_name in ("jest.config.js", "jest.config.ts", "jest.config.mjs"):
        config_path = project_dir / config_name
        if config_path.exists():
            try:
                content = config_path.read_text(encoding="utf-8", errors="replace")
                if "jsdom" in content:
                    return True
            except OSError:
                pass

    return False


def _has_existing_jest_setup(project_dir: Path, pkg_data: dict | None) -> bool:
    """Check if the project already has a jest setup file that handles polyfills."""
    # Check for common setup file names
    setup_names = [
        "jest.setup.js", "jest.setup.ts", "jest.setup.mjs",
        "jest.setup.cjs", "src/setupTests.js", "src/setupTests.ts",
    ]
    for name in setup_names:
        setup_path = project_dir / name
        if setup_path.exists():
            try:
                content = setup_path.read_text(encoding="utf-8", errors="replace")
                # Check if it already polyfills TextEncoder
                if "TextEncoder" in content:
                    return True
            except OSError:
                pass

    # Check if jest config already references setupFiles
    if pkg_data:
        jest_config = pkg_data.get("jest", {})
        if isinstance(jest_config, dict):
            setup_files = jest_config.get("setupFiles", [])
            setup_after = jest_config.get("setupFilesAfterFramework", [])
            if setup_files or setup_after:
                # There's existing setup — check if any file handles TextEncoder
                for sf in (setup_files or []) + (setup_after or []):
                    sf_path = project_dir / sf.lstrip("./")
                    if sf_path.exists():
                        try:
                            content = sf_path.read_text(encoding="utf-8", errors="replace")
                            if "TextEncoder" in content:
                                return True
                        except OSError:
                            pass

    return False


def _has_css_imports_in_tests(project_dir: Path, pkg_data: dict | None) -> bool:
    """Check if test files import CSS/SCSS/assets that Jest can't handle."""
    if not project_dir.exists():
        return False

    css_import_pattern = re.compile(
        r"""(?:import|require)\s*\(?['"].*\.(?:css|scss|sass|less|svg|png|jpg|gif)['"]"""
    )

    for root, dirs, files in os.walk(project_dir):
        dirs[:] = [d for d in dirs if d != "node_modules" and not d.startswith(".")]
        for fname in files:
            if not fname.endswith((".test.js", ".test.ts", ".test.jsx", ".test.tsx",
                                   ".spec.js", ".spec.ts", ".spec.jsx", ".spec.tsx")):
                continue
            fpath = Path(root) / fname
            try:
                content = fpath.read_text(encoding="utf-8", errors="replace")
                if css_import_pattern.search(content):
                    return True
            except OSError:
                pass

    return False


def _jest_config_has_module_mapper(project_dir: Path, pkg_data: dict | None) -> bool:
    """Check if jest already has moduleNameMapper configured."""
    if pkg_data:
        jest_config = pkg_data.get("jest", {})
        if isinstance(jest_config, dict) and jest_config.get("moduleNameMapper"):
            return True

    for config_name in ("jest.config.js", "jest.config.ts"):
        config_path = project_dir / config_name
        if config_path.exists():
            try:
                content = config_path.read_text(encoding="utf-8", errors="replace")
                if "moduleNameMapper" in content:
                    return True
            except OSError:
                pass

    return False


# ═══════════════════════════════════════════════════════════════════════════════
# FIX FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

# The polyfill content for jest.setup.js
_JEST_POLYFILL_SETUP = """\
// Auto-injected by ForgeMind Runtime Compatibility Manager
// Polyfills required for jest-environment-jsdom compatibility
// See: https://github.com/jestjs/jest/issues/12340

const { TextEncoder, TextDecoder } = require("util");

// jest-environment-jsdom replaces the global object and drops these Node.js builtins
if (typeof global.TextEncoder === "undefined") {
  global.TextEncoder = TextEncoder;
}
if (typeof global.TextDecoder === "undefined") {
  global.TextDecoder = TextDecoder;
}

// structuredClone (Node 17+, but lost under jsdom globals)
if (typeof global.structuredClone === "undefined") {
  global.structuredClone = (val) => JSON.parse(JSON.stringify(val));
}

// fetch (Node 18+, but lost under jsdom globals)
if (typeof global.fetch === "undefined") {
  try {
    global.fetch = require("node-fetch");
  } catch (_) {
    // node-fetch not installed — skip
  }
}
"""


def _fix_jsdom_polyfills(project_dir: Path, pkg_data: dict | None) -> list[CompatFix]:
    """
    Inject a jest.setup.js with polyfills and wire it into jest config.

    This fix is idempotent — if the file already exists and has TextEncoder,
    it's a no-op.
    """
    fixes: list[CompatFix] = []
    setup_filename = "jest.setup.js"
    setup_path = project_dir / setup_filename

    # Write the polyfill file
    setup_path.write_text(_JEST_POLYFILL_SETUP, encoding="utf-8")
    fixes.append(CompatFix(
        file_path=setup_filename,
        content=_JEST_POLYFILL_SETUP,
        description=(
            "Injected jest.setup.js with TextEncoder/TextDecoder/structuredClone "
            "polyfills for jest-environment-jsdom compatibility"
        ),
    ))

    # Wire into jest config in package.json
    if pkg_data is not None:
        jest_config = pkg_data.get("jest", {})
        if not isinstance(jest_config, dict):
            jest_config = {}

        # Add setupFiles if not already present
        setup_files = jest_config.get("setupFiles", [])
        if f"./{setup_filename}" not in setup_files and setup_filename not in setup_files:
            setup_files = [f"./{setup_filename}"] + list(setup_files)
            jest_config["setupFiles"] = setup_files
            pkg_data["jest"] = jest_config

            # Write updated package.json
            pkg_json_path = project_dir / "package.json"
            pkg_json_path.write_text(
                json.dumps(pkg_data, indent=2) + "\n",
                encoding="utf-8",
            )
            fixes.append(CompatFix(
                file_path="package.json",
                content="(updated jest.setupFiles)",
                description=(
                    f'Added "./jest.setup.js" to jest.setupFiles in package.json'
                ),
            ))

    return fixes


# CSS/asset module mapper identity transform
_JEST_CSS_STUB = """\
// Auto-injected by ForgeMind Runtime Compatibility Manager
// Identity stub for CSS/asset imports in Jest tests
module.exports = {};
"""


def _fix_css_module_mapper(project_dir: Path, pkg_data: dict | None) -> list[CompatFix]:
    """
    Inject a CSS/asset stub and configure moduleNameMapper in jest config.
    """
    fixes: list[CompatFix] = []
    stub_filename = "__mocks__/styleMock.js"
    stub_path = project_dir / stub_filename

    # Create __mocks__ directory and stub file
    stub_path.parent.mkdir(parents=True, exist_ok=True)
    stub_path.write_text(_JEST_CSS_STUB, encoding="utf-8")
    fixes.append(CompatFix(
        file_path=stub_filename,
        content=_JEST_CSS_STUB,
        description="Created CSS/asset stub for Jest moduleNameMapper",
    ))

    # Wire into package.json jest config
    if pkg_data is not None:
        jest_config = pkg_data.get("jest", {})
        if not isinstance(jest_config, dict):
            jest_config = {}

        module_mapper = jest_config.get("moduleNameMapper", {})
        css_pattern = r"\.(css|scss|sass|less)$"
        asset_pattern = r"\.(svg|png|jpg|jpeg|gif|webp)$"

        if css_pattern not in module_mapper:
            module_mapper[css_pattern] = f"<rootDir>/{stub_filename}"
        if asset_pattern not in module_mapper:
            module_mapper[asset_pattern] = f"<rootDir>/{stub_filename}"

        jest_config["moduleNameMapper"] = module_mapper
        pkg_data["jest"] = jest_config

        pkg_json_path = project_dir / "package.json"
        pkg_json_path.write_text(
            json.dumps(pkg_data, indent=2) + "\n",
            encoding="utf-8",
        )
        fixes.append(CompatFix(
            file_path="package.json",
            content="(updated jest.moduleNameMapper)",
            description="Added CSS/asset moduleNameMapper to jest config in package.json",
        ))

    return fixes


# ═══════════════════════════════════════════════════════════════════════════════
# COMPAT RULE REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════

# Detection: uses jsdom AND doesn't already have polyfill setup
def _detect_jsdom_polyfill(project_dir: Path, pkg_data: dict | None) -> bool:
    return (
        _has_jsdom_env(project_dir, pkg_data)
        and not _has_existing_jest_setup(project_dir, pkg_data)
    )


# Detection: CSS imports in tests AND no moduleNameMapper
def _detect_css_in_tests(project_dir: Path, pkg_data: dict | None) -> bool:
    return (
        _has_css_imports_in_tests(project_dir, pkg_data)
        and not _jest_config_has_module_mapper(project_dir, pkg_data)
    )


# The global registry of compatibility rules.
# Order matters: rules are applied in sequence.
COMPAT_RULES: list[CompatRule] = [
    CompatRule(
        name="jsdom_polyfills",
        description=(
            "jest-environment-jsdom replaces the global object, losing Node.js "
            "builtins like TextEncoder, TextDecoder, structuredClone, and fetch. "
            "This rule injects a jest.setup.js with polyfills."
        ),
        detect=_detect_jsdom_polyfill,
        fix=_fix_jsdom_polyfills,
    ),
    CompatRule(
        name="css_module_mapper",
        description=(
            "Jest cannot parse CSS/SCSS/asset imports. This rule adds a "
            "moduleNameMapper to jest config that stubs out style/asset imports."
        ),
        detect=_detect_css_in_tests,
        fix=_fix_css_module_mapper,
    ),
]


# ═══════════════════════════════════════════════════════════════════════════════
# COMPATIBILITY MANAGER
# ═══════════════════════════════════════════════════════════════════════════════

class RuntimeCompatManager:
    """
    Manages runtime compatibility between generated projects and sandbox environments.

    Usage:
        manager = RuntimeCompatManager()
        report = manager.apply(project_dir)
        if report.had_fixes:
            logger.info("Applied %d compatibility fixes", len(report.fixes_applied))
    """

    def __init__(self, rules: list[CompatRule] | None = None) -> None:
        self._rules = rules if rules is not None else COMPAT_RULES

    def apply(self, project_dir: Path, pkg_data: dict | None = None) -> CompatReport:
        """
        Apply all matching compatibility rules to a project.

        Args:
            project_dir: Path to the project workspace.
            pkg_data: Parsed package.json data (optional, will be loaded if not provided).

        Returns:
            CompatReport with all fixes applied and rules matched.
        """
        report = CompatReport()

        # Load package.json if not provided
        if pkg_data is None:
            pkg_json_path = project_dir / "package.json"
            if pkg_json_path.exists():
                try:
                    pkg_data = json.loads(
                        pkg_json_path.read_text(encoding="utf-8")
                    )
                except (json.JSONDecodeError, OSError) as exc:
                    logger.warning(
                        "compat: failed to read package.json at %s: %s",
                        pkg_json_path, exc,
                    )

        for rule in self._rules:
            try:
                if rule.detect(project_dir, pkg_data):
                    logger.info(
                        "compat: rule '%s' matched — applying fix",
                        rule.name,
                    )
                    fixes = rule.fix(project_dir, pkg_data)
                    report.fixes_applied.extend(fixes)
                    report.rules_matched.append(rule.name)
                else:
                    report.rules_skipped.append(rule.name)
            except Exception as exc:
                logger.error(
                    "compat: rule '%s' failed: %s", rule.name, exc,
                    exc_info=True,
                )
                report.rules_skipped.append(rule.name)

        if report.had_fixes:
            logger.info(
                "compat: applied %d fixes from %d rules for %s",
                len(report.fixes_applied),
                len(report.rules_matched),
                project_dir.name,
            )
        else:
            logger.debug(
                "compat: no fixes needed for %s (checked %d rules)",
                project_dir.name,
                len(self._rules),
            )

        return report


# Module-level singleton
_manager: RuntimeCompatManager | None = None


def get_compat_manager() -> RuntimeCompatManager:
    """Get the module-level RuntimeCompatManager singleton."""
    global _manager
    if _manager is None:
        _manager = RuntimeCompatManager()
    return _manager


def apply_runtime_compat(project_dir: Path) -> CompatReport:
    """
    Convenience function: apply all compatibility fixes to a project.

    Called by the sandbox service before the TEST execution phase.
    """
    return get_compat_manager().apply(project_dir)
