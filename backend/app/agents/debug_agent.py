"""
Debug Agent — Tier 2: Code Generation

Fixes failing tests and compilation errors by analyzing test output
and producing targeted file patches.

Architecture reference: Section 3.11
"""

from __future__ import annotations

import json
import logging
from typing import ClassVar

from pydantic import BaseModel, Field

from app.agents.base import AgentInput, AgentOutput, BaseAgent
from app.db.enums import AgentRole, AgentTier, MemoryType

logger = logging.getLogger(__name__)


# ─── Input / Output Schemas ──────────────────────────────────────────────────

class DebugInput(AgentInput):
    """Input schema for the Debug Agent."""
    test_failures: list[dict] = Field(default_factory=list)
    raw_output: str = ""  # Full stdout+stderr from the failed command
    execution_phase: str = "TEST"  # "INSTALL" | "TEST" | "BUILD"
    frontend_files: list[str] = Field(default_factory=list)
    backend_files: list[str] = Field(default_factory=list)
    api_contract: dict | None = None
    attempt: int = 1
    previous_patches: list[dict] = Field(default_factory=list)  # Patches from prior attempts
    post_deploy_issues: list[dict] = Field(default_factory=list)


class FilePatch(BaseModel):
    """A file patch produced by the Debug Agent."""
    file_path: str
    description: str = ""
    content: str  # Complete new file content


class DebugOutput(AgentOutput):
    """Output schema for the Debug Agent."""
    failure_class: str = "SOURCE_BUG"  # SOURCE_BUG|TEST_BUG|ENVIRONMENT|DEPENDENCY
    patches: list[dict] = Field(default_factory=list)
    analysis: str = ""
    confidence: str = "medium"     # high|medium|low
    root_causes: list[str] = Field(default_factory=list)


# ─── Agent Implementation ────────────────────────────────────────────────────

class DebugAgent(BaseAgent[DebugInput, DebugOutput]):
    """
    Tier 2: Code Generation — Debug Agent

    Analyzes test failures and compilation errors, produces targeted
    file patches to fix issues. Used in both the debug loop (max 5 cycles)
    and post-deployment debug loop (max 2 cycles).
    """

    name: ClassVar[str] = "debug"
    role: ClassVar[AgentRole] = AgentRole.DEBUG_FIX
    tier: ClassVar[AgentTier] = AgentTier.CODE_GEN
    input_schema: ClassVar[type] = DebugInput
    output_schema: ClassVar[type] = DebugOutput

    def get_temperature(self) -> float:
        return 0.1  # Precise fixes

    def get_max_tokens(self) -> int:
        return 16384  # Patches can be long (full file rewrites)

    def get_memory_types(self) -> list[str]:
        return ["bug_fix", "code_pattern"]

    def get_memory_query(self, input_data: DebugInput) -> str:
        # Summarise the failure types for semantic search
        failure_types = set()
        for f in input_data.test_failures[:5]:
            if isinstance(f, dict):
                failure_types.add(f.get("test_name", f.get("error", ""))[:100])
        for issue in input_data.post_deploy_issues[:3]:
            if isinstance(issue, dict):
                failure_types.add(issue.get("description", "")[:100])
        return f"Bug fix patterns for: {'; '.join(failure_types)}"

    async def execute(self, input_data: DebugInput) -> DebugOutput:
        memory_context = self.format_memory_context()

        post_deploy = ""
        if input_data.post_deploy_issues:
            post_deploy = f"\n## Post-Deployment Issues\n{json.dumps(input_data.post_deploy_issues[:10], indent=2)}\n"

        # Include raw command output so the LLM sees actual errors even when
        # the structured failure list is sparse or empty.
        raw_section = ""
        if input_data.raw_output:
            # Truncate to last 8000 chars — errors are usually at the tail
            trimmed = input_data.raw_output[-8000:]
            raw_section = f"\n## Raw {input_data.execution_phase} Output\n```\n{trimmed}\n```\n"

        # Phase-specific guidance
        phase = input_data.execution_phase
        phase_guidance = {
            "INSTALL": (
                "The failure occurred during DEPENDENCY INSTALLATION (e.g. npm install, pip install). "
                "Common causes: invalid package names, version conflicts, missing or malformed "
                "manifest files (package.json, requirements.txt). Fix the manifest file."
            ),
            "TEST": (
                "The failure occurred during TEST EXECUTION. "
                "Analyze the test output and fix the source code or test files."
            ),
            "BUILD": (
                "The failure occurred during the PRODUCTION BUILD (e.g. npm run build, webpack). "
                "Common causes: TypeScript errors, import issues, missing modules. "
                "Fix the source code so the build succeeds."
            ),
        }.get(phase, "Analyze the failures below.")

        # ── P0: Read actual source file contents from workspace ──────────
        all_paths = list(input_data.frontend_files) + list(input_data.backend_files)
        prioritized = _prioritize_files(
            all_paths,
            input_data.test_failures,
            input_data.raw_output,
        )
        source_section = await self._read_project_files(prioritized)

        # ── P1: Format previous patch history ────────────────────────────
        patch_history_section = _format_patch_history(input_data.previous_patches)

        user_prompt = f"""## Debug Request (Attempt {input_data.attempt})

## Execution Phase
**{phase}** — {phase_guidance}

## Failures
{json.dumps(input_data.test_failures[:20], indent=2)}
{raw_section}
## API Contract
{json.dumps(input_data.api_contract, indent=2) if input_data.api_contract else "Not provided"}
{source_section}
{patch_history_section}
{post_deploy}
{memory_context}

Analyze the {phase} failures and raw output above. For each failure:
1. Read the ACTUAL source code provided in the "Source Files" section
2. Cross-reference with the test expectations
3. Identify the root cause in the specific file
4. Produce a complete new file content (not a diff)

IMPORTANT: The source code above is the CURRENT state of the project files.
Your patches must be based on this actual code, not guesses.
{f"You have {input_data.attempt - 1} previous failed attempt(s). Review the patch history to avoid repeating the same fixes." if input_data.attempt > 1 else ""}

Return patches as JSON as defined in your system prompt.
Include root_cause analysis and confidence level."""

        response = await self.call_llm(prompt=user_prompt, expect_json=True)
        raw = self.parse_json(response.content)

        patches = raw.get("patches", [])
        validated = []
        for p in patches[:20]:  # Cap at 20 patches
            try:
                validated.append(FilePatch.model_validate(p).model_dump())
            except Exception:
                validated.append(p)

        # Parse and validate failure classification
        valid_classes = {"SOURCE_BUG", "TEST_BUG", "ENVIRONMENT", "DEPENDENCY"}
        failure_class = raw.get("failure_class", "SOURCE_BUG")
        if failure_class not in valid_classes:
            logger.warning(
                "debug: invalid failure_class '%s', defaulting to SOURCE_BUG",
                failure_class,
            )
            failure_class = "SOURCE_BUG"

        # ── Override: detect filesystem/environment failures ──
        # The LLM may misclassify ENOTEMPTY as DEPENDENCY and patch
        # package.json.  These are sandbox environment failures that the
        # sandbox layer recovers from — the Debug Agent should not try to
        # "fix" them by modifying manifests.
        env_override = _detect_environment_failure(
            input_data.raw_output, phase,
        )
        if env_override:
            if failure_class != env_override:
                logger.info(
                    "debug: overriding failure_class %s → %s "
                    "(environment error pattern detected in raw output)",
                    failure_class, env_override,
                )
            failure_class = env_override
            # Strip patches that only touch manifest files — they won't help
            validated = _strip_manifest_patches(validated)

        output = DebugOutput(
            failure_class=failure_class,
            patches=validated,
            analysis=raw.get("analysis", ""),
            confidence=raw.get("confidence", "medium"),
            root_causes=raw.get("root_causes", []),
        )

        # Write patched files to workspace
        for patch in validated:
            file_path = patch.get("file_path", "")
            content = patch.get("content", "")
            if file_path and content:
                await self.write_file(file_path, content)

        # Store successful fixes as bug_fix memory
        if validated and input_data.attempt > 1:
            # Only store after successful retry — indicates a real fix
            fix_summary = {
                "failures": [f.get("test_name", "") for f in input_data.test_failures[:5]],
                "fixes": [p.get("description", "") for p in validated[:5]],
                "attempt": input_data.attempt,
            }
            await self.store_memory(
                content=json.dumps(fix_summary),
                memory_type=MemoryType.BUG_FIX.value,
            )

        logger.info(
            "debug: attempt=%d patches=%d confidence=%s failure_class=%s files_read=%d",
            input_data.attempt, len(validated), output.confidence,
            failure_class, len(prioritized),
        )
        return output

    # ─── File reading with context budget ─────────────────────────────────

    async def _read_project_files(
        self,
        prioritized_paths: list[str],
        *,
        max_files: int = 15,
        per_file_cap: int = 5000,
        total_budget: int = 40000,
    ) -> str:
        """
        Read project files from the workspace and format them for the LLM prompt.

        Files are read in priority order (error-referenced first, then tests,
        then source). Each file is capped at per_file_cap chars and the total
        output is capped at total_budget chars.

        Returns a formatted string with file contents for prompt injection.
        """
        sections: list[str] = []
        total_chars = 0
        files_read = 0
        files_skipped: list[str] = []

        for path in prioritized_paths[:max_files]:
            content = await self.read_file(path)
            if content is None:
                continue

            # Per-file cap
            truncated = False
            if len(content) > per_file_cap:
                content = content[:per_file_cap]
                truncated = True

            # Total budget check
            entry_size = len(path) + len(content) + 30  # overhead for formatting
            if total_chars + entry_size > total_budget:
                files_skipped.append(path)
                continue

            # Determine language hint for syntax highlighting
            lang = _guess_lang(path)
            trunc_note = " (truncated)" if truncated else ""
            sections.append(f"### {path}{trunc_note}\n```{lang}\n{content}\n```")
            total_chars += entry_size
            files_read += 1

        # Add any remaining paths that weren't read
        remaining = prioritized_paths[max_files:]
        files_skipped.extend(remaining)

        if not sections:
            logger.warning("debug: no source files could be read from workspace")
            return "\n## Source Files\nNo source files could be read from the workspace.\n"

        header = f"## Source Files ({files_read} files read)"
        if files_skipped:
            header += f"\n*{len(files_skipped)} files skipped due to context budget: {', '.join(files_skipped[:5])}*"

        logger.info(
            "debug: read %d source files (%d chars), skipped %d",
            files_read, total_chars, len(files_skipped),
        )

        return f"\n{header}\n\n" + "\n\n".join(sections) + "\n"


# ─── Module-level helpers (pure functions, testable) ─────────────────────────

def _guess_lang(path: str) -> str:
    """Guess syntax highlighting language from file extension."""
    ext_map = {
        ".js": "javascript", ".jsx": "javascript",
        ".ts": "typescript", ".tsx": "typescript",
        ".py": "python",
        ".html": "html", ".htm": "html",
        ".css": "css", ".scss": "scss",
        ".json": "json",
        ".md": "markdown",
        ".yaml": "yaml", ".yml": "yaml",
        ".sh": "bash",
        ".sql": "sql",
    }
    for ext, lang in ext_map.items():
        if path.endswith(ext):
            return lang
    return ""


def _extract_mentioned_files(
    test_failures: list[dict],
    raw_output: str,
) -> set[str]:
    """
    Extract file paths mentioned in error messages and raw output.

    Parses structured test failures and scans raw output for file references
    to identify which files are most relevant to the current errors.
    """
    mentioned: set[str] = set()

    # From structured test failures
    for failure in test_failures:
        if not isinstance(failure, dict):
            continue
        # Direct file reference
        file_ref = failure.get("file", "")
        if file_ref:
            # Strip leading ./ and any line:col suffix
            clean = file_ref.lstrip("./").split(":")[0]
            if clean:
                mentioned.add(clean)
        # Scan error message for file paths
        error_msg = failure.get("error", "")
        mentioned.update(_scan_text_for_paths(error_msg))

    # From raw output — scan for common path patterns
    if raw_output:
        # Only scan last 4000 chars of raw output for efficiency
        mentioned.update(_scan_text_for_paths(raw_output[-4000:]))

    return mentioned


def _scan_text_for_paths(text: str) -> set[str]:
    """Scan text for file path references like 'app.js', 'src/utils.ts', etc."""
    import re
    paths: set[str] = set()

    # Match patterns like: at Object.<anonymous> (./app.js:15:3)
    # or: FAIL test/app.test.js
    # or: Cannot find module './utils'
    # or: in src/components/App.jsx
    pattern = re.compile(
        r"""(?:^|\s|[(/'"])"""            # preceded by whitespace, paren, quote, slash
        r"""((?:\.{0,2}/)?"""             # optional ./ or ../
        r"""(?:src|test|tests|lib|__tests__|__mocks__)?/?"""  # optional common dirs
        r"""[\w./-]+"""                   # path characters
        r"""\.(?:js|jsx|ts|tsx|py|html|css|json|mjs|cjs))"""  # file extension
        r"""(?=[\s:),'";\]]|$)""",        # followed by delimiter
        re.MULTILINE,
    )

    for match in pattern.finditer(text):
        path = match.group(1).lstrip("./")
        # Filter out node_modules paths and very long paths
        if "node_modules" not in path and len(path) < 100:
            paths.add(path)

    return paths


def _prioritize_files(
    all_paths: list[str],
    test_failures: list[dict],
    raw_output: str,
) -> list[str]:
    """
    Sort project files by debugging relevance.

    Priority order:
    1. Files mentioned in error messages (highest — directly implicated)
    2. Test files (high — contain the failing assertions)
    3. Package manifest files (medium — config issues)
    4. Source files (normal — application code)
    5. Style/asset files (lowest — rarely cause test failures)

    Returns deduplicated list in priority order.
    """
    mentioned = _extract_mentioned_files(test_failures, raw_output)

    tier_error: list[str] = []      # Files referenced in errors
    tier_test: list[str] = []       # Test files
    tier_manifest: list[str] = []   # package.json, jest.config.js, etc.
    tier_source: list[str] = []     # Application source
    tier_style: list[str] = []      # CSS, images, etc.

    _TEST_PATTERNS = {"test", "spec", "__tests__"}
    _MANIFEST_NAMES = {
        "package.json", "jest.config.js", "jest.config.ts",
        "jest.setup.js", "jest.setup.ts", "tsconfig.json",
        "requirements.txt", "pyproject.toml",
    }
    _STYLE_EXTS = {".css", ".scss", ".sass", ".less", ".svg", ".png", ".jpg"}

    seen: set[str] = set()

    for path in all_paths:
        if path in seen:
            continue
        seen.add(path)

        basename = path.rsplit("/", 1)[-1] if "/" in path else path

        # Classify
        if path in mentioned or basename in mentioned:
            tier_error.append(path)
        elif any(p in path.lower() for p in _TEST_PATTERNS):
            tier_test.append(path)
        elif basename in _MANIFEST_NAMES:
            tier_manifest.append(path)
        elif any(path.endswith(ext) for ext in _STYLE_EXTS):
            tier_style.append(path)
        else:
            tier_source.append(path)

    # Also add any mentioned files not in all_paths (e.g. referenced in errors
    # but not in the state file list)
    for m in mentioned:
        if m not in seen:
            tier_error.append(m)
            seen.add(m)

    prioritized = tier_error + tier_test + tier_manifest + tier_source + tier_style

    if tier_error:
        logger.info(
            "debug: file priority — %d error-referenced, %d test, %d manifest, "
            "%d source, %d style",
            len(tier_error), len(tier_test), len(tier_manifest),
            len(tier_source), len(tier_style),
        )

    return prioritized


def _format_patch_history(previous_patches: list[dict]) -> str:
    """
    Format previous patch history for inclusion in the debug prompt.

    Includes file paths and descriptions (NOT full file contents — those
    would blow the context budget). The goal is to tell the LLM what was
    already tried so it doesn't repeat the same fix.
    """
    if not previous_patches:
        return ""

    lines = [
        "\n## Previous Patch History (DO NOT repeat these fixes)\n",
        "The following patches were applied in previous debug attempts but "
        "**did not resolve the failures**. You MUST try a DIFFERENT approach.\n",
    ]

    for i, patch in enumerate(previous_patches[-15:], 1):  # Last 15 patches max
        fp = patch.get("file_path", "unknown")
        desc = patch.get("description", "no description")
        # Include a short content preview (first 200 chars) so the LLM
        # understands the approach that was tried
        content = patch.get("content", "")
        preview = content[:200].replace("\n", " ") if content else ""
        if len(content) > 200:
            preview += "..."

        lines.append(f"### Failed Patch #{i}: `{fp}`")
        lines.append(f"**What was tried:** {desc}")
        if preview:
            lines.append(f"**Code preview:** `{preview}`")
        lines.append("")

    return "\n".join(lines)


# ─── Filesystem / environment error patterns ──────────────────────────────

# npm / OS error codes and messages that indicate sandbox environment failures,
# NOT missing dependencies or source code bugs.  When these appear during
# INSTALL, the Debug Agent should classify as ENVIRONMENT and NOT modify
# manifest files (package.json, etc.).
_ENVIRONMENT_ERROR_PATTERNS: list[str] = [
    "ENOTEMPTY",           # directory not empty (stale rename target)
    "EEXIST",              # file already exists
    "EBUSY",               # resource busy or locked
    "EACCES",              # permission denied
    "EPERM",               # operation not permitted
    "ENOMEM",              # out of memory
    "ENOSPC",              # no space left on device
    "directory not empty",
    "No space left on device",
    # npm-specific rename failures inside node_modules
    "rename '",            # npm error path involving rename
    # Timeout patterns — install exceeded time limit
    "Command timed out",
    "timed out after",
]

# Manifest files that should NOT be patched for environment failures.
_MANIFEST_FILES: frozenset[str] = frozenset({
    "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "requirements.txt", "pyproject.toml", "Pipfile", "Pipfile.lock",
    "pom.xml", "build.gradle", "build.gradle.kts", "gradle.lockfile",
    "tsconfig.json",
})


def _detect_environment_failure(
    raw_output: str,
    execution_phase: str,
) -> str | None:
    """
    Pre-classify known environment/filesystem failures before trusting LLM.

    Only checks INSTALL-phase failures — TEST and BUILD failures with
    these patterns are unlikely and should still be LLM-classified.

    Returns 'ENVIRONMENT' if a pattern is matched, None otherwise.
    """
    if execution_phase != "INSTALL" or not raw_output:
        return None

    for pattern in _ENVIRONMENT_ERROR_PATTERNS:
        if pattern in raw_output:
            logger.info(
                "debug: detected environment error pattern '%s' in INSTALL output",
                pattern,
            )
            return "ENVIRONMENT"

    return None


def _strip_manifest_patches(patches: list[dict]) -> list[dict]:
    """
    Remove patches targeting manifest/lockfiles from the patch list.

    When the failure is classified as ENVIRONMENT, modifying package.json
    or requirements.txt won't help — the problem is in the sandbox, not
    the dependency list.  Source/test file patches are kept in case the
    LLM also identified legitimate source code fixes.
    """
    kept: list[dict] = []
    stripped: list[str] = []

    for patch in patches:
        fp = patch.get("file_path", "")
        basename = fp.rsplit("/", 1)[-1] if "/" in fp else fp

        if basename in _MANIFEST_FILES:
            stripped.append(fp)
        else:
            kept.append(patch)

    if stripped:
        logger.info(
            "debug: stripped %d manifest patches for ENVIRONMENT failure: %s",
            len(stripped), stripped,
        )

    return kept
