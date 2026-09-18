#!/usr/bin/env python3
"""
Browser E2E Verifier — runs INSIDE the forgemind-browser Docker container.

Accepts test configuration via JSON on stdin or as a file path argument.
Outputs structured JSON results to stdout.

Usage (inside container):
    echo '{"url": "http://app:3000", "tests": [...]}' | python browser_verifier.py
    python browser_verifier.py /tmp/test_config.json

Supported step actions:
    navigate      - Navigate to a URL or path
    fill          - Fill an input element with text
    click         - Click an element
    assert_text_visible    - Assert text is visible on the page
    assert_element_exists  - Assert an element matching selector exists
    assert_element_count   - Assert count of elements matching selector
    wait          - Wait for a specified number of milliseconds

If no structured tests are provided, a generic smoke test is run:
    1. Page loads successfully
    2. HTTP response is 2xx
    3. Page has visible content
    4. No fatal console/page errors
"""

from __future__ import annotations

import json
import sys
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class StepResult:
    """Result of a single test step execution."""
    action: str
    selector: str | None = None
    passed: bool = True
    error: str | None = None
    duration_ms: float = 0.0


@dataclass
class TestResult:
    """Result of a single named test."""
    id: str
    description: str = ""
    passed: bool = True
    steps: list[dict] = field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0


# Classification constants
BROWSER_PASS = "BROWSER_PASS"
BROWSER_APP_FAILURE = "BROWSER_APP_FAILURE"
BROWSER_INFRA_FAILURE = "BROWSER_INFRA_FAILURE"


@dataclass
class VerificationResult:
    """Overall verification result."""
    passed: bool = True
    classification: str = BROWSER_PASS  # BROWSER_PASS | BROWSER_APP_FAILURE | BROWSER_INFRA_FAILURE
    url: str = ""
    smoke_test_passed: bool = True
    console_errors: list[str] = field(default_factory=list)
    page_title: str = ""
    has_visible_content: bool = False
    test_results: list[dict] = field(default_factory=list)
    screenshot_path: str | None = None
    error: str | None = None
    total_tests: int = 0
    passing_tests: int = 0
    failing_tests: int = 0


def run_verification(config: dict) -> VerificationResult:
    """
    Main entry point. Runs smoke test + structured tests.

    Args:
        config: {
            "url": "http://...",
            "timeout_ms": 30000,
            "tests": [
                {
                    "id": "test-id",
                    "description": "...",
                    "steps": [
                        {"action": "fill", "selector": "#input", "value": "text"},
                        {"action": "click", "selector": "#btn"},
                        {"action": "assert_text_visible", "text": "expected"},
                    ]
                }
            ]
        }
    """
    import time

    url = config.get("url", "")
    timeout_ms = config.get("timeout_ms", 30000)
    tests = config.get("tests", [])

    result = VerificationResult(url=url)

    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                ],
            )
            context = browser.new_context(
                viewport={"width": 1280, "height": 720},
                ignore_https_errors=True,
            )
            page = context.new_page()

            # Collect console errors
            console_errors: list[str] = []
            page_errors: list[str] = []

            page.on("console", lambda msg: (
                console_errors.append(f"[{msg.type}] {msg.text}")
                if msg.type in ("error", "warning") else None
            ))
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            # ── Smoke Test ──
            try:
                response = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)

                if response is None:
                    result.smoke_test_passed = False
                    result.error = "No response received"
                elif response.status >= 400:
                    result.smoke_test_passed = False
                    result.error = f"HTTP {response.status}"
                else:
                    result.smoke_test_passed = True

                # Check for visible content
                page.wait_for_timeout(500)  # Let JS render
                body_text = page.evaluate("document.body?.innerText?.trim() || ''")
                result.has_visible_content = len(body_text) > 0
                result.page_title = page.title()

                if not result.has_visible_content:
                    result.smoke_test_passed = False
                    result.error = "Page has no visible content"

            except Exception as exc:
                result.smoke_test_passed = False
                result.error = f"Smoke test failed: {exc}"

            # Filter console errors — ignore non-fatal ones
            fatal_errors = [
                e for e in console_errors + page_errors
                if not _is_ignorable_console_error(e)
            ]
            result.console_errors = fatal_errors

            if fatal_errors:
                result.smoke_test_passed = False
                if not result.error:
                    result.error = f"{len(fatal_errors)} console error(s)"

            # ── Structured Tests ──
            if result.smoke_test_passed and tests:
                for test_config in tests:
                    test_result = _run_single_test(page, test_config, timeout_ms)
                    result.test_results.append(asdict(test_result))
                    result.total_tests += 1
                    if test_result.passed:
                        result.passing_tests += 1
                    else:
                        result.failing_tests += 1
            elif not tests:
                # No structured tests — smoke test is sufficient
                result.total_tests = 1
                result.passing_tests = 1 if result.smoke_test_passed else 0
                result.failing_tests = 0 if result.smoke_test_passed else 1

            # Take screenshot — save to shared volume so it survives container deletion
            screenshot_dir = config.get("screenshot_dir")
            try:
                if screenshot_dir:
                    import os
                    os.makedirs(screenshot_dir, exist_ok=True)
                    screenshot_path = f"{screenshot_dir}/screenshot.png"
                else:
                    screenshot_path = "/tmp/verification_screenshot.png"
                page.screenshot(path=screenshot_path, full_page=True)
                result.screenshot_path = screenshot_path
            except Exception as exc:
                # Screenshot failure is non-critical
                result.screenshot_path = None

            # Determine pass/fail and classify
            result.passed = result.smoke_test_passed and result.failing_tests == 0
            if result.passed:
                result.classification = BROWSER_PASS
            else:
                result.classification = BROWSER_APP_FAILURE

            browser.close()

    except ImportError as exc:
        result.passed = False
        result.classification = BROWSER_INFRA_FAILURE
        result.error = f"Playwright not installed: {exc}"
    except Exception as exc:
        result.passed = False
        result.classification = BROWSER_INFRA_FAILURE
        result.error = f"Browser verification error: {exc}"

    return result


def _run_single_test(page: Any, test_config: dict, timeout_ms: int) -> TestResult:
    """Execute a single structured test with its steps."""
    import time

    test_id = test_config.get("id", "unnamed")
    description = test_config.get("description", "")
    steps = test_config.get("steps", [])

    test_result = TestResult(id=test_id, description=description)
    start = time.monotonic()

    for step in steps:
        step_result = _execute_step(page, step, timeout_ms)
        test_result.steps.append(asdict(step_result))

        if not step_result.passed:
            test_result.passed = False
            test_result.error = f"Step '{step.get('action')}' failed: {step_result.error}"
            break

    test_result.duration_ms = (time.monotonic() - start) * 1000
    return test_result


def _execute_step(page: Any, step: dict, timeout_ms: int) -> StepResult:
    """Execute a single test step."""
    import time

    action = step.get("action", "")
    selector = step.get("selector")
    value = step.get("value", "")
    text = step.get("text", "")
    count = step.get("count")
    wait_ms = step.get("ms", step.get("milliseconds", 1000))

    start = time.monotonic()
    result = StepResult(action=action, selector=selector)

    try:
        if action == "navigate":
            url = step.get("url", value)
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)

        elif action == "fill":
            if not selector:
                raise ValueError("fill requires a selector")
            page.wait_for_selector(selector, timeout=timeout_ms)
            page.fill(selector, value)

        elif action == "click":
            if not selector:
                raise ValueError("click requires a selector")
            page.wait_for_selector(selector, timeout=timeout_ms)
            page.click(selector)
            # Small delay for any UI updates after click
            page.wait_for_timeout(300)

        elif action == "assert_text_visible":
            if not text:
                raise ValueError("assert_text_visible requires 'text'")
            locator = page.get_by_text(text, exact=False)
            locator.wait_for(state="visible", timeout=timeout_ms)

        elif action == "assert_element_exists":
            if not selector:
                raise ValueError("assert_element_exists requires a selector")
            page.wait_for_selector(selector, timeout=timeout_ms)

        elif action == "assert_element_count":
            if not selector:
                raise ValueError("assert_element_count requires a selector")
            if count is None:
                raise ValueError("assert_element_count requires 'count'")
            # Wait briefly for elements to render
            page.wait_for_timeout(300)
            actual_count = page.locator(selector).count()
            if actual_count != count:
                raise AssertionError(
                    f"Expected {count} elements matching '{selector}', found {actual_count}"
                )

        elif action == "wait":
            page.wait_for_timeout(int(wait_ms))

        else:
            raise ValueError(f"Unknown action: {action}")

        result.passed = True

    except Exception as exc:
        result.passed = False
        result.error = str(exc)

    result.duration_ms = (time.monotonic() - start) * 1000
    return result


def _is_ignorable_console_error(error: str) -> bool:
    """Filter out common non-fatal console messages."""
    ignorable_patterns = [
        "favicon.ico",
        "manifest.json",
        "service-worker",
        "DevTools",
        "[HMR]",
        "hot update",
        "Autofocus",
        "third-party cookie",
    ]
    error_lower = error.lower()
    return any(pattern.lower() in error_lower for pattern in ignorable_patterns)


def main():
    """Entry point — read config from stdin or file, run verification, output JSON."""
    config: dict = {}

    if len(sys.argv) > 1:
        # Read from file path argument
        config_path = sys.argv[1]
        with open(config_path, "r") as f:
            config = json.load(f)
    else:
        # Read from stdin
        raw = sys.stdin.read()
        if raw.strip():
            config = json.loads(raw)

    if not config.get("url"):
        print(json.dumps({"passed": False, "error": "No URL provided"}))
        sys.exit(1)

    try:
        result = run_verification(config)
        print(json.dumps(asdict(result), default=str))
    except Exception as exc:
        print(json.dumps({
            "passed": False,
            "error": f"Fatal error: {exc}",
            "traceback": traceback.format_exc(),
        }))
        sys.exit(1)


if __name__ == "__main__":
    main()
