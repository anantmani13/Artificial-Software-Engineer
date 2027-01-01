"""Tester agent: opens generated index.html in headless Playwright and verifies tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm import extract_token_usage, get_fast_llm, invoke_with_retry, merge_token_usage
from src.state import (
    AppPlan,
    BrowserAction,
    BrowserTestReport,
    BrowserTestSpec,
    BrowserTestSuite,
    BuilderState,
    TestCaseResult,
)

TEST_SPEC_SYSTEM_PROMPT = """You are the QA Tester planner in an AI app builder.
Given an HTML document and its acceptance tests, produce concrete Playwright actions
to verify each acceptance test against the exact DOM selectors in the HTML.

Allowed actions:
- click: click an element matching selector
- fill: type value into an input/textarea matching selector
- press: press a keyboard key (value like 'Enter', 'ArrowRight')
- assert_text: check that element matching selector contains value (case-insensitive)
- assert_visible: check that element matching selector is visible
- wait: wait for value milliseconds (e.g. '200')

Use reliable CSS selectors that actually exist in the HTML (prefer #id, then button/input attributes).
Keep each test short and deterministic.
"""


def _execute_action(page: Any, step: BrowserAction) -> None:
    timeout_ms = 3000
    if step.action == "click":
        page.locator(step.selector).first.click(timeout=timeout_ms)
    elif step.action == "fill":
        page.locator(step.selector).first.fill(step.value, timeout=timeout_ms)
    elif step.action == "press":
        if step.selector:
            page.locator(step.selector).first.press(step.value, timeout=timeout_ms)
        else:
            page.keyboard.press(step.value)
    elif step.action == "assert_visible":
        if not page.locator(step.selector).first.is_visible(timeout=timeout_ms):
            raise AssertionError(f"Element '{step.selector}' is not visible")
    elif step.action == "assert_text":
        text = page.locator(step.selector).first.inner_text(timeout=timeout_ms)
        if step.value.lower() not in text.lower():
            # Fall back to input value if selector is an <input> or <textarea>
            try:
                val = page.locator(step.selector).first.input_value(timeout=1000)
                if step.value.lower() in val.lower():
                    return
            except Exception:
                pass
            raise AssertionError(
                f"Expected '{step.value}' in '{step.selector}', got '{text[:120]}'"
            )
    elif step.action == "wait":
        ms = int(step.value) if step.value.isdigit() else 200
        page.wait_for_timeout(ms)


def run_browser_tests(
    html_path: Path,
    test_specs: list[BrowserTestSpec],
    screenshot_path: Path | None = None,
) -> BrowserTestReport:
    """Open html_path in headless Chromium, collect errors, run specs, and capture screenshot."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is not installed. Run: pip install playwright && playwright install chromium"
        ) from exc

    console_errors: list[str] = []
    page_errors: list[str] = []
    results: list[TestCaseResult] = []
    saved_screenshot = ""

    file_url = html_path.resolve().as_uri()
    shot_file = screenshot_path or (html_path.parent / "screenshot.png")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(file_url, wait_until="load", timeout=10000)
            page.wait_for_timeout(200)

            for spec in test_specs:
                try:
                    for step in spec.steps:
                        _execute_action(page, step)
                    results.append(
                        TestCaseResult(
                            id=spec.id,
                            description=spec.description,
                            passed=True,
                            details="Passed all steps",
                        )
                    )
                except Exception as exc:
                    results.append(
                        TestCaseResult(
                            id=spec.id,
                            description=spec.description,
                            passed=False,
                            details=str(exc),
                        )
                    )

            shot_file.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(shot_file), full_page=True)
            saved_screenshot = str(shot_file)
        finally:
            browser.close()

    all_tests_passed = all(r.passed for r in results) if results else True
    no_errors = not console_errors and not page_errors
    passed = all_tests_passed and no_errors

    passed_count = sum(1 for r in results if r.passed)
    summary = (
        f"Tests: {passed_count}/{len(results)} passed | "
        f"Console errors: {len(console_errors)} | Page errors: {len(page_errors)}"
    )

    return BrowserTestReport(
        passed=passed,
        console_errors=console_errors,
        page_errors=page_errors,
        test_results=results,
        screenshot_path=saved_screenshot,
        summary=summary,
    )


def _compact_html_for_tester(html_code: str, max_chars: int = 10000) -> str:
    """Strip bulky inline <style> blocks so Tester selector mapping stays small and fast on Groq."""
    import re

    compact = re.sub(r"<style[^>]*>.*?</style>", "<style>/* omitted */</style>", html_code, flags=re.IGNORECASE | re.DOTALL)
    return compact[:max_chars]


def generate_test_specs(
    plan: AppPlan,
    html_code: str,
    llm: Any = None,
) -> tuple[list[BrowserTestSpec], dict[str, int]]:
    """Ask LLM to map the plan's acceptance tests onto concrete DOM selectors."""
    model = llm or get_fast_llm()
    structured = model.with_structured_output(BrowserTestSuite, include_raw=True)
    messages = [
        SystemMessage(content=TEST_SPEC_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Acceptance tests:\n{plan.model_dump_json(indent=2)}\n\n"
                f"HTML code:\n{_compact_html_for_tester(html_code)}"
            )
        ),
    ]
    response = invoke_with_retry(lambda: structured.invoke(messages))
    suite: BrowserTestSuite = response["parsed"]
    usage = extract_token_usage(response.get("raw"))
    return suite.tests if suite else [], usage


def tester_node(
    state: BuilderState,
    llm: Any = None,
    browser_runner: Any = None,
) -> dict[str, Any]:
    """Run Playwright verification against the generated index.html."""
    output_path_str = state.get("output_path", "")
    if not output_path_str:
        raise RuntimeError("Tester cannot run without output_path.")

    html_path = Path(output_path_str)
    plan: AppPlan | None = state.get("plan")
    html_code = state.get("html_code") or html_path.read_text(encoding="utf-8")
    token_usage = dict(state.get("token_usage") or {})

    fixed_specs_raw = state.get("fixed_test_specs") or []
    if fixed_specs_raw:
        test_specs = [BrowserTestSpec.model_validate(s) for s in fixed_specs_raw]
    elif plan is not None:
        test_specs, spec_usage = generate_test_specs(plan, html_code, llm=llm)
        token_usage = merge_token_usage(token_usage, spec_usage)
    else:
        test_specs = []

    runner = browser_runner or run_browser_tests
    try:
        report: BrowserTestReport = runner(html_path, test_specs)
    except RuntimeError as exc:
        if "Playwright is not installed" in str(exc):
            return {
                "test_report": BrowserTestReport(
                    passed=False,
                    page_errors=[str(exc)],
                    summary="Playwright not installed — skipped browser tests.",
                ),
                "final_status": "tester_unavailable",
                "token_usage": token_usage,
            }
        raise

    return {
        "test_report": report,
        "final_status": "passed" if report.passed else state.get("final_status", ""),
        "token_usage": token_usage,
    }
