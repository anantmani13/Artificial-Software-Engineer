"""Debugger agent: fixes browser test failures and console errors (max 3 attempts)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.coder import extract_html, save_html
from src.llm import extract_token_usage, get_fast_llm, get_llm, invoke_with_retry, merge_token_usage
from src.state import AppPlan, BrowserTestReport, BuilderState

DEBUGGER_SYSTEM_PROMPT = """You are the Debugger agent in an AI app builder.
You receive an index.html file that failed headless browser testing, along with the
console errors, page errors, and failed acceptance tests.

Rules:
- Diagnose the root cause carefully.
- Fix ONLY what is broken without removing working features.
- Keep everything in one self-contained index.html (no external CDNs or scripts).
- Avoid alert()/confirm()/prompt().
- Return ONLY the complete fixed HTML document starting with <!DOCTYPE html>.
"""


def debugger_node(
    state: BuilderState,
    llm: Any = None,
    outputs_dir: Path | None = None,
) -> dict[str, Any]:
    """Repair the generated index.html using the latest BrowserTestReport."""
    report: BrowserTestReport | None = state.get("test_report")
    plan: AppPlan | None = state.get("plan")
    html_code = state.get("html_code", "")

    if report is None or plan is None:
        raise RuntimeError("Debugger requires both test_report and plan.")

    attempt = int(state.get("debug_attempts") or 0) + 1
    model = llm or (get_fast_llm() if state.get("fast_mode") else get_llm())

    failed_tests = [t for t in report.test_results if not t.passed]
    report_text = report.model_dump_json(indent=2)
    failed_summary = "\n".join(
        f"- [{t.id}] {t.description}: {t.details}" for t in failed_tests
    ) or "None"

    messages = [
        SystemMessage(content=DEBUGGER_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Attempt {attempt} fix.\n\n"
                f"App plan:\n{plan.model_dump_json(indent=2)}\n\n"
                f"Failed tests:\n{failed_summary}\n\n"
                f"Full browser test report:\n{report_text}\n\n"
                f"Current index.html:\n{html_code}\n\n"
                "Return the complete fixed index.html now."
            )
        ),
    ]

    response = invoke_with_retry(lambda: model.invoke(messages))
    fixed_html = extract_html(response.content)
    if "<html" not in fixed_html.lower() or "</html>" not in fixed_html.lower():
        raise RuntimeError("Debugger output does not look like a complete HTML document.")

    output_file = save_html(plan.project_name, fixed_html, base_dir=outputs_dir)
    usage = extract_token_usage(response)
    new_version = int(state.get("version") or 0) + 1
    history = list(state.get("version_history") or [])
    history.append(
        {
            "version": new_version,
            "reason": f"Debugger fix attempt {attempt}",
            "output_path": str(output_file),
            "html_code": fixed_html,
        }
    )

    return {
        "html_code": fixed_html,
        "output_path": str(output_file),
        "debug_attempts": attempt,
        "version": new_version,
        "version_history": history,
        "token_usage": merge_token_usage(state.get("token_usage"), usage),
    }
