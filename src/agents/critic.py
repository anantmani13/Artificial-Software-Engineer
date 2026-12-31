"""Critic agent (Phase 8): reviews a Playwright screenshot for visual improvements."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm import extract_token_usage, get_llm, invoke_with_retry, merge_token_usage
from src.state import BrowserTestReport, BuilderState, CriticReview

CRITIC_SYSTEM_PROMPT = """You are the Critic agent in an AI app builder.
Review the provided screenshot of a generated web app.
Focus on visual polish, spacing, contrast, typography, alignment, and usability.
Set should_refine=True ONLY if there are meaningful improvements worth making (score < 8).
Be specific and actionable in suggestions so the Coder can apply them safely.
"""


def _encode_image_data_url(image_path: Path) -> str:
    raw = image_path.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def critic_node(state: BuilderState, llm: Any = None) -> dict[str, Any]:
    """Review the app screenshot and return structured design feedback."""
    report: BrowserTestReport | None = state.get("test_report")
    if not report or not report.screenshot_path:
        return {"critic_review": None}

    shot_path = Path(report.screenshot_path)
    if not shot_path.exists():
        return {"critic_review": None}

    model = llm or get_llm()
    structured = model.with_structured_output(CriticReview, include_raw=True)
    data_url = _encode_image_data_url(shot_path)

    messages = [
        SystemMessage(content=CRITIC_SYSTEM_PROMPT),
        HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        f"User request: {state.get('user_request', '')}\n"
                        f"Test summary: {report.summary}\n"
                        "Review this screenshot and suggest concrete design improvements."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": data_url},
                },
            ]
        ),
    ]

    response = invoke_with_retry(lambda: structured.invoke(messages))
    review: CriticReview = response["parsed"]
    usage = extract_token_usage(response.get("raw"))

    return {
        "critic_review": review,
        "token_usage": merge_token_usage(state.get("token_usage"), usage),
    }
