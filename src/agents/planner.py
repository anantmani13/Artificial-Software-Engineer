"""Planner agent: turns a user request into features and acceptance tests."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm import extract_token_usage, get_fast_llm, invoke_with_retry, merge_token_usage
from src.state import AppPlan, BuilderState

PLANNER_SYSTEM_PROMPT = """You are the Planner agent in an AI app builder.
Your job is to convert the user's request into a crisp, practical plan for a
single self-contained HTML file (HTML + CSS + vanilla JavaScript, no external
libraries, no CDN links, no backend).

Guidelines:
- Keep the scope realistic and clean so it works reliably in one index.html.
- Choose a short lowercase kebab-case project_name (letters, digits, hyphens only).
- Write 3 to 8 concrete features.
- Write 3 to 8 testable acceptance tests with clear expected outcomes that a
  human or headless browser can verify by clicking, typing, or checking visible text.
- In ui_notes, specify a cohesive color palette, visual mood, layout sections
  (e.g. hero with illustration, feature cards, interactive area), and what inline
  SVG graphics, icons, or HTML5 Canvas visuals to include for a Lovable-style polish.
- If the user provided revision feedback on a previous plan, update the plan to
  address every point in their feedback while keeping the good parts.
"""


def sanitize_project_name(name: str) -> str:
    """Convert any string into a safe lowercase kebab-case folder name."""
    slug = name.lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    slug = slug.strip("-")
    return slug or "generated-app"


def planner_node(state: BuilderState, llm: Any = None) -> dict[str, Any]:
    """Generate or revise an AppPlan from the user's request."""
    model = llm or get_fast_llm()
    structured_model = model.with_structured_output(AppPlan, include_raw=True)

    user_prompt = f"User request:\n{state['user_request']}"
    previous_plan = state.get("plan")
    feedback = (state.get("feedback") or "").strip()

    if previous_plan and feedback:
        user_prompt += (
            f"\n\nPrevious plan:\n{previous_plan.model_dump_json(indent=2)}"
            f"\n\nUser feedback to apply:\n{feedback}"
        )

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]

    response = invoke_with_retry(lambda: structured_model.invoke(messages))
    plan: AppPlan = response["parsed"]
    if plan is None:
        raw_error = response.get("parsing_error")
        raise RuntimeError(f"Planner failed to return a valid plan: {raw_error}")

    plan = plan.model_copy(update={"project_name": sanitize_project_name(plan.project_name)})
    usage = extract_token_usage(response.get("raw"))

    return {
        "plan": plan,
        "approved": False,
        "feedback": "",
        "token_usage": merge_token_usage(state.get("token_usage"), usage),
    }
