"""Coder agent: writes or updates a single self-contained index.html."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.planner import sanitize_project_name
from src.config import OUTPUTS_DIR
from src.llm import extract_token_usage, get_fast_llm, get_llm, invoke_with_retry, merge_token_usage
from src.state import AppPlan, BuilderState, CriticReview

CODER_SYSTEM_PROMPT = """You are the Coder agent in an AI app builder.
Given an approved app plan, write a single, complete, self-contained index.html file.

Strict rules:
- Put all CSS inside a <style> tag in <head>.
- Put all JavaScript inside a <script> tag at the end of <body>.
- Do NOT use external CDNs, external fonts, external images, or external scripts.
- Craft a polished, Lovable-quality design:
  * Cohesive CSS custom-property color palette, subtle gradients, soft shadows, crisp spacing, and responsive CSS Grid/Flexbox layouts.
  * Smooth micro-interactions, hover transitions, and subtle CSS keyframe animations (respecting prefers-reduced-motion).
  * Rich self-contained graphics: use crisp inline <svg> icons, illustrations, hero artwork, decorative shapes, and HTML5 <canvas> visuals/charts where appropriate.
  * For website/landing-page requests, build a complete visual layout (navbar, hero section with custom inline SVG artwork, feature cards with icons, interactive section, and footer).
  * Keep typography clean using refined system font stacks and clear visual hierarchy.
- Implement every feature and satisfy every acceptance test in the plan.
- Write clean, bug-free vanilla JavaScript with zero console errors.
- Avoid alert()/confirm()/prompt(); render all feedback inside the page.
- Use clear semantic HTML, accessible labels, and stable IDs/roles for buttons and inputs.
- Return ONLY the raw HTML document starting with <!DOCTYPE html>.
"""


def extract_html(content: Any) -> str:
    """Normalize LLM message content and strip markdown code fences if present."""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        text = "\n".join(parts)
    else:
        text = str(content)

    text = text.strip()

    fence_match = re.search(r"```(?:html)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    return text


def save_html(project_name: str, html_code: str, base_dir: Path | None = None) -> Path:
    """Save generated HTML to outputs/<project-name>/index.html."""
    safe_name = sanitize_project_name(project_name)
    root = base_dir or OUTPUTS_DIR
    project_dir = root / safe_name
    project_dir.mkdir(parents=True, exist_ok=True)
    output_file = project_dir / "index.html"
    output_file.write_text(html_code, encoding="utf-8")
    return output_file


def _build_coder_prompt(state: BuilderState, plan: AppPlan) -> str:
    parts = [
        f"Original user request:\n{state['user_request']}",
        f"Approved plan:\n{plan.model_dump_json(indent=2)}",
    ]

    retrieved = (state.get("retrieved_context") or "").strip()
    if retrieved:
        parts.append(
            "Relevant verified reference patterns from skill memory "
            "(adapt carefully, do not copy blindly):\n"
            f"{retrieved}"
        )

    edit_request = (state.get("edit_request") or "").strip()
    existing_html = (state.get("html_code") or "").strip()
    if edit_request and existing_html:
        parts.append(
            f"Current index.html:\n{existing_html}\n\n"
            f"User edit request to apply while preserving working features:\n{edit_request}"
        )

    critic_review: CriticReview | None = state.get("critic_review")
    if critic_review and critic_review.suggestions and existing_html and not edit_request:
        suggestions = "\n".join(f"- {s}" for s in critic_review.suggestions)
        parts.append(
            f"Current index.html:\n{existing_html}\n\n"
            f"Visual design improvements from Critic (score {critic_review.score}/10):\n"
            f"{suggestions}\n\n"
            "Apply these design improvements without breaking any existing functionality."
        )

    parts.append("Generate the complete index.html now.")
    return "\n\n".join(parts)


def coder_node(
    state: BuilderState,
    llm: Any = None,
    outputs_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate or refine index.html and write it to disk."""
    plan: AppPlan | None = state.get("plan")
    if plan is None:
        raise RuntimeError("Coder cannot run without an approved plan.")

    ref_image_url = (state.get("reference_image_url") or "").strip()
    use_fast = bool(state.get("fast_mode")) and not ref_image_url
    model = llm or (get_fast_llm() if use_fast else get_llm())
    prompt_text = _build_coder_prompt(state, plan)
    if ref_image_url:
        human_content: Any = [
            {
                "type": "text",
                "text": (
                    f"{prompt_text}\n\n"
                    "Match the layout, visual hierarchy, colors, and structure shown in the attached UI mockup."
                ),
            },
            {"type": "image_url", "image_url": {"url": ref_image_url}},
        ]
    else:
        human_content = prompt_text

    messages = [
        SystemMessage(content=CODER_SYSTEM_PROMPT),
        HumanMessage(content=human_content),
    ]

    response = invoke_with_retry(lambda: model.invoke(messages))
    html_code = extract_html(response.content)

    if "<html" not in html_code.lower() or "</html>" not in html_code.lower():
        raise RuntimeError("Coder output does not look like a complete HTML document.")

    output_file = save_html(plan.project_name, html_code, base_dir=outputs_dir)
    usage = extract_token_usage(response)
    new_version = int(state.get("version") or 0) + 1
    history = list(state.get("version_history") or [])
    reason = "Initial build"
    if state.get("edit_request"):
        reason = f"Edit: {state['edit_request']}"
    elif state.get("critic_review") and state["critic_review"].should_refine:
        reason = "Critic visual polish"

    history.append(
        {
            "version": new_version,
            "reason": reason,
            "output_path": str(output_file),
            "html_code": html_code,
        }
    )

    update: dict[str, Any] = {
        "html_code": html_code,
        "output_path": str(output_file),
        "token_usage": merge_token_usage(state.get("token_usage"), usage),
        "version": new_version,
        "version_history": history,
        "edit_request": "",
    }
    if state.get("critic_review") and state["critic_review"].should_refine:
        update["critic_applied"] = True
    return update
