"""Phase 4 Chainlit UI: live agent progress, app preview, code view, and chat edits."""

from __future__ import annotations

import uuid
from pathlib import Path

import chainlit as cl

from langgraph.types import Command

from src.checkpoints import get_checkpointer, list_versions, restore_version
from src.config import get_max_debug_attempts, get_model_name, get_rag_mode, get_thinking_level, is_critic_enabled
from src.graph import build_edit_graph, build_graph, resume_approval
from src.state import AppPlan


def _run_graph_with_steps(graph, payload, config: dict) -> tuple[dict, list[str]]:
    """Run graph and collect human-readable per-node progress lines."""
    lines: list[str] = []
    for chunk in graph.stream(payload, config=config, stream_mode="updates"):
        for node_name, update in chunk.items():
            if node_name == "__interrupt__":
                continue
            detail = ""
            if isinstance(update, dict):
                if update.get("test_report") is not None:
                    detail = f" — {update['test_report'].summary}"
                elif update.get("output_path") and node_name in {"coder", "debugger"}:
                    detail = f" — saved {update['output_path']}"
                elif update.get("final_status"):
                    detail = f" — status={update['final_status']}"
            lines.append(f"[{node_name}] done{detail}")
    return graph.get_state(config).values, lines


def _format_plan_markdown(plan: AppPlan) -> str:
    features = "\n".join(f"- {f}" for f in plan.features)
    tests = "\n".join(
        f"- **{t.id}**: {t.description} → *{t.expected_result}*" for t in plan.acceptance_tests
    )
    return (
        f"## {plan.app_title} (`{plan.project_name}`)\n"
        f"{plan.summary}\n\n"
        f"### Features\n{features}\n\n"
        f"### Acceptance Tests\n{tests}\n\n"
        f"**UI Notes:** {plan.ui_notes}"
    )


async def _send_result(result: dict) -> None:
    output_path = result.get("output_path", "")
    html_code = result.get("html_code", "")
    report = result.get("test_report")
    usage = result.get("token_usage") or {}

    lines = [
        f"**Status:** `{result.get('final_status') or 'done'}`",
        f"**Debug attempts:** `{result.get('debug_attempts', 0)}`",
        f"**Tokens:** `{usage.get('total_tokens', 0)}` (in={usage.get('input_tokens', 0)}, out={usage.get('output_tokens', 0)})",
    ]
    if report:
        lines.append(f"**Browser tests:** {report.summary}")
    if output_path:
        lines.append(f"**Saved:** `{output_path}`")

    elements: list = []
    if output_path and Path(output_path).exists():
        elements.append(cl.File(name="index.html", path=output_path, display="inline"))
    if report and report.screenshot_path and Path(report.screenshot_path).exists():
        elements.append(cl.Image(name="preview.png", path=report.screenshot_path, display="inline"))

    await cl.Message(content="\n".join(lines), elements=elements).send()

    if html_code:
        preview = html_code[:4000]
        truncated = "\n<!-- truncated in chat; open attached index.html for full code -->" if len(html_code) > 4000 else ""
        await cl.Message(content=f"```html\n{preview}{truncated}\n```").send()


@cl.on_chat_start
async def on_chat_start() -> None:
    checkpointer = get_checkpointer(persistent=True)
    cl.user_session.set("checkpointer", checkpointer)
    cl.user_session.set("graph", build_graph(checkpointer=checkpointer, enable_testing=True))
    cl.user_session.set("edit_graph", build_edit_graph(checkpointer=checkpointer))
    cl.user_session.set("config", {"configurable": {"thread_id": str(uuid.uuid4())}})
    cl.user_session.set("phase", "idle")  # idle | awaiting_approval | built

    await cl.Message(
        content=(
            "Welcome to **Artificial Software Engineer**! "
            f"(model: `{get_model_name()}`, thinking: `{get_thinking_level()}`, rag: `{get_rag_mode()}`)\n\n"
            "Describe the app you want to build (e.g., *make a calculator* or *build a snake game*).\n"
            "Commands after building: `/versions`, `/restore <n>`, or just type any edit request."
        )
    ).send()


@cl.action_callback("approve_plan")
async def on_approve_plan(action: cl.Action) -> None:
    await action.remove()
    graph = cl.user_session.get("graph")
    config = cl.user_session.get("config")

    async with cl.Step(name="Building & Testing App", type="run") as step:
        step.input = "Approved plan"
        result, lines = await cl.make_async(_run_graph_with_steps)(
            graph, Command(resume={"approved": True, "feedback": ""}), config
        )
        step.output = "\n".join(lines) or f"Status: {result.get('final_status') or 'done'}"

    cl.user_session.set("phase", "built")
    await _send_result(result)


@cl.action_callback("revise_plan")
async def on_revise_plan(action: cl.Action) -> None:
    await action.remove()
    await cl.Message(content="Reply with the changes you want and the Planner will revise the plan.").send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    text = message.content.strip()
    if not text:
        return

    graph = cl.user_session.get("graph")
    edit_graph = cl.user_session.get("edit_graph")
    config = cl.user_session.get("config")
    phase = cl.user_session.get("phase")

    # Version history commands
    if text.lower() == "/versions":
        versions = list_versions(graph, config)
        if not versions:
            await cl.Message(content="No saved versions yet.").send()
            return
        body = "\n".join(f"- **v{v['version']}**: {v['reason']} (`{v['output_path']}`)" for v in versions)
        await cl.Message(content=f"### Version History\n{body}").send()
        return

    if text.lower().startswith("/restore "):
        try:
            ver = int(text.split()[1])
            restored = restore_version(graph, config, ver)
            await cl.Message(
                content=f"Restored as **v{restored['version']}** → `{restored['output_path']}`"
            ).send()
        except Exception as exc:
            await cl.Message(content=f"Could not restore: {exc}").send()
        return

    if phase == "awaiting_approval":
        async with cl.Step(name="Planner (Revising)", type="llm") as step:
            step.input = text
            await cl.make_async(resume_approval)(graph, config, False, text)
            plan: AppPlan | None = graph.get_state(config).values.get("plan")
            step.output = plan.app_title if plan else "No plan"

        if plan:
            actions = [
                cl.Action(name="approve_plan", payload={"ok": True}, label="Approve & Build"),
                cl.Action(name="revise_plan", payload={"ok": False}, label="Request Changes"),
            ]
            await cl.Message(content=_format_plan_markdown(plan), actions=actions).send()
        return

    if phase == "built":
        async with cl.Step(name="Editor (Applying Chat Edit)", type="run") as step:
            step.input = text
            current_state = dict(graph.get_state(config).values)
            current_state["edit_request"] = text
            current_state["debug_attempts"] = 0
            result, lines = await cl.make_async(_run_graph_with_steps)(edit_graph, current_state, config)
            step.output = "\n".join(lines) or f"Status: {result.get('final_status') or 'done'}"
        await _send_result(result)
        return

    # New build request
    async with cl.Step(name="Planner", type="llm") as step:
        step.input = text
        await cl.make_async(graph.invoke)(
            {
                "user_request": text,
                "plan": None,
                "approved": False,
                "feedback": "",
                "html_code": "",
                "output_path": "",
                "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "debug_attempts": 0,
                "max_debug_attempts": get_max_debug_attempts(),
                "rag_mode": get_rag_mode(),
                "enable_critic": is_critic_enabled(),
                "critic_applied": False,
                "version": 0,
                "version_history": [],
            },
            config=config,
        )
        plan = graph.get_state(config).values.get("plan")
        step.output = plan.app_title if plan else "No plan"

    if plan:
        cl.user_session.set("phase", "awaiting_approval")
        actions = [
            cl.Action(name="approve_plan", payload={"ok": True}, label="Approve & Build"),
            cl.Action(name="revise_plan", payload={"ok": False}, label="Request Changes"),
        ]
        await cl.Message(content=_format_plan_markdown(plan), actions=actions).send()
