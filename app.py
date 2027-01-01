"""Chainlit UI: real-time agent steps, settings panel, app preview, and chat edits."""

from __future__ import annotations

import base64
import difflib
import mimetypes
import sqlite3
import uuid
import webbrowser
from pathlib import Path

import chainlit as cl
from chainlit.input_widget import Select, Switch
from chainlit.server import app as fastapi_app
from fastapi.responses import HTMLResponse, Response
from langgraph.types import Command

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.coder import save_html
from src.agents.planner import sanitize_project_name
from src.agents.retrieval import retrieval_node
from src.checkpoints import get_checkpointer, list_versions, restore_version
from src.config import (
    CHECKPOINT_DB,
    OUTPUTS_DIR,
    get_database_url,
    get_max_debug_attempts,
    get_model_name,
    get_rag_mode,
    get_thinking_level,
    is_critic_enabled,
    is_fast_mode,
    is_oauth_configured,
)


def _find_unfinished_threads(graph, limit: int = 5) -> list[dict]:
    """Return recent LangGraph checkpoint threads that have not finished yet."""
    if not CHECKPOINT_DB.exists():
        return []
    conn = sqlite3.connect(str(CHECKPOINT_DB))
    try:
        rows = conn.execute(
            "SELECT thread_id, MAX(rowid) AS last_id FROM checkpoints "
            "GROUP BY thread_id ORDER BY last_id DESC LIMIT ?",
            (limit * 3,),
        ).fetchall()
    except Exception:
        return []
    finally:
        conn.close()

    unfinished: list[dict] = []
    for (tid, _) in rows:
        try:
            st = graph.get_state({"configurable": {"thread_id": str(tid)}})
        except Exception:
            continue
        if st and st.next:
            plan = st.values.get("plan") if st.values else None
            title = plan.app_title if plan else (st.values.get("user_request", "Untitled App")[:50] if st.values else "Untitled App")
            unfinished.append(
                {
                    "thread_id": str(tid),
                    "title": title,
                    "next_nodes": list(st.next),
                    "awaiting_approval": "human_approval" in st.next,
                }
            )
            if len(unfinished) >= limit:
                break
    return unfinished
from src.graph import build_edit_graph, build_graph, resume_approval
from src.llm import get_fast_llm, invoke_with_retry
from src.state import AcceptanceTest, AppPlan
from src.storage import (
    download_app_artifact,
    is_cloud_storage_configured,
    make_chainlit_storage_client,
    upload_app_artifact,
)


async def _serve_playable_app(user_id: str, thread_id: str, filename: str) -> Response:
    """Serve saved HTML from Supabase Storage with text/html so users can actually play it."""
    if ".." in user_id or ".." in thread_id or ".." in filename:
        return Response("Invalid path", status_code=400)
    data = await cl.make_async(download_app_artifact)(user_id, thread_id, filename)
    if data is not None:
        return HTMLResponse(content=data.decode("utf-8", errors="replace"))
    return Response("App not found in cloud storage.", status_code=404)


# Insert before Chainlit's catch-all route so /play/... always renders HTML instead of the SPA
from fastapi.routing import APIRoute

if not any(getattr(r, "path", "") == "/play/{user_id}/{thread_id}/{filename}" for r in fastapi_app.routes):
    fastapi_app.routes.insert(
        0,
        APIRoute(
            "/play/{user_id}/{thread_id}/{filename}",
            _serve_playable_app,
            methods=["GET"],
        ),
    )

if is_oauth_configured():

    @cl.oauth_callback
    async def oauth_callback(
        provider_id: str,
        token: str,
        raw_user_data: dict[str, str],
        default_user: cl.User,
        id_token: str | None = None,
    ) -> cl.User | None:
        return default_user


if get_database_url():

    @cl.data_layer
    def get_data_layer():
        from chainlit.data.sql_alchemy import SQLAlchemyDataLayer

        class PersistentSQLAlchemyDataLayer(SQLAlchemyDataLayer):
            async def create_step(self, step_dict):
                # Keep top-level chat messages un-nested so resumed threads always display every reply.
                if step_dict.get("type") in {"user_message", "assistant_message"}:
                    step_dict = {**step_dict, "parentId": None}
                return await super().create_step(step_dict)

            async def update_step(self, step_dict):
                if step_dict.get("type") in {"user_message", "assistant_message"}:
                    step_dict = {**step_dict, "parentId": None}
                return await super().update_step(step_dict)

        return PersistentSQLAlchemyDataLayer(
            conninfo=get_database_url(),
            storage_provider=make_chainlit_storage_client(),
        )


def _answer_from_retrieval(query: str, rag_mode: str) -> tuple[str, list[str]]:
    """Run Pinecone + CRAG/Self-RAG (+ DuckDuckGo fallback) and synthesize a short answer."""
    effective_mode = rag_mode if rag_mode in {"basic", "crag_self_rag"} else "crag_self_rag"
    rag_out = retrieval_node(
        {"user_request": query, "plan": None, "rag_mode": effective_mode, "token_usage": {}}
    )
    context = (rag_out.get("retrieved_context") or "").strip()
    trace = list(rag_out.get("rag_trace") or [])

    if not context:
        return (
            "No strongly relevant matches were found in Pinecone skill memory or DuckDuckGo "
            "for that query.",
            trace,
        )

    llm = get_fast_llm()
    messages = [
        SystemMessage(
            content=(
                "Answer the user's question concisely using ONLY the retrieved context below. "
                "If the context contains code patterns, summarize how they work cleanly."
            )
        ),
        HumanMessage(content=f"Question: {query}\n\nRetrieved context:\n{context}"),
    ]
    response = invoke_with_retry(lambda: llm.invoke(messages))
    content = response.content
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        answer = "\n".join(p for p in parts if p).strip()
    else:
        answer = str(content).strip()
    return answer, trace


def _parse_attachments(elements: list) -> dict[str, str]:
    """Extract spec text, uploaded HTML code, and reference mockup image URL."""
    spec_parts: list[str] = []
    uploaded_html = ""
    uploaded_name = ""
    image_data_url = ""

    for el in elements or []:
        path_str = getattr(el, "path", None)
        if not path_str:
            continue
        p = Path(path_str)
        if not p.exists():
            continue
        ext = p.suffix.lower()
        name = getattr(el, "name", p.name)

        if ext in {".html", ".htm"}:
            uploaded_html = p.read_text(encoding="utf-8", errors="ignore")
            uploaded_name = sanitize_project_name(Path(name).stem)
        elif ext in {".txt", ".md"}:
            content = p.read_text(encoding="utf-8", errors="ignore").strip()
            if content:
                spec_parts.append(f"--- Attached Spec: {name} ---\n{content[:8000]}")
        elif ext == ".pdf":
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(p))
                pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
                if pdf_text:
                    spec_parts.append(f"--- Attached PDF: {name} ---\n{pdf_text[:8000]}")
            except Exception:
                spec_parts.append(f"--- Attached PDF: {name} (install pypdf to extract PDF text) ---")
        elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
            mime = mimetypes.guess_type(str(p))[0] or "image/png"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            image_data_url = f"data:{mime};base64,{b64}"

    return {
        "spec_text": "\n\n".join(spec_parts),
        "html_code": uploaded_html,
        "html_name": uploaded_name,
        "image_data_url": image_data_url,
    }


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


_NODE_PROGRESS: dict[str, tuple[int, str]] = {
    "human_approval": (15, "Plan approved — starting build…"),
    "retrieval": (35, "Retrieval done — writing code…"),
    "coder": (65, "Code generated — testing in browser…"),
    "tester": (82, "Browser test finished…"),
    "debugger": (72, "Fix applied — re-testing in browser…"),
    "alignment_check": (88, "Output check done…"),
    "critic": (93, "Visual review done…"),
    "finalize": (96, "Finalizing build…"),
    "save_skill": (99, "Saved to memory…"),
}


def _progress_bar(pct: int, width: int = 16) -> str:
    filled = round((pct / 100) * width)
    return "█" * filled + "░" * (width - filled) + f" {pct}%"


async def _stream_graph_live(graph, payload, config: dict) -> dict:
    """Show a live updating progress bar + per-node step details so the UI never looks stuck."""
    status_msg = cl.Message(content=f"`{_progress_bar(10)}` Starting build…")
    await status_msg.send()

    def _next_chunk(iterator):
        return next(iterator, None)

    iterator = iter(graph.stream(payload, config=config, stream_mode="updates"))
    while True:
        chunk = await cl.make_async(_next_chunk)(iterator)
        if chunk is None:
            break
        for node_name, update in chunk.items():
            if node_name == "__interrupt__":
                continue
            detail = "Completed"
            if isinstance(update, dict):
                if update.get("test_report") is not None:
                    detail = update["test_report"].summary
                elif update.get("output_path") and node_name in {"coder", "debugger"}:
                    detail = f"Saved `{update['output_path']}`"
                elif update.get("debug_attempts") and node_name == "debugger":
                    detail = f"Fix attempt {update['debug_attempts']}"
                elif update.get("rag_trace"):
                    detail = "\n".join(update["rag_trace"][-3:])
                elif update.get("critic_review") is not None:
                    r = update["critic_review"]
                    detail = f"Score {r.score}/10 (refine={r.should_refine})"
                elif update.get("final_status"):
                    detail = f"Status: `{update['final_status']}`"

            pct, label = _NODE_PROGRESS.get(node_name, (50, f"Finished {node_name}…"))
            status_msg.content = f"`{_progress_bar(pct)}` {label}"
            await status_msg.update()

            async with cl.Step(name=f"Agent: {node_name}", type="run") as step:
                step.output = detail

    status_msg.content = f"`{_progress_bar(100)}` Ready!"
    await status_msg.update()
    return graph.get_state(config).values


async def _send_result(result: dict) -> None:
    output_path = result.get("output_path", "")
    html_code = result.get("html_code", "")
    report = result.get("test_report")
    review = result.get("critic_review")
    rag_trace = result.get("rag_trace") or []
    usage = result.get("token_usage") or {}

    rag_sources: list[str] = []
    if any("retrieve(" in line or "basic_rag:" in line for line in rag_trace):
        rag_sources.append("Pinecone")
    if any("web_fallback:" in line and "no results" not in line for line in rag_trace):
        rag_sources.append("DuckDuckGo")
    rag_label = " + ".join(rag_sources) if rag_sources else (result.get("rag_mode") or "none")

    lines = [
        f"**Status:** `{result.get('final_status') or 'done'}` | "
        f"**Version:** `v{result.get('version', 1)}` | "
        f"**Debug attempts:** `{result.get('debug_attempts', 0)}`",
        f"**Tokens:** `{usage.get('total_tokens', 0)}` "
        f"(in={usage.get('input_tokens', 0)}, out={usage.get('output_tokens', 0)}) | "
        f"**RAG:** `{rag_label}`",
    ]
    if review is not None:
        lines.append(f"**Visual Critic Score:** `{review.score}/10` (refined=`{result.get('critic_applied', False)}`)")
    if report:
        lines.append(f"**Browser tests:** {report.summary}")
    if output_path:
        lines.append(f"**Saved:** `{output_path}`")

    # Persist large generated files (HTML / screenshots up to 100 MB+) to Supabase Storage when configured
    user = cl.user_session.get("user")
    user_id = getattr(user, "identifier", "anonymous") if user else "anonymous"
    config = cl.user_session.get("config") or {}
    thread_id = config.get("configurable", {}).get("thread_id", "default")
    cloud_html_url = ""
    if is_cloud_storage_configured() and output_path and Path(output_path).exists():
        cloud_html_url = await cl.make_async(upload_app_artifact)(
            user_id, thread_id, Path(output_path), "text/html"
        )
        if report and report.screenshot_path and Path(report.screenshot_path).exists():
            await cl.make_async(upload_app_artifact)(
                user_id, thread_id, Path(report.screenshot_path), "image/png"
            )
    if cloud_html_url:
        safe_user = (user_id or "anonymous").replace("@", "_at_").replace("/", "_")
        play_path = f"/play/{safe_user}/{thread_id}/{Path(output_path).name}"
        lines.append(
            f"**Play Live App:** [Open Playable App]({play_path}) · "
            f"[Raw File]({cloud_html_url})"
        )

    elements: list = []
    actions: list[cl.Action] = []
    if output_path and Path(output_path).exists():
        elements.append(cl.File(name="index.html", path=output_path, display="inline"))
        actions.append(
            cl.Action(
                name="open_in_browser",
                payload={"path": output_path},
                label="Open App in Browser",
            )
        )
    if report and report.screenshot_path and Path(report.screenshot_path).exists():
        elements.append(cl.Image(name="preview.png", path=report.screenshot_path, display="inline"))

    await cl.Message(content="\n".join(lines), elements=elements, actions=actions).send()

    if html_code:
        async with cl.Step(name="View Generated Code (index.html)", type="tool") as code_step:
            preview = html_code[:8000]
            truncated = (
                "\n<!-- truncated; download attached index.html for full source -->"
                if len(html_code) > 8000
                else ""
            )
            code_step.output = f"```html\n{preview}{truncated}\n```"


@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Coffee Shop Website",
            message="Build a modern coffee shop landing page with a custom inline SVG hero illustration, interactive menu filter, and order cart.",
        ),
        cl.Starter(
            label="Snake Game",
            message="Build a classic Snake game with neon styling, arrow key controls, score counter, high score in localStorage, and restart button.",
        ),
        cl.Starter(
            label="Pomodoro Timer",
            message="Build a sleek Pomodoro focus timer with 25 min work / 5 min break modes, circular SVG progress ring, start/pause/reset, and session counter.",
        ),
        cl.Starter(
            label="Portfolio Website",
            message="Build a personal AI/ML engineer portfolio website with animated hero graphics, project cards with icons, dark/light toggle, and a contact form.",
        ),
        cl.Starter(
            label="Resume Unfinished Build",
            message="/resume",
        ),
    ]


@cl.on_chat_resume
async def on_chat_resume(thread: dict) -> None:
    """Restore session state when a user reopens an old chat and offer to resume unfinished builds."""
    thread_id = str(thread.get("id") or uuid.uuid4())
    checkpointer = get_checkpointer(persistent=True)
    graph = build_graph(checkpointer=checkpointer, enable_testing=True)
    edit_graph = build_edit_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": thread_id}}

    cl.user_session.set("checkpointer", checkpointer)
    cl.user_session.set("graph", graph)
    cl.user_session.set("edit_graph", edit_graph)
    cl.user_session.set("config", config)
    cl.user_session.set("rag_mode", get_rag_mode())
    cl.user_session.set("enable_critic", is_critic_enabled())
    cl.user_session.set("fast_mode", is_fast_mode())
    cl.user_session.set("app_mode", "Build App")

    state = graph.get_state(config)
    has_html = bool(state and state.values and state.values.get("html_code"))
    if state and state.next:
        plan = state.values.get("plan") if state.values else None
        title = plan.app_title if plan else "this app"
        next_step = ", ".join(state.next)
        if "human_approval" in state.next:
            cl.user_session.set("phase", "awaiting_approval")
            actions = [
                cl.Action(name="resume_build", payload={"thread_id": thread_id}, label="Approve & Build"),
                cl.Action(name="revise_plan", payload={"ok": False}, label="Request Changes"),
            ]
        else:
            cl.user_session.set("phase", "paused")
            actions = [
                cl.Action(name="resume_build", payload={"thread_id": thread_id}, label=f"Resume {title}"),
            ]
        await cl.Message(
            content=f"**Unfinished build found:** `{title}` (paused at `{next_step}`). Click below to pick up right where it stopped!",
            actions=actions,
        ).send()
    else:
        cl.user_session.set("phase", "built" if has_html else "idle")


@cl.on_chat_start
async def on_chat_start() -> None:
    checkpointer = get_checkpointer(persistent=True)
    rag_mode = get_rag_mode()
    enable_critic = is_critic_enabled()
    session_thread_id = getattr(cl.context.session, "thread_id", None) or str(uuid.uuid4())

    cl.user_session.set("checkpointer", checkpointer)
    cl.user_session.set("graph", build_graph(checkpointer=checkpointer, enable_testing=True))
    cl.user_session.set("edit_graph", build_edit_graph(checkpointer=checkpointer))
    cl.user_session.set("config", {"configurable": {"thread_id": str(session_thread_id)}})
    cl.user_session.set("phase", "idle")
    cl.user_session.set("rag_mode", rag_mode)
    cl.user_session.set("enable_critic", enable_critic)
    cl.user_session.set("fast_mode", is_fast_mode())
    cl.user_session.set("app_mode", "Build App")

    await cl.ChatSettings(
        [
            Select(
                id="app_mode",
                label="Mode",
                values=["Build App", "Ask / Retrieve Only"],
                initial_value="Build App",
            ),
            Select(
                id="rag_mode",
                label="RAG Mode (Pinecone Skill Memory)",
                values=["none", "basic", "crag", "self_rag", "crag_self_rag"],
                initial_value=rag_mode,
            ),
            Switch(
                id="fast_mode",
                label="Fast Mode (Groq Coder ~10s)",
                initial=is_fast_mode(),
            ),
            Switch(
                id="enable_critic",
                label="Enable Visual Critic Agent",
                initial=enable_critic,
            ),
        ]
    ).send()


@cl.on_settings_update
async def on_settings_update(settings: dict) -> None:
    cl.user_session.set("app_mode", settings.get("app_mode", "Build App"))
    cl.user_session.set("rag_mode", settings.get("rag_mode", get_rag_mode()))
    cl.user_session.set("fast_mode", bool(settings.get("fast_mode", is_fast_mode())))
    cl.user_session.set("enable_critic", bool(settings.get("enable_critic", False)))


@cl.action_callback("resume_build")
async def on_resume_build(action: cl.Action) -> None:
    await action.remove()
    graph = cl.user_session.get("graph")
    thread_id = (action.payload or {}).get("thread_id")
    config = {"configurable": {"thread_id": str(thread_id)}} if thread_id else cl.user_session.get("config")
    cl.user_session.set("config", config)

    state = graph.get_state(config)
    if not state or not state.next:
        await cl.Message(content="This build is already finished or has no saved checkpoint.").send()
        return

    payload = Command(resume={"approved": True, "feedback": ""}) if "human_approval" in state.next else None
    result = await _stream_graph_live(graph, payload, config)
    cl.user_session.set("phase", "built")
    await _send_result(result)


@cl.action_callback("approve_plan")
async def on_approve_plan(action: cl.Action) -> None:
    await action.remove()
    graph = cl.user_session.get("graph")
    config = cl.user_session.get("config")

    result = await _stream_graph_live(
        graph, Command(resume={"approved": True, "feedback": ""}), config
    )
    cl.user_session.set("phase", "built")
    await _send_result(result)


@cl.action_callback("open_in_browser")
async def on_open_in_browser(action: cl.Action) -> None:
    path_str = (action.payload or {}).get("path", "")
    if not path_str or not Path(path_str).exists():
        await cl.Message(content="Could not find the generated HTML file.").send()
        return
    webbrowser.open(Path(path_str).resolve().as_uri())
    await cl.Message(content=f"Opened `{path_str}` in your browser!").send()


@cl.action_callback("revise_plan")
async def on_revise_plan(action: cl.Action) -> None:
    await action.remove()
    await cl.Message(content="Reply with the changes you want and the Planner will revise the plan.").send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    text = (message.content or "").strip()
    attachments = _parse_attachments(message.elements)
    if not text and not any(attachments.values()):
        return

    graph = cl.user_session.get("graph")
    edit_graph = cl.user_session.get("edit_graph")
    config = cl.user_session.get("config")
    phase = cl.user_session.get("phase")

    # Uploaded HTML file -> jump straight into Edit / Test / Debug mode
    if attachments["html_code"]:
        slug = attachments["html_name"] or "uploaded-app"
        saved_path = save_html(slug, attachments["html_code"])
        edit_prompt = text or "Review, fix any errors, and polish this HTML app."
        base_plan = AppPlan(
            project_name=slug,
            app_title=slug.replace("-", " ").title(),
            summary=f"Uploaded app edited via Chainlit: {edit_prompt}",
            features=["Preserve existing working features", edit_prompt],
            acceptance_tests=[
                AcceptanceTest(
                    id="T1",
                    description="App loads with zero console errors",
                    expected_result="Page renders cleanly with no console or page errors",
                )
            ],
            ui_notes="Keep uploaded layout clean and responsive.",
        )
        initial_edit_state = {
            "user_request": edit_prompt,
            "plan": base_plan,
            "approved": True,
            "feedback": "",
            "html_code": attachments["html_code"],
            "output_path": str(saved_path),
            "edit_request": edit_prompt,
            "reference_image_url": attachments["image_data_url"],
            "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "debug_attempts": 0,
            "max_debug_attempts": get_max_debug_attempts(),
            "rag_mode": cl.user_session.get("rag_mode", get_rag_mode()),
            "enable_critic": bool(cl.user_session.get("enable_critic", is_critic_enabled())),
            "fast_mode": bool(cl.user_session.get("fast_mode", is_fast_mode())),
            "critic_applied": False,
            "version": 1,
            "version_history": [
                {
                    "version": 1,
                    "reason": "Uploaded HTML",
                    "output_path": str(saved_path),
                    "html_code": attachments["html_code"],
                }
            ],
        }
        result = await _stream_graph_live(edit_graph, initial_edit_state, config)
        cl.user_session.set("phase", "built")
        await _send_result(result)
        return

    if attachments["spec_text"]:
        text = f"{text}\n\n{attachments['spec_text']}".strip() if text else attachments["spec_text"]
    if not text and attachments["image_data_url"]:
        text = "Build a working web app matching the attached UI mockup screenshot."

    if text.lower().startswith("/search ") or (
        cl.user_session.get("app_mode") == "Ask / Retrieve Only"
        and not text.startswith("/")
        and not attachments["html_code"]
    ):
        query = text[8:].strip() if text.lower().startswith("/search ") else text
        rag_mode = cl.user_session.get("rag_mode", get_rag_mode())
        async with cl.Step(name="CRAG / Self-RAG Retrieval", type="retrieval") as step:
            step.input = query
            answer, trace = await cl.make_async(_answer_from_retrieval)(query, rag_mode)
            step.output = "\n".join(trace) if trace else "No trace"
        await cl.Message(content=answer).send()
        return

    if text.lower() == "/resume":
        items = _find_unfinished_threads(graph, limit=5)
        if not items:
            await cl.Message(content="No unfinished builds found — all saved builds completed!").send()
            return
        await cl.Message(content=f"### Unfinished Builds ({len(items)})").send()
        for item in items:
            stage = "Waiting for approval" if item["awaiting_approval"] else f"Stopped at `{', '.join(item['next_nodes'])}`"
            actions = [
                cl.Action(
                    name="resume_build",
                    payload={"thread_id": item["thread_id"]},
                    label=f"Resume {item['title']}",
                )
            ]
            await cl.Message(
                content=f"**{item['title']}** — {stage}",
                actions=actions,
            ).send()
        return

    if text.lower() == "/apps":
        apps = sorted(
            OUTPUTS_DIR.glob("*/index.html"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ) if OUTPUTS_DIR.exists() else []
        if not apps:
            await cl.Message(content="No generated apps yet in `outputs/`. Build one first!").send()
            return
        await cl.Message(content=f"### Your Generated Apps ({len(apps)})").send()
        for html_file in apps:
            slug = html_file.parent.name
            title = slug.replace("-", " ").title()
            size_kb = html_file.stat().st_size / 1024
            shot = html_file.parent / "screenshot.png"
            elements = [cl.Image(name=f"{slug}.png", path=str(shot), display="inline")] if shot.exists() else []
            actions = [
                cl.Action(
                    name="open_in_browser",
                    payload={"path": str(html_file)},
                    label=f"Open {title}",
                )
            ]
            await cl.Message(
                content=f"**{title}** (`{slug}`) — {size_kb:.1f} KB",
                elements=elements,
                actions=actions,
            ).send()
        return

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

    if text.lower().startswith("/diff "):
        try:
            _, a_str, b_str = text.split()
            v1, v2 = int(a_str), int(b_str)
            versions = {int(v["version"]): v for v in list_versions(graph, config)}
            if v1 not in versions or v2 not in versions:
                await cl.Message(content=f"Available versions: {sorted(versions.keys())}").send()
                return
            diff_lines = list(
                difflib.unified_diff(
                    versions[v1]["html_code"].splitlines(),
                    versions[v2]["html_code"].splitlines(),
                    fromfile=f"v{v1}/index.html",
                    tofile=f"v{v2}/index.html",
                    lineterm="",
                )
            )
            diff_text = "\n".join(diff_lines[:150]) or "No differences."
            await cl.Message(content=f"```diff\n{diff_text}\n```").send()
        except Exception as exc:
            await cl.Message(content=f"Usage: `/diff <v1> <v2>` ({exc})").send()
        return

    if phase == "awaiting_approval":
        async with cl.Step(name="Agent: planner (revising)", type="llm") as step:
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
        current_state = dict(graph.get_state(config).values)
        current_state["edit_request"] = text
        current_state["debug_attempts"] = 0
        if attachments["image_data_url"]:
            current_state["reference_image_url"] = attachments["image_data_url"]
        result = await _stream_graph_live(edit_graph, current_state, config)
        await _send_result(result)
        return

    async with cl.Step(name="Agent: planner", type="llm") as step:
        step.input = text
        await cl.make_async(graph.invoke)(
            {
                "user_request": text,
                "plan": None,
                "approved": False,
                "feedback": "",
                "html_code": "",
                "output_path": "",
                "reference_image_url": attachments["image_data_url"],
                "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "debug_attempts": 0,
                "max_debug_attempts": get_max_debug_attempts(),
                "rag_mode": cl.user_session.get("rag_mode", get_rag_mode()),
                "enable_critic": bool(cl.user_session.get("enable_critic", is_critic_enabled())),
                "fast_mode": bool(cl.user_session.get("fast_mode", is_fast_mode())),

                "fast_mode": bool(cl.user_session.get("fast_mode", is_fast_mode())),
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
