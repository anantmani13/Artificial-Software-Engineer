"""FastMCP server exposing build_app, check_status, edit_app, get_preview, list_apps, and restore_version."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any

from src.checkpoints import get_checkpointer, restore_version as _restore_checkpoint_version
from src.config import JOBS_DIR, get_max_debug_attempts, get_rag_mode, is_critic_enabled
from src.graph import build_edit_graph, build_graph, resume_approval

try:
    from fastmcp import FastMCP
except ImportError as exc:
    raise RuntimeError("FastMCP is not installed. Run: pip install fastmcp") from exc

mcp = FastMCP(name="ArtificialSoftwareEngineer")

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _persist_job(job_id: str, data: dict[str, Any]) -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    (JOBS_DIR / f"{job_id}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def _update_job(job_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id, {"job_id": job_id})
        job.update(updates)
        _JOBS[job_id] = job
        _persist_job(job_id, job)
        return dict(job)


def _run_build_job(job_id: str, prompt: str, rag_mode: str, enable_critic: bool) -> None:
    try:
        checkpointer = get_checkpointer(persistent=True)
        graph = build_graph(checkpointer=checkpointer, enable_testing=True)
        config = {"configurable": {"thread_id": job_id}}

        _update_job(job_id, {"status": "planning"})
        graph.invoke(
            {
                "user_request": prompt,
                "plan": None,
                "approved": False,
                "feedback": "",
                "html_code": "",
                "output_path": "",
                "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "debug_attempts": 0,
                "max_debug_attempts": get_max_debug_attempts(),
                "rag_mode": rag_mode,
                "enable_critic": enable_critic,
                "critic_applied": False,
                "version": 0,
                "version_history": [],
            },
            config=config,
        )

        _update_job(job_id, {"status": "building_and_testing"})
        result = resume_approval(graph, config=config, approved=True)
        report = result.get("test_report")
        _update_job(
            job_id,
            {
                "status": "completed",
                "final_status": result.get("final_status") or "done",
                "output_path": result.get("output_path", ""),
                "screenshot_path": report.screenshot_path if report else "",
                "test_summary": report.summary if report else "",
                "debug_attempts": int(result.get("debug_attempts") or 0),
                "version": int(result.get("version") or 1),
                "token_usage": result.get("token_usage") or {},
            },
        )
    except Exception as exc:
        _update_job(job_id, {"status": "failed", "error": str(exc)})


def _run_edit_job(job_id: str, edit_request: str) -> None:
    try:
        checkpointer = get_checkpointer(persistent=True)
        graph = build_graph(checkpointer=checkpointer, enable_testing=True)
        edit_graph = build_edit_graph(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": job_id}}

        state = graph.get_state(config)
        if not state or not state.values:
            _update_job(job_id, {"status": "failed", "error": "No checkpoint found for job_id."})
            return

        _update_job(job_id, {"status": "editing", "last_edit_request": edit_request})
        current = dict(state.values)
        current["edit_request"] = edit_request
        current["debug_attempts"] = 0
        result = edit_graph.invoke(current, config=config)
        report = result.get("test_report")
        _update_job(
            job_id,
            {
                "status": "completed",
                "final_status": result.get("final_status") or "done",
                "output_path": result.get("output_path", ""),
                "screenshot_path": report.screenshot_path if report else "",
                "test_summary": report.summary if report else "",
                "version": int(result.get("version") or 0),
                "token_usage": result.get("token_usage") or {},
            },
        )
    except Exception as exc:
        _update_job(job_id, {"status": "failed", "error": str(exc)})


@mcp.tool
def build_app(
    prompt: str,
    rag_mode: str | None = None,
    enable_critic: bool | None = None,
) -> dict[str, str]:
    """Start building a self-contained HTML app in the background and return a job ID.

    Args:
        prompt: Natural-language description of the app to build.
        rag_mode: Optional override ('none', 'basic', or 'crag_self_rag').
        enable_critic: Optional override to run the visual Critic agent.
    """
    job_id = uuid.uuid4().hex[:12]
    mode = rag_mode or get_rag_mode()
    critic = is_critic_enabled() if enable_critic is None else enable_critic

    _update_job(job_id, {"job_id": job_id, "prompt": prompt, "status": "queued"})
    threading.Thread(
        target=_run_build_job,
        args=(job_id, prompt, mode, critic),
        daemon=True,
    ).start()
    return {"job_id": job_id, "status": "queued"}


@mcp.tool
def check_status(job_id: str) -> dict[str, Any]:
    """Check the current status, test summary, and output path for a build/edit job.

    Args:
        job_id: The job ID returned by build_app.
    """
    with _JOBS_LOCK:
        if job_id in _JOBS:
            return dict(_JOBS[job_id])
    job_file = JOBS_DIR / f"{job_id}.json"
    if job_file.exists():
        return json.loads(job_file.read_text(encoding="utf-8"))
    return {"job_id": job_id, "status": "not_found"}


@mcp.tool
def edit_app(job_id: str, edit_request: str) -> dict[str, str]:
    """Start a non-blocking chat edit on an existing app using its saved checkpoint.

    Args:
        job_id: The job ID of an already-built app.
        edit_request: Description of the change to apply.
    """
    info = check_status(job_id)
    if info.get("status") == "not_found":
        return {"job_id": job_id, "status": "not_found"}

    _update_job(job_id, {"status": "queued_edit", "last_edit_request": edit_request})
    threading.Thread(
        target=_run_edit_job,
        args=(job_id, edit_request),
        daemon=True,
    ).start()
    return {"job_id": job_id, "status": "queued_edit"}


@mcp.tool
def get_preview(job_id: str) -> dict[str, Any]:
    """Return the generated index.html path, screenshot path, and HTML preview.

    Args:
        job_id: The job ID returned by build_app.
    """
    info = check_status(job_id)
    output_path = info.get("output_path", "")
    if not output_path or not Path(output_path).exists():
        return {"job_id": job_id, "status": info.get("status", "not_found"), "preview": ""}

    html = Path(output_path).read_text(encoding="utf-8")
    return {
        "job_id": job_id,
        "output_path": output_path,
        "screenshot_path": info.get("screenshot_path", ""),
        "html_length": len(html),
        "html_preview": html[:4000],
    }


@mcp.tool
def list_apps() -> list[dict[str, Any]]:
    """List all saved MCP app build jobs and their current status."""
    jobs: list[dict[str, Any]] = []
    if JOBS_DIR.exists():
        for job_file in sorted(JOBS_DIR.glob("*.json")):
            try:
                jobs.append(json.loads(job_file.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
    return jobs


@mcp.tool
def restore_version(job_id: str, version: int) -> dict[str, Any]:
    """Restore an earlier version of a generated app from its LangGraph checkpoint.

    Args:
        job_id: The job ID of the app.
        version: Version number to restore.
    """
    checkpointer = get_checkpointer(persistent=True)
    graph = build_graph(checkpointer=checkpointer, enable_testing=True)
    config = {"configurable": {"thread_id": job_id}}
    try:
        restored = _restore_checkpoint_version(graph, config, version)
        updated = {
            "status": "completed",
            "output_path": restored["output_path"],
            "version": int(restored["version"]),
        }
        _update_job(job_id, updated)
        return {"job_id": job_id, **updated}
    except Exception as exc:
        return {"job_id": job_id, "status": "failed", "error": str(exc)}


@mcp.resource("app://{job_id}/html")
def get_full_html_resource(job_id: str) -> str:
    """Return the full, untruncated index.html for a built app."""
    info = check_status(job_id)
    output_path = info.get("output_path", "")
    if not output_path or not Path(output_path).exists():
        return f"<!-- App not found for job_id={job_id} -->"
    return Path(output_path).read_text(encoding="utf-8")


if __name__ == "__main__":
    mcp.run()
