"""Phase 6 checkpointing & version history helpers (SQLite with InMemory fallback)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from src.config import CHECKPOINT_DB

ALLOWED_MSGPACK_MODULES = [
    ("src.state", "AcceptanceTest"),
    ("src.state", "AppPlan"),
    ("src.state", "BrowserAction"),
    ("src.state", "BrowserTestReport"),
    ("src.state", "BrowserTestSpec"),
    ("src.state", "BrowserTestSuite"),
    ("src.state", "CriticReview"),
    ("src.state", "OutputAlignmentCheck"),
    ("src.state", "RetrievalDecision"),
    ("src.state", "RetrievalGrade"),
    ("src.state", "TestCaseResult"),
]


def _make_serde() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_MSGPACK_MODULES)


def get_checkpointer(db_path: Path | None = None, persistent: bool = True) -> Any:
    """Return a SqliteSaver if available and persistent=True, else InMemorySaver."""
    serde = _make_serde()
    if not persistent:
        return InMemorySaver(serde=serde)
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        return InMemorySaver(serde=serde)

    target = db_path or CHECKPOINT_DB
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    return SqliteSaver(conn, serde=serde)


def list_versions(graph: Any, config: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the version_history list stored on the latest checkpoint for config."""
    state = graph.get_state(config)
    values = state.values if state else {}
    return list(values.get("version_history") or [])


def restore_version(graph: Any, config: dict[str, Any], version: int) -> dict[str, Any]:
    """Restore a previous version's HTML into disk and LangGraph state."""
    versions = list_versions(graph, config)
    match = next((v for v in versions if v.get("version") == version), None)
    if not match:
        raise ValueError(f"Version {version} not found. Available: {[v.get('version') for v in versions]}")

    output_path = Path(match["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(match["html_code"], encoding="utf-8")

    new_version = (max(int(v.get("version", 0)) for v in versions) if versions else 0) + 1
    updated_history = list(versions) + [
        {
            "version": new_version,
            "reason": f"Rolled back to version {version}",
            "output_path": str(output_path),
            "html_code": match["html_code"],
        }
    ]
    graph.update_state(
        config,
        {
            "html_code": match["html_code"],
            "output_path": str(output_path),
            "version": new_version,
            "version_history": updated_history,
        },
    )
    return updated_history[-1]
