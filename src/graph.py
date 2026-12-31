"""Full LangGraph workflow across all phases.

Phase 1 flow (default when enable_testing=False):
    START -> planner -> human_approval -> coder -> END

Full flow (enable_testing=True):
    START -> planner -> human_approval -> retrieval -> coder -> tester
          -> (debugger -> tester, max 3 attempts)
          -> alignment_check (when crag_self_rag)
          -> critic (when enable_critic=True, refines once via coder -> tester)
          -> save_skill (when test passed and rag_mode != 'none')
          -> END
"""

from __future__ import annotations

from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.agents.coder import coder_node
from src.agents.critic import critic_node
from src.agents.debugger import debugger_node
from src.agents.planner import planner_node
from src.agents.retrieval import (
    check_output_alignment_node,
    retrieval_node,
    save_passing_skill_node,
)
from src.agents.tester import tester_node
from src.config import get_max_debug_attempts
from src.state import BuilderState


def human_approval_node(state: BuilderState) -> dict[str, Any]:
    """Pause the graph until the user approves the plan or provides feedback."""
    plan = state.get("plan")
    decision = interrupt(
        {
            "message": "Review the generated plan and approve or give feedback.",
            "plan": plan.model_dump() if plan else None,
        }
    )

    if isinstance(decision, dict):
        approved = bool(decision.get("approved", False))
        feedback = str(decision.get("feedback", "")).strip()
    else:
        approved = bool(decision)
        feedback = ""

    return {"approved": approved, "feedback": feedback}


def route_after_approval(state: BuilderState) -> Literal["retrieval", "planner"]:
    """Send approved plans forward; otherwise loop back to Planner."""
    return "retrieval" if state.get("approved") else "planner"


def route_after_approval_simple(state: BuilderState) -> Literal["coder", "planner"]:
    """Phase 1 routing: approved plans go directly to Coder."""
    return "coder" if state.get("approved") else "planner"


def _finalize_failure_node(state: BuilderState) -> dict[str, Any]:
    """Mark honestly when Debugger exhausted max attempts without passing tests."""
    report = state.get("test_report")
    if report and report.passed:
        return {"final_status": "passed"}
    if state.get("final_status") == "tester_unavailable":
        return {"final_status": "tester_unavailable"}
    return {"final_status": "failed_after_retries"}


def route_after_tester(
    state: BuilderState,
) -> Literal["debugger", "alignment_check", "critic", "save_skill", "finalize"]:
    report = state.get("test_report")
    if state.get("final_status") == "tester_unavailable":
        return "finalize"

    if report and report.passed:
        if (state.get("rag_mode") or "none") in {"self_rag", "crag_self_rag"} and state.get("alignment_check") is None:
            return "alignment_check"
        if state.get("enable_critic") and not state.get("critic_applied"):
            return "critic"
        return "save_skill"

    attempts = int(state.get("debug_attempts") or 0)
    max_attempts = int(state.get("max_debug_attempts") or get_max_debug_attempts())
    if attempts < max_attempts:
        return "debugger"
    return "finalize"


def route_after_alignment(state: BuilderState) -> Literal["critic", "save_skill"]:
    if state.get("enable_critic") and not state.get("critic_applied"):
        return "critic"
    return "save_skill"


def route_after_critic(state: BuilderState) -> Literal["coder", "save_skill"]:
    review = state.get("critic_review")
    if review and review.should_refine and review.suggestions and not state.get("critic_applied"):
        return "coder"
    return "save_skill"


def build_graph(
    planner_fn: Any = None,
    coder_fn: Any = None,
    tester_fn: Any = None,
    debugger_fn: Any = None,
    retrieval_fn: Any = None,
    alignment_fn: Any = None,
    critic_fn: Any = None,
    save_skill_fn: Any = None,
    checkpointer: Any = None,
    enable_testing: bool = False,
):
    """Build and compile the LangGraph workflow.

    Defaults to the lean Phase 1 graph when enable_testing=False so existing
    Phase 1 callers and tests continue working identically.
    """
    workflow = StateGraph(BuilderState)
    workflow.add_node("planner", planner_fn or planner_node)
    workflow.add_node("human_approval", human_approval_node)
    workflow.add_node("coder", coder_fn or coder_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "human_approval")

    if not enable_testing:
        workflow.add_conditional_edges(
            "human_approval",
            route_after_approval_simple,
            {"coder": "coder", "planner": "planner"},
        )
        workflow.add_edge("coder", END)
    else:
        workflow.add_node("retrieval", retrieval_fn or retrieval_node)
        workflow.add_node("tester", tester_fn or tester_node)
        workflow.add_node("debugger", debugger_fn or debugger_node)
        workflow.add_node("alignment_check", alignment_fn or check_output_alignment_node)
        workflow.add_node("critic", critic_fn or critic_node)
        workflow.add_node("save_skill", save_skill_fn or save_passing_skill_node)
        workflow.add_node("finalize", _finalize_failure_node)

        workflow.add_conditional_edges(
            "human_approval",
            route_after_approval,
            {"retrieval": "retrieval", "planner": "planner"},
        )
        workflow.add_edge("retrieval", "coder")
        workflow.add_edge("coder", "tester")
        workflow.add_conditional_edges(
            "tester",
            route_after_tester,
            {
                "debugger": "debugger",
                "alignment_check": "alignment_check",
                "critic": "critic",
                "save_skill": "save_skill",
                "finalize": "finalize",
            },
        )
        workflow.add_edge("debugger", "tester")
        workflow.add_conditional_edges(
            "alignment_check",
            route_after_alignment,
            {"critic": "critic", "save_skill": "save_skill"},
        )
        workflow.add_conditional_edges(
            "critic",
            route_after_critic,
            {"coder": "coder", "save_skill": "save_skill"},
        )
        workflow.add_edge("save_skill", END)
        workflow.add_edge("finalize", "save_skill")

    memory = checkpointer if checkpointer is not None else InMemorySaver()
    return workflow.compile(checkpointer=memory)


def build_edit_graph(
    coder_fn: Any = None,
    tester_fn: Any = None,
    debugger_fn: Any = None,
    checkpointer: Any = None,
):
    """Compact graph for Phase 6 chat edits: Coder -> Tester -> Debugger (max 3)."""
    workflow = StateGraph(BuilderState)
    workflow.add_node("coder", coder_fn or coder_node)
    workflow.add_node("tester", tester_fn or tester_node)
    workflow.add_node("debugger", debugger_fn or debugger_node)
    workflow.add_node("finalize", _finalize_failure_node)

    workflow.add_edge(START, "coder")
    workflow.add_edge("coder", "tester")

    def _route_edit_test(state: BuilderState) -> Literal["debugger", "finalize"]:
        report = state.get("test_report")
        if state.get("final_status") == "tester_unavailable":
            return "finalize"
        if report and report.passed:
            return "finalize"
        attempts = int(state.get("debug_attempts") or 0)
        max_attempts = int(state.get("max_debug_attempts") or get_max_debug_attempts())
        return "debugger" if attempts < max_attempts else "finalize"

    workflow.add_conditional_edges(
        "tester",
        _route_edit_test,
        {"debugger": "debugger", "finalize": "finalize"},
    )
    workflow.add_edge("debugger", "tester")
    workflow.add_edge("finalize", END)

    memory = checkpointer if checkpointer is not None else InMemorySaver()
    return workflow.compile(checkpointer=memory)


def resume_approval(graph: Any, config: dict[str, Any], approved: bool, feedback: str = "") -> Any:
    """Resume a paused graph after the user approves or requests plan changes."""
    return graph.invoke(
        Command(resume={"approved": approved, "feedback": feedback}),
        config=config,
    )
