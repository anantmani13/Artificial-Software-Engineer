"""CLI runner for Artificial Software Engineer (supports --resume for interrupted runs)."""

from __future__ import annotations

import argparse
import sqlite3
import time
import uuid

from langgraph.types import Command

from src.checkpoints import get_checkpointer, list_versions, restore_version
from src.config import (
    CHECKPOINT_DB,
    get_google_api_key,
    get_max_debug_attempts,
    get_model_name,
    get_rag_mode,
    get_thinking_level,
    is_critic_enabled,
)
from src.graph import build_edit_graph, build_graph, resume_approval
from src.state import AppPlan


def _get_latest_thread_id() -> str | None:
    if not CHECKPOINT_DB.exists():
        return None
    conn = sqlite3.connect(str(CHECKPOINT_DB))
    try:
        row = conn.execute(
            "SELECT thread_id FROM checkpoints ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        return str(row[0]) if row else None
    finally:
        conn.close()


def _run_with_progress(graph, payload, config: dict) -> dict:
    start = time.perf_counter()
    for chunk in graph.stream(payload, config=config, stream_mode="updates"):
        elapsed = time.perf_counter() - start
        for node_name, update in chunk.items():
            if node_name == "__interrupt__":
                continue
            detail = ""
            if isinstance(update, dict):
                if update.get("output_path") and node_name in {"coder", "debugger"}:
                    detail = f" -> saved {update['output_path']}"
                elif update.get("test_report") is not None:
                    detail = f" -> {update['test_report'].summary}"
                elif update.get("debug_attempts") and node_name == "debugger":
                    detail = f" (attempt {update['debug_attempts']})"
                elif update.get("final_status"):
                    detail = f" -> status={update['final_status']}"
            print(f"  [{node_name}] done in {elapsed:.1f}s{detail}", flush=True)
    return graph.get_state(config).values


def print_plan(plan: AppPlan) -> None:
    print("\n" + "=" * 60)
    print(f"APP PLAN: {plan.app_title} ({plan.project_name})")
    print("=" * 60)
    print(f"Summary: {plan.summary}\n")
    print("Features:")
    for i, feature in enumerate(plan.features, start=1):
        print(f"  {i}. {feature}")
    print("\nAcceptance Tests:")
    for test in plan.acceptance_tests:
        print(f"  [{test.id}] {test.description} -> Expected: {test.expected_result}")
    print(f"\nUI Notes: {plan.ui_notes}")
    print("=" * 60 + "\n")


def print_report(result: dict) -> None:
    report = result.get("test_report")
    if report:
        print(f"\nTest Report: {report.summary}")
        for t in report.test_results:
            icon = "PASS" if t.passed else "FAIL"
            print(f"  [{icon}] {t.id}: {t.description} ({t.details})")
        if report.console_errors:
            print(f"  Console errors: {report.console_errors}")
        if report.page_errors:
            print(f"  Page errors: {report.page_errors}")
        if report.screenshot_path:
            print(f"  Screenshot: {report.screenshot_path}")

    if result.get("rag_trace"):
        print("\nRAG Trace:")
        for line in result["rag_trace"]:
            print(f"  - {line}")

    review = result.get("critic_review")
    if review:
        print(f"\nCritic Score: {review.score}/10 (refined={result.get('critic_applied', False)})")
        for s in review.suggestions:
            print(f"  - {s}")

    usage = result.get("token_usage", {})
    print(f"\nStatus: {result.get('final_status') or 'done'}")
    print(f"Debug attempts: {result.get('debug_attempts', 0)}")
    print(f"Saved app to: {result.get('output_path', '')}")
    print(
        f"Token usage: input={usage.get('input_tokens', 0)}, "
        f"output={usage.get('output_tokens', 0)}, "
        f"total={usage.get('total_tokens', 0)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Artificial Software Engineer CLI")
    parser.add_argument("--no-test", action="store_true", help="Skip Playwright Tester")
    parser.add_argument("--rag-mode", choices=["none", "basic", "crag_self_rag"], default=get_rag_mode())
    parser.add_argument("--critic", action="store_true", default=is_critic_enabled(), help="Enable Critic agent")
    parser.add_argument("--resume", nargs="?", const="latest", default=None, help="Resume latest or specified thread_id")
    args = parser.parse_args()

    get_google_api_key()
    enable_testing = not args.no_test
    checkpointer = get_checkpointer(persistent=True)
    graph = build_graph(checkpointer=checkpointer, enable_testing=enable_testing)

    print(
        f"Artificial Software Engineer (model={get_model_name()}, "
        f"thinking={get_thinking_level()}, testing={enable_testing}, "
        f"rag={args.rag_mode}, critic={args.critic})"
    )

    if args.resume:
        thread_id = _get_latest_thread_id() if args.resume == "latest" else args.resume
        if not thread_id:
            print("No saved checkpoint found to resume.")
            return
        config = {"configurable": {"thread_id": thread_id}}
        state = graph.get_state(config)
        print(f"\nResuming thread: {thread_id} (next={state.next})")
        if state.next and "human_approval" not in state.next:
            result = _run_with_progress(graph, None, config=config)
        else:
            result = state.values
    else:
        user_request = input("\nWhat app would you like to build? ").strip()
        if not user_request:
            print("No request entered. Exiting.")
            return

        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        print(f"Thread ID: {thread_id} (resume later with: python main.py --resume {thread_id})")

        print("\n[Planner] Designing your app plan...")
        result = graph.invoke(
            {
                "user_request": user_request,
                "plan": None,
                "approved": False,
                "feedback": "",
                "html_code": "",
                "output_path": "",
                "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "debug_attempts": 0,
                "max_debug_attempts": get_max_debug_attempts(),
                "rag_mode": args.rag_mode,
                "enable_critic": args.critic,
                "critic_applied": False,
                "version": 0,
                "version_history": [],
            },
            config=config,
        )

    while True:
        state = graph.get_state(config)
        if not state.next:
            break

        plan: AppPlan | None = state.values.get("plan")
        if plan is not None:
            print_plan(plan)

        answer = input(
            "Type 'ok' to approve and build, 'quit' to cancel, or type changes you want: "
        ).strip()

        if answer.lower() in {"quit", "q", "exit"}:
            print("Cancelled.")
            return

        if answer.lower() in {"ok", "yes", "y", "approve"}:
            print("\n[Builder] Running agents (live progress below)...", flush=True)
            result = _run_with_progress(
                graph,
                Command(resume={"approved": True, "feedback": ""}),
                config=config,
            )
            break

        if not answer:
            print("Please enter 'ok', feedback, or 'quit'.")
            continue

        print("\n[Planner] Revising plan with your feedback...")
        result = resume_approval(graph, config=config, approved=False, feedback=answer)

    print_report(result)

    edit_graph = build_edit_graph(checkpointer=checkpointer)
    while True:
        follow_up = input(
            "\nChat edit (describe a change), '/versions', '/restore <n>', or 'quit': "
        ).strip()
        if not follow_up or follow_up.lower() in {"quit", "q", "exit"}:
            break
        if follow_up.lower() == "/versions":
            for v in list_versions(graph, config):
                print(f"  v{v['version']}: {v['reason']} -> {v['output_path']}")
            continue
        if follow_up.lower().startswith("/restore "):
            try:
                ver = int(follow_up.split()[1])
                restored = restore_version(graph, config, ver)
                print(f"Restored as v{restored['version']} -> {restored['output_path']}")
            except Exception as exc:
                print(f"Could not restore: {exc}")
            continue

        current_state = dict(graph.get_state(config).values)
        current_state["edit_request"] = follow_up
        current_state["debug_attempts"] = 0
        print("\n[Editor] Applying your change (live progress below)...", flush=True)
        result = _run_with_progress(edit_graph, current_state, config=config)
        print_report(result)


if __name__ == "__main__":
    main()
