"""Resumable Phase 3 eval runner comparing no RAG, basic RAG, CRAG+Self-RAG, and Critic."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Any

from evals.prompts import EVAL_PROMPTS
from src.config import EVAL_RESULTS_DIR, get_google_api_key, get_max_debug_attempts
from src.graph import build_graph, resume_approval


def _load_completed_ids(results_path: Path) -> set[str]:
    if not results_path.exists():
        return set()
    done: set[str] = set()
    for line in results_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            if "id" in row:
                done.add(row["id"])
        except json.JSONDecodeError:
            continue
    return done


def summarize_results(results_path: Path) -> dict[str, Any]:
    """Compute build success, functional pass rate, fix rate, avg time, and token usage."""
    rows: list[dict[str, Any]] = []
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    n = len(rows)
    if n == 0:
        return {"total": 0}

    build_ok = sum(1 for r in rows if r.get("build_success"))
    func_ok = sum(1 for r in rows if r.get("functional_pass"))
    fixed = sum(1 for r in rows if r.get("functional_pass") and r.get("debug_attempts", 0) > 0)
    avg_time = sum(r.get("elapsed_sec", 0.0) for r in rows) / n
    total_tokens = sum(r.get("total_tokens", 0) for r in rows)

    return {
        "total": n,
        "build_success_rate": round(build_ok / n, 3),
        "functional_pass_rate": round(func_ok / n, 3),
        "fix_rate": round(fixed / n, 3),
        "avg_elapsed_sec": round(avg_time, 2),
        "total_tokens": total_tokens,
    }


def run_eval(
    run_name: str,
    rag_mode: str = "none",
    enable_critic: bool = False,
    limit: int | None = None,
    delay_sec: float = 2.0,
    prompts: list[dict] | None = None,
    graph_factory: Any = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run evals sequentially and resume from any previously completed prompt IDs."""
    out_dir = results_dir or EVAL_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"{run_name}.jsonl"

    completed = _load_completed_ids(results_path)
    items = (prompts or EVAL_PROMPTS)[:limit] if limit else (prompts or EVAL_PROMPTS)

    make_graph = graph_factory or (lambda: build_graph(enable_testing=True))

    with results_path.open("a", encoding="utf-8") as fh:
        for item in items:
            if item["id"] in completed:
                print(f"[SKIP] {item['id']} already recorded.")
                continue

            graph = make_graph()
            config = {"configurable": {"thread_id": f"eval-{run_name}-{item['id']}-{uuid.uuid4().hex[:6]}"}}
            start = time.perf_counter()
            error_msg = ""
            result: dict[str, Any] = {}

            try:
                graph.invoke(
                    {
                        "user_request": item["prompt"],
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
                # Auto-approve plan during automated evals
                result = resume_approval(graph, config=config, approved=True)
            except Exception as exc:
                error_msg = str(exc)

            elapsed = time.perf_counter() - start
            report = result.get("test_report")
            usage = result.get("token_usage") or {}
            row = {
                "id": item["id"],
                "category": item.get("category", ""),
                "rag_mode": rag_mode,
                "enable_critic": enable_critic,
                "build_success": bool(result.get("output_path")),
                "functional_pass": bool(report and report.passed),
                "debug_attempts": int(result.get("debug_attempts") or 0),
                "final_status": result.get("final_status") or ("error" if error_msg else ""),
                "elapsed_sec": round(elapsed, 2),
                "total_tokens": int(usage.get("total_tokens") or 0),
                "error": error_msg,
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(
                f"[{item['id']}] build={row['build_success']} pass={row['functional_pass']} "
                f"fixes={row['debug_attempts']} time={row['elapsed_sec']}s tokens={row['total_tokens']}"
            )
            if delay_sec > 0:
                time.sleep(delay_sec)

    summary = summarize_results(results_path)
    print(f"\nSummary ({run_name}): {json.dumps(summary, indent=2)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Artificial Software Engineer eval suite")
    parser.add_argument("--name", required=True, help="Run name (used for resumable JSONL file)")
    parser.add_argument("--rag-mode", choices=["none", "basic", "crag_self_rag"], default="none")
    parser.add_argument("--critic", action="store_true", help="Enable visual Critic agent")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N prompts")
    parser.add_argument("--delay", type=float, default=2.0, help="Delay between prompts for rate limits")
    args = parser.parse_args()

    get_google_api_key()
    run_eval(
        run_name=args.name,
        rag_mode=args.rag_mode,
        enable_critic=args.critic,
        limit=args.limit,
        delay_sec=args.delay,
    )


if __name__ == "__main__":
    main()
