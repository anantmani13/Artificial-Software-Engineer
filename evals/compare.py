"""Generate a Markdown comparison table from evals/results/*.jsonl files."""

from __future__ import annotations

from pathlib import Path

from evals.run_eval import summarize_results
from src.config import EVAL_RESULTS_DIR


def build_markdown_table(results_dir: Path | None = None) -> str:
    root = results_dir or EVAL_RESULTS_DIR
    files = sorted(root.glob("*.jsonl")) if root.exists() else []
    if not files:
        return "No eval result files found."

    lines = [
        "| Run | Prompts | Build Success | Functional Pass | Fix Rate | Avg Time (s) | Total Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for path in files:
        s = summarize_results(path)
        if s.get("total", 0) == 0:
            continue
        lines.append(
            f"| `{path.stem}` | {s['total']} | "
            f"{s['build_success_rate'] * 100:.1f}% | "
            f"{s['functional_pass_rate'] * 100:.1f}% | "
            f"{s['fix_rate'] * 100:.1f}% | "
            f"{s['avg_elapsed_sec']:.2f} | "
            f"{s['total_tokens']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(build_markdown_table())
