"""Unit tests covering Phases 2, 3, 6, 7, and 8 (no API keys or browser required)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from evals.prompts import EVAL_PROMPTS
from evals.run_eval import run_eval, summarize_results
from src.agents.coder import coder_node
from src.agents.critic import critic_node
from src.agents.debugger import debugger_node
from src.agents.retrieval import (
    check_output_alignment_node,
    retrieval_node,
    save_passing_skill_node,
)
from src.agents.tester import tester_node as run_tester_node
from src.checkpoints import list_versions, restore_version
from src.graph import build_edit_graph, build_graph, resume_approval
from src.state import (
    AcceptanceTest,
    AppPlan,
    BrowserTestReport,
    CriticReview,
    OutputAlignmentCheck,
    RetrievalDecision,
    RetrievalGrade,
    TestCaseResult,
)
from src.vector_store import InMemorySkillStore, SkillDocument


def _plan(slug: str = "calc") -> AppPlan:
    return AppPlan(
        project_name=slug,
        app_title="Calc App",
        summary="Simple calculator.",
        features=["Add", "Clear"],
        acceptance_tests=[
            AcceptanceTest(id="T1", description="2+3", expected_result="5")
        ],
        ui_notes="Clean card layout.",
    )


def test_eval_suite_has_30_unique_prompts():
    assert len(EVAL_PROMPTS) == 30
    ids = [p["id"] for p in EVAL_PROMPTS]
    assert len(set(ids)) == 30
    assert all(p.get("prompt") and p.get("checks") for p in EVAL_PROMPTS)


def test_full_graph_debugger_retries_and_passes(tmp_path: Path):
    calls = {"tester": 0, "debugger": 0}

    def fake_planner(state):
        return {"plan": _plan(), "approved": False, "feedback": ""}

    def fake_coder(state):
        out = tmp_path / "index.html"
        out.write_text("<!DOCTYPE html><html><body>v1</body></html>", encoding="utf-8")
        return {
            "html_code": out.read_text(encoding="utf-8"),
            "output_path": str(out),
            "version": 1,
            "version_history": [{"version": 1, "reason": "Initial", "output_path": str(out), "html_code": out.read_text(encoding="utf-8")}],
        }

    def fake_tester(state):
        calls["tester"] += 1
        passed = calls["tester"] >= 3  # fail twice, pass on 3rd check
        return {
            "test_report": BrowserTestReport(
                passed=passed,
                test_results=[TestCaseResult(id="T1", description="2+3", passed=passed)],
                summary="ok" if passed else "failed",
            ),
            "final_status": "passed" if passed else "",
        }

    def fake_debugger(state):
        calls["debugger"] += 1
        return {
            "debug_attempts": calls["debugger"],
            "html_code": f"<!DOCTYPE html><html><body>fix-{calls['debugger']}</body></html>",
        }

    graph = build_graph(
        planner_fn=fake_planner,
        coder_fn=fake_coder,
        tester_fn=fake_tester,
        debugger_fn=fake_debugger,
        retrieval_fn=lambda s: {"retrieved_context": "", "rag_trace": []},
        save_skill_fn=lambda s: {},
        enable_testing=True,
    )
    config = {"configurable": {"thread_id": "fix-loop"}}
    graph.invoke({"user_request": "make calc", "debug_attempts": 0, "max_debug_attempts": 3, "rag_mode": "none"}, config=config)
    result = resume_approval(graph, config=config, approved=True)

    assert calls["debugger"] == 2
    assert calls["tester"] == 3
    assert result["final_status"] == "passed"


def test_full_graph_stops_honestly_after_3_debug_attempts(tmp_path: Path):
    calls = {"debugger": 0}

    def fake_planner(state):
        return {"plan": _plan(), "approved": False, "feedback": ""}

    def fake_coder(state):
        out = tmp_path / "index.html"
        out.write_text("<!DOCTYPE html><html><body>broken</body></html>", encoding="utf-8")
        return {"html_code": "<!DOCTYPE html><html><body>broken</body></html>", "output_path": str(out)}

    def fake_tester(state):
        return {
            "test_report": BrowserTestReport(passed=False, console_errors=["ReferenceError: x is not defined"]),
        }

    def fake_debugger(state):
        calls["debugger"] += 1
        return {"debug_attempts": calls["debugger"]}

    graph = build_graph(
        planner_fn=fake_planner,
        coder_fn=fake_coder,
        tester_fn=fake_tester,
        debugger_fn=fake_debugger,
        retrieval_fn=lambda s: {"retrieved_context": "", "rag_trace": []},
        save_skill_fn=lambda s: {},
        enable_testing=True,
    )
    config = {"configurable": {"thread_id": "max-retry"}}
    graph.invoke({"user_request": "broken app", "debug_attempts": 0, "max_debug_attempts": 3, "rag_mode": "none"}, config=config)
    result = resume_approval(graph, config=config, approved=True)

    assert calls["debugger"] == 3
    assert result["final_status"] == "failed_after_retries"


def test_debugger_node_with_fake_llm(tmp_path: Path):
    class FakeLLM:
        def invoke(self, messages):
            return SimpleNamespace(
                content="<!DOCTYPE html><html><body>Fixed!</body></html>",
                usage_metadata={"input_tokens": 5, "output_tokens": 10, "total_tokens": 15},
            )

    state = {
        "plan": _plan(),
        "html_code": "<!DOCTYPE html><html><body>Broken</body></html>",
        "test_report": BrowserTestReport(
            passed=False,
            console_errors=["TypeError: null"],
            test_results=[TestCaseResult(id="T1", description="2+3", passed=False, details="wrong output")],
        ),
        "debug_attempts": 0,
        "version": 1,
        "version_history": [],
        "token_usage": {},
    }
    update = debugger_node(state, llm=FakeLLM(), outputs_dir=tmp_path)
    assert update["debug_attempts"] == 1
    assert "Fixed!" in update["html_code"]
    assert Path(update["output_path"]).exists()


def test_tester_node_uses_browser_runner_and_handles_missing_playwright(tmp_path: Path):
    html_file = tmp_path / "index.html"
    html_file.write_text("<!DOCTYPE html><html><body>OK</body></html>", encoding="utf-8")

    def fake_runner(path, specs):
        return BrowserTestReport(passed=True, summary="1/1 passed")

    res = run_tester_node(
        {"output_path": str(html_file), "fixed_test_specs": [{"id": "T1", "description": "ok", "steps": []}]},
        browser_runner=fake_runner,
    )
    assert res["test_report"].passed is True
    assert res["final_status"] == "passed"

    def missing_pw(path, specs):
        raise RuntimeError("Playwright is not installed.")

    res2 = run_tester_node(
        {"output_path": str(html_file), "fixed_test_specs": []},
        browser_runner=missing_pw,
    )
    assert res2["final_status"] == "tester_unavailable"


def test_in_memory_skill_store_and_crag_self_rag():
    store = InMemorySkillStore()
    store.add_skill(
        SkillDocument(
            id="s1",
            title="Calculator Pattern",
            request="make a four function calculator",
            snippet="<div>calculator buttons</div>",
        )
    )
    store.add_skill(
        SkillDocument(
            id="s2",
            title="Snake Game Pattern",
            request="make a snake game",
            snippet="<canvas>snake</canvas>",
        )
    )

    hits = store.search_skills("calculator", top_k=1)
    assert hits[0].id == "s1"

    class FakeRAGLLM:
        def with_structured_output(self, schema, include_raw=False):
            class _Run:
                def invoke(self, messages):
                    if schema.__name__ == "RetrievalDecision":
                        parsed = RetrievalDecision(needs_retrieval=True, query="calculator", reason="reuse math UI")
                    elif schema.__name__ == "RetrievalGrade":
                        text = messages[1].content
                        rel = "Calculator Pattern" in text
                        parsed = RetrievalGrade(relevant=rel, score=0.9 if rel else 0.1, reason="checked")
                    elif schema.__name__ == "OutputAlignmentCheck":
                        parsed = OutputAlignmentCheck(aligned=True, summary="Matches request")
                    else:
                        parsed = SimpleNamespace(query="calculator html")
                    return {"parsed": parsed, "raw": SimpleNamespace(usage_metadata={"input_tokens": 2, "output_tokens": 3, "total_tokens": 5})}

            return _Run()

    state = {"user_request": "build a calculator", "plan": _plan(), "rag_mode": "crag_self_rag", "token_usage": {}}
    out = retrieval_node(state, llm=FakeRAGLLM(), store=store)
    assert "Calculator Pattern" in out["retrieved_context"]
    assert "Snake Game Pattern" not in out["retrieved_context"]

    # Check Self-RAG output alignment check
    align = check_output_alignment_node(
        {"user_request": "build a calculator", "rag_mode": "crag_self_rag", "html_code": "<html>calc</html>"},
        llm=FakeRAGLLM(),
    )
    assert align["alignment_check"].aligned is True

    # Save passing skill
    saved = save_passing_skill_node(
        {
            "rag_mode": "crag_self_rag",
            "user_request": "tip calculator",
            "plan": _plan("tip-calc"),
            "html_code": "<html>tip</html>",
            "test_report": BrowserTestReport(passed=True),
        },
        store=store,
    )
    assert any("skill_memory_saved" in line for line in saved["rag_trace"])


def test_critic_node_reviews_screenshot(tmp_path: Path):
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    class FakeCriticLLM:
        def with_structured_output(self, schema, include_raw=False):
            class _Run:
                def invoke(self, messages):
                    return {
                        "parsed": CriticReview(
                            score=7,
                            strengths=["Clear layout"],
                            issues=["Low button contrast"],
                            suggestions=["Darken button text"],
                            should_refine=True,
                        ),
                        "raw": SimpleNamespace(usage_metadata={"input_tokens": 10, "output_tokens": 10, "total_tokens": 20}),
                    }

            return _Run()

    res = critic_node(
        {
            "user_request": "calc",
            "test_report": BrowserTestReport(passed=True, screenshot_path=str(shot), summary="1/1"),
            "token_usage": {},
        },
        llm=FakeCriticLLM(),
    )
    assert res["critic_review"].score == 7
    assert res["critic_review"].should_refine is True


def test_version_history_restore_and_resumable_eval(tmp_path: Path):
    class FakeCoderLLM:
        def __init__(self, label: str):
            self.label = label

        def invoke(self, messages):
            return SimpleNamespace(
                content=f"<!DOCTYPE html><html><body>{self.label}</body></html>",
                usage_metadata={"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
            )

    def fake_planner(state):
        return {"plan": _plan(), "approved": False, "feedback": ""}

    def fake_coder(state):
        return coder_node(state, llm=FakeCoderLLM("v1"), outputs_dir=tmp_path)

    def fake_tester(state):
        return {"test_report": BrowserTestReport(passed=True), "final_status": "passed"}

    graph = build_graph(planner_fn=fake_planner, coder_fn=fake_coder, tester_fn=fake_tester, retrieval_fn=lambda s: {}, save_skill_fn=lambda s: {}, enable_testing=True)
    config = {"configurable": {"thread_id": "ver-test"}}
    graph.invoke({"user_request": "calc", "rag_mode": "none"}, config=config)
    resume_approval(graph, config=config, approved=True)

    # Apply edit using edit graph
    edit_graph = build_edit_graph(
        coder_fn=lambda s: coder_node(s, llm=FakeCoderLLM("v2"), outputs_dir=tmp_path),
        tester_fn=fake_tester,
        checkpointer=graph.checkpointer,
    )
    cur = dict(graph.get_state(config).values)
    cur["edit_request"] = "change theme"
    edit_graph.invoke(cur, config=config)

    versions = list_versions(graph, config)
    assert len(versions) == 2
    restored = restore_version(graph, config, 1)
    assert restored["version"] == 3
    assert "v1" in Path(restored["output_path"]).read_text(encoding="utf-8")

    # Resumable eval run
    sample_prompts = [
        {"id": "T01", "category": "calc", "prompt": "calc", "checks": ["ok"]},
        {"id": "T02", "category": "calc", "prompt": "tip", "checks": ["ok"]},
    ]
    eval_dir = tmp_path / "eval_out"
    summary1 = run_eval(
        run_name="smoke",
        prompts=sample_prompts,
        graph_factory=lambda: build_graph(
            planner_fn=fake_planner,
            coder_fn=fake_coder,
            tester_fn=fake_tester,
            retrieval_fn=lambda s: {},
            save_skill_fn=lambda s: {},
            enable_testing=True,
        ),
        delay_sec=0.0,
        results_dir=eval_dir,
    )
    assert summary1["total"] == 2
    assert summary1["functional_pass_rate"] == 1.0

    # Re-running skips already completed IDs
    summary2 = summarize_results(eval_dir / "smoke.jsonl")
    assert summary2["total"] == 2

    from evals.compare import build_markdown_table
    table = build_markdown_table(eval_dir)
    assert "| `smoke` |" in table
    assert "100.0%" in table


def test_cloud_storage_graceful_when_unconfigured(tmp_path: Path):
    from src.storage import is_cloud_storage_configured, upload_app_artifact

    f = tmp_path / "app.html"
    f.write_text("<html>ok</html>", encoding="utf-8")
    if not is_cloud_storage_configured():
        assert upload_app_artifact("u1", "t1", f) == ""
