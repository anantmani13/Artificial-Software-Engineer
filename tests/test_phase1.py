"""Unit tests for Phase 1 components (no real API calls required)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src.agents.coder import coder_node, extract_html, save_html
from src.agents.planner import planner_node, sanitize_project_name
from src.graph import build_graph, resume_approval
from src.llm import (
    FallbackGeminiLLM,
    _EXHAUSTED_MODELS,
    extract_token_usage,
    is_quota_exhausted_error,
    is_retryable_error,
    merge_token_usage,
)
from src.state import AcceptanceTest, AppPlan


def _sample_plan(name: str = "simple-calculator") -> AppPlan:
    return AppPlan(
        project_name=name,
        app_title="Simple Calculator",
        summary="A basic four-function calculator.",
        features=["Add, subtract, multiply, divide", "Clear button"],
        acceptance_tests=[
            AcceptanceTest(
                id="T1",
                description="Click 2, +, 3, =",
                expected_result="Display shows 5",
            )
        ],
        ui_notes="Centered card layout with large clickable buttons.",
    )


def test_sanitize_project_name():
    assert sanitize_project_name("My Cool App!!") == "my-cool-app"
    assert sanitize_project_name("   ") == "generated-app"
    assert sanitize_project_name("Snake_Game 2026") == "snake-game-2026"


def test_extract_html_strips_markdown_fences():
    raw = "Here you go:\n```html\n<!DOCTYPE html><html><body>Hi</body></html>\n```"
    assert extract_html(raw) == "<!DOCTYPE html><html><body>Hi</body></html>"


def test_extract_html_handles_content_blocks():
    raw = [{"type": "text", "text": "<!DOCTYPE html><html><body>OK</body></html>"}]
    assert extract_html(raw) == "<!DOCTYPE html><html><body>OK</body></html>"


def test_save_html_writes_expected_path(tmp_path: Path):
    html = "<!DOCTYPE html><html><body>Calculator</body></html>"
    saved = save_html("My Calculator!", html, base_dir=tmp_path)
    assert saved == tmp_path / "my-calculator" / "index.html"
    assert saved.read_text(encoding="utf-8") == html


def test_token_usage_helpers():
    msg = SimpleNamespace(
        usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
    )
    extracted = extract_token_usage(msg)
    assert extracted == {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
    merged = merge_token_usage(extracted, {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30})
    assert merged == {"input_tokens": 120, "output_tokens": 60, "total_tokens": 180}


def test_is_retryable_error():
    assert is_retryable_error(RuntimeError("429 ResourceExhausted: rate limit"))
    assert is_retryable_error(RuntimeError("503 Service Unavailable"))
    assert is_quota_exhausted_error(RuntimeError("GenerateRequestsPerDayPerProjectPerModel-FreeTier"))
    assert not is_retryable_error(RuntimeError("429 RESOURCE_EXHAUSTED {'quota_limit_value': '0'}"))
    assert not is_retryable_error(RuntimeError("GenerateRequestsPerDay limit exceeded"))
    assert not is_retryable_error(ValueError("Invalid API key"))


def test_fallback_gemini_switches_on_daily_quota():
    _EXHAUSTED_MODELS.clear()
    tried: list[str] = []

    class FakeClient:
        def __init__(self, name: str):
            self.name = name

        def invoke(self, messages):
            tried.append(self.name)
            if self.name == "primary":
                raise RuntimeError("429 GenerateRequestsPerDayPerProjectPerModel-FreeTier")
            return SimpleNamespace(content="OK")

    proxy = FallbackGeminiLLM(
        models=["primary", "backup"],
        thinking_level="MEDIUM",
        factory=lambda name, level: FakeClient(name),
    )
    res = proxy.invoke("hi")
    assert res.content == "OK"
    assert tried == ["primary", "backup"]
    _EXHAUSTED_MODELS.clear()


def test_planner_and_coder_nodes_with_fake_llm(tmp_path: Path):
    class FakeStructuredPlanner:
        def invoke(self, messages):
            return {
                "parsed": _sample_plan("Simple Calculator!"),
                "raw": SimpleNamespace(
                    usage_metadata={"input_tokens": 10, "output_tokens": 20, "total_tokens": 30}
                ),
            }

    class FakePlannerLLM:
        def with_structured_output(self, schema, include_raw=False):
            assert schema is AppPlan
            assert include_raw is True
            return FakeStructuredPlanner()

    class FakeCoderLLM:
        def invoke(self, messages):
            return SimpleNamespace(
                content="```html\n<!DOCTYPE html><html><body><h1>Calc</h1></body></html>\n```",
                usage_metadata={"input_tokens": 15, "output_tokens": 40, "total_tokens": 55},
            )

    state = {"user_request": "make a calculator", "token_usage": {}}
    plan_update = planner_node(state, llm=FakePlannerLLM())
    assert plan_update["plan"].project_name == "simple-calculator"
    assert plan_update["token_usage"]["total_tokens"] == 30

    state.update(plan_update)
    code_update = coder_node(state, llm=FakeCoderLLM(), outputs_dir=tmp_path)
    saved_path = Path(code_update["output_path"])
    assert saved_path.exists()
    assert "<h1>Calc</h1>" in saved_path.read_text(encoding="utf-8")
    assert code_update["token_usage"]["total_tokens"] == 85


def test_graph_interrupt_feedback_loop_and_approve():
    calls = {"planner": 0, "coder": 0}

    def fake_planner(state):
        calls["planner"] += 1
        title = "Calculator v2" if "dark mode" in state.get("feedback", "") else "Calculator v1"
        plan = _sample_plan().model_copy(update={"app_title": title})
        return {"plan": plan, "approved": False, "feedback": ""}

    def fake_coder(state):
        calls["coder"] += 1
        return {
            "html_code": "<!DOCTYPE html><html><body>Done</body></html>",
            "output_path": "outputs/simple-calculator/index.html",
        }

    graph = build_graph(planner_fn=fake_planner, coder_fn=fake_coder)
    config = {"configurable": {"thread_id": "test-thread"}}

    graph.invoke({"user_request": "make a calculator"}, config=config)
    assert calls == {"planner": 1, "coder": 0}
    assert graph.get_state(config).values["plan"].app_title == "Calculator v1"

    # Reject once with feedback -> should re-run planner
    resume_approval(graph, config=config, approved=False, feedback="add dark mode")
    assert calls == {"planner": 2, "coder": 0}
    assert graph.get_state(config).values["plan"].app_title == "Calculator v2"

    # Approve -> should run coder and finish
    result = resume_approval(graph, config=config, approved=True)
    assert calls == {"planner": 2, "coder": 1}
    assert result["output_path"] == "outputs/simple-calculator/index.html"
    assert not graph.get_state(config).next
