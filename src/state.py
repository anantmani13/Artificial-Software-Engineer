"""Pydantic schemas and LangGraph state definitions for all phases."""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field


class AcceptanceTest(BaseModel):
    """A concrete, user-visible behavior the generated app must satisfy."""

    id: str = Field(description="Short identifier such as T1, T2, T3.")
    description: str = Field(description="What the user does and what should happen.")
    expected_result: str = Field(description="Exact observable outcome to verify.")


class AppPlan(BaseModel):
    """Structured plan created by the Planner agent before coding begins."""

    project_name: str = Field(
        description="Short lowercase kebab-case folder name, e.g. 'simple-calculator'."
    )
    app_title: str = Field(description="Human-readable title of the app.")
    summary: str = Field(description="One or two sentences explaining what the app does.")
    features: list[str] = Field(
        description="Focused list of concrete features to implement (3-8 items)."
    )
    acceptance_tests: list[AcceptanceTest] = Field(
        description="Test cases that verify every core feature (3-8 items)."
    )
    ui_notes: str = Field(
        description="Brief layout and styling guidance so the app looks clean and usable."
    )


class TestCaseResult(BaseModel):
    """Result of executing a single acceptance test in the browser."""

    id: str
    description: str
    passed: bool
    details: str = ""


class BrowserTestReport(BaseModel):
    """Report returned by the Playwright Tester agent."""

    passed: bool
    console_errors: list[str] = Field(default_factory=list)
    page_errors: list[str] = Field(default_factory=list)
    test_results: list[TestCaseResult] = Field(default_factory=list)
    screenshot_path: str = ""
    summary: str = ""


class BrowserAction(BaseModel):
    """One deterministic browser step generated or defined for Playwright."""

    action: Literal["click", "fill", "press", "assert_text", "assert_visible", "wait"]
    selector: str = ""
    value: str = ""
    description: str = ""


class BrowserTestSpec(BaseModel):
    """Executable test plan for a single acceptance test."""

    id: str
    description: str
    steps: list[BrowserAction] = Field(default_factory=list)


class BrowserTestSuite(BaseModel):
    """Collection of executable Playwright test specs."""

    tests: list[BrowserTestSpec] = Field(default_factory=list)


class RetrievalDecision(BaseModel):
    """Self-RAG decision on whether skill memory retrieval is helpful."""

    needs_retrieval: bool
    query: str = ""
    reason: str = ""


class RetrievalGrade(BaseModel):
    """CRAG relevance grade for a single retrieved snippet/app."""

    relevant: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class OutputAlignmentCheck(BaseModel):
    """Self-RAG check verifying the generated app matches the user request."""

    aligned: bool
    issues: list[str] = Field(default_factory=list)
    summary: str = ""


class CriticReview(BaseModel):
    """Visual review produced by the Critic agent from a browser screenshot."""

    score: int = Field(ge=1, le=10)
    strengths: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    should_refine: bool = False


class BuilderState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes across all phases."""

    # Core (Phase 1)
    user_request: str
    plan: AppPlan | None
    approved: bool
    feedback: str
    html_code: str
    output_path: str
    token_usage: dict[str, int]

    # Testing & Debugging (Phase 2)
    test_report: BrowserTestReport | None
    fixed_test_specs: list[dict]
    debug_attempts: int
    max_debug_attempts: int
    final_status: str  # "passed", "failed_after_retries", "build_only", "tester_unavailable"

    # Chat editing & Version history (Phase 6)
    edit_request: str
    version: int
    version_history: list[dict]

    # Retrieval / Skill Memory (Phase 7)
    rag_mode: str  # "none", "basic", "crag_self_rag"
    retrieved_context: str
    rag_trace: list[str]
    alignment_check: OutputAlignmentCheck | None

    # Critic (Phase 8)
    enable_critic: bool
    critic_review: CriticReview | None
    critic_applied: bool

    # Multimodal UI mockup reference (Chainlit attachment)
    reference_image_url: str

    # Speed preference: use Groq for Coder/Debugger when no image is attached
    fast_mode: bool
