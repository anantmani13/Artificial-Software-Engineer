"""Retrieval subgraph: fast Basic RAG and batched CRAG + Self-RAG with DuckDuckGo fallback."""

from __future__ import annotations

import hashlib
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.llm import extract_token_usage, get_fast_llm, invoke_with_retry, merge_token_usage
from src.state import (
    AppPlan,
    BuilderState,
    OutputAlignmentCheck,
    RetrievalDecision,
    RetrievalGrade,
)
from src.vector_store import SkillDocument, SkillStore, get_skill_store

WebSearchFn = Callable[[str], list[SkillDocument]]

LOW_SCORE_CUTOFF = 0.35
HIGH_SCORE_AUTO_KEEP = 0.75


class BatchGradeItem(BaseModel):
    id: str
    relevant: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class BatchGradeResponse(BaseModel):
    grades: list[BatchGradeItem] = Field(default_factory=list)


def _default_web_search(query: str, max_results: int = 3) -> list[SkillDocument]:
    """Keyless DuckDuckGo fallback search via ddgs when Pinecone hits are weak."""
    try:
        from ddgs import DDGS
    except ImportError:
        return []

    search_query = f"{query} HTML CSS JavaScript example"
    try:
        results = DDGS().text(search_query, max_results=max_results) or []
    except Exception:
        return []

    docs: list[SkillDocument] = []
    for idx, item in enumerate(results):
        title = str(item.get("title") or f"Web result {idx + 1}")
        body = str(item.get("body") or "").strip()
        href = str(item.get("href") or "").strip()
        if not body:
            continue
        doc_id = hashlib.sha1(f"web:{href or title}".encode("utf-8")).hexdigest()[:16]
        docs.append(
            SkillDocument(
                id=doc_id,
                title=title,
                request=query,
                snippet=f"{body}\nSource: {href}" if href else body,
                tags=["web_fallback", "duckduckgo"],
            )
        )
    return docs


def _format_skills(docs: list[SkillDocument]) -> str:
    if not docs:
        return ""
    blocks = []
    for doc in docs:
        blocks.append(
            f"### {doc.title} (score={doc.score:.2f})\n"
            f"Original request: {doc.request}\n"
            f"```html\n{doc.snippet}\n```"
        )
    return "\n\n".join(blocks)


def _decide_retrieval(
    user_request: str,
    plan: AppPlan | None,
    model: Any,
) -> tuple[RetrievalDecision, dict[str, int]]:
    structured = model.with_structured_output(RetrievalDecision, include_raw=True)
    plan_text = plan.summary if plan else ""
    messages = [
        SystemMessage(
            content=(
                "Decide whether searching a memory of HTML/CSS/JS apps would help build this app. "
                "Return a concise search query if yes."
            )
        ),
        HumanMessage(content=f"Request: {user_request}\nSummary: {plan_text}"),
    ]
    response = invoke_with_retry(lambda: structured.invoke(messages))
    decision: RetrievalDecision = response["parsed"]
    return decision, extract_token_usage(response.get("raw"))


def _grade_documents_batch(
    user_request: str,
    docs: list[SkillDocument],
    model: Any,
) -> tuple[dict[str, RetrievalGrade], dict[str, int]]:
    """Grade all candidate documents in ONE LLM call instead of 1 call per document."""
    if not docs:
        return {}, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    # Try batch grading first (fast: 1 call for all docs)
    try:
        structured = model.with_structured_output(BatchGradeResponse, include_raw=True)
        items_text = "\n\n".join(
            f"ID: {d.id}\nTitle: {d.title}\nOriginal request: {d.request}\nSnippet:\n{d.snippet[:600]}"
            for d in docs
        )
        messages = [
            SystemMessage(
                content=(
                    "You are a strict CRAG grader. For EACH item ID below, decide if it is "
                    "directly useful for building the user's app. Return one grade per ID."
                )
            ),
            HumanMessage(content=f"User request: {user_request}\n\nItems:\n{items_text}"),
        ]
        response = invoke_with_retry(lambda: structured.invoke(messages))
        parsed: BatchGradeResponse = response["parsed"]
        grade_map = {
            g.id: RetrievalGrade(relevant=g.relevant, score=g.score, reason=g.reason)
            for g in (parsed.grades if parsed else [])
        }
        if grade_map:
            return grade_map, extract_token_usage(response.get("raw"))
    except Exception:
        pass

    # Fallback for test fakes implementing only single RetrievalGrade schema
    single_structured = model.with_structured_output(RetrievalGrade, include_raw=True)
    total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    grade_map = {}
    for doc in docs:
        messages = [
            SystemMessage(
                content="Grade whether this HTML/JS snippet is directly useful for the user's app."
            ),
            HumanMessage(
                content=(
                    f"User request: {user_request}\n\n"
                    f"Retrieved item:\nTitle: {doc.title}\n"
                    f"Original request: {doc.request}\n"
                    f"Snippet preview:\n{doc.snippet[:1200]}"
                )
            ),
        ]
        response = invoke_with_retry(lambda: single_structured.invoke(messages))
        grade_map[doc.id] = response["parsed"]
        total_usage = merge_token_usage(total_usage, extract_token_usage(response.get("raw")))
    return grade_map, total_usage


def retrieval_node(
    state: BuilderState,
    llm: Any = None,
    store: SkillStore | None = None,
    web_search_fn: WebSearchFn | None = None,
    relevance_threshold: float = 0.6,
) -> dict[str, Any]:
    """Retrieve skill memory context quickly using pre-filtering and batched CRAG grading."""
    mode = (state.get("rag_mode") or "none").lower()
    if mode == "none":
        return {"retrieved_context": "", "rag_trace": ["rag_mode=none (skipped)"]}

    user_request = state.get("user_request", "")
    plan = state.get("plan")
    memory = store or get_skill_store()
    trace: list[str] = []
    usage = dict(state.get("token_usage") or {})

    if mode == "basic":
        docs = memory.search_skills(user_request, top_k=3)
        trace.append(f"basic_rag: retrieved {len(docs)} item(s)")
        return {
            "retrieved_context": _format_skills(docs),
            "rag_trace": trace,
            "token_usage": usage,
        }

    # Separate modes: "crag" (grading + DuckDuckGo fallback), "self_rag" (decide + output check), "crag_self_rag" (both)
    use_self_rag = mode in {"self_rag", "crag_self_rag"}
    use_crag = mode in {"crag", "crag_self_rag"}

    model = llm or get_fast_llm()
    query = user_request

    if use_self_rag:
        decision, d_usage = _decide_retrieval(user_request, plan, model)
        usage = merge_token_usage(usage, d_usage)
        trace.append(f"self_rag_decide: needs_retrieval={decision.needs_retrieval}")
        if not decision.needs_retrieval:
            return {"retrieved_context": "", "rag_trace": trace, "token_usage": usage}
        query = decision.query.strip() or user_request

    candidates = memory.search_skills(query, top_k=3)
    trace.append(f"retrieve(q='{query}'): found {len(candidates)} candidate(s)")

    if not use_crag:
        # self_rag-only: skip CRAG grading and DuckDuckGo fallback
        return {
            "retrieved_context": _format_skills(candidates),
            "rag_trace": trace,
            "token_usage": usage,
        }

    # Fast vector-score pre-filter (saves LLM calls on obvious hits/misses)
    kept: list[SkillDocument] = []
    to_grade: list[SkillDocument] = []
    for doc in candidates:
        if doc.score >= HIGH_SCORE_AUTO_KEEP:
            kept.append(doc)
            trace.append(f"auto_keep({doc.id}): score={doc.score:.2f}")
        elif doc.score > 0 and doc.score < LOW_SCORE_CUTOFF:
            trace.append(f"auto_drop({doc.id}): score={doc.score:.2f}")
        else:
            to_grade.append(doc)

    # Single batched CRAG grading call for borderline candidates
    if to_grade:
        grade_map, g_usage = _grade_documents_batch(user_request, to_grade, model)
        usage = merge_token_usage(usage, g_usage)
        for doc in to_grade:
            grade = grade_map.get(doc.id)
            if grade and grade.relevant and grade.score >= relevance_threshold:
                kept.append(doc)
            score_str = f"{grade.score:.2f}" if grade else "n/a"
            rel_str = str(grade.relevant) if grade else "False"
            trace.append(f"crag_grade({doc.id}): relevant={rel_str}, score={score_str}")

    # Still weak -> go straight to DuckDuckGo fallback (one batch grade, no slow rewrite loop)
    if not kept:
        search = web_search_fn or _default_web_search
        web_docs = search(user_request)
        if web_docs:
            trace.append(f"web_fallback: found {len(web_docs)} item(s)")
            web_grades, w_usage = _grade_documents_batch(user_request, web_docs, model)
            usage = merge_token_usage(usage, w_usage)
            for doc in web_docs:
                grade = web_grades.get(doc.id)
                if grade and grade.relevant and grade.score >= relevance_threshold:
                    kept.append(doc)
        else:
            trace.append("web_fallback: no results — passing empty context")

    return {
        "retrieved_context": _format_skills(kept),
        "rag_trace": trace,
        "token_usage": usage,
    }


def check_output_alignment_node(state: BuilderState, llm: Any = None) -> dict[str, Any]:
    """Self-RAG output check (skipped if Playwright already passed all browser tests)."""
    if (state.get("rag_mode") or "none").lower() not in {"self_rag", "crag_self_rag"}:
        return {"alignment_check": None}

    report = state.get("test_report")
    if report and report.passed and report.test_results:
        trace = list(state.get("rag_trace") or [])
        trace.append("self_rag_output_check: skipped (Playwright tests already passed)")
        return {
            "alignment_check": OutputAlignmentCheck(
                aligned=True,
                summary="Verified by passing Playwright acceptance tests.",
            ),
            "rag_trace": trace,
        }

    html_code = state.get("html_code", "")
    user_request = state.get("user_request", "")
    if not html_code:
        return {"alignment_check": None}

    model = llm or get_fast_llm()
    structured = model.with_structured_output(OutputAlignmentCheck, include_raw=True)
    messages = [
        SystemMessage(
            content=(
                "Check whether the generated HTML app genuinely addresses the user's request."
            )
        ),
        HumanMessage(
            content=f"User request: {user_request}\n\nGenerated HTML:\n{html_code[:6000]}"
        ),
    ]
    response = invoke_with_retry(lambda: structured.invoke(messages))
    check: OutputAlignmentCheck = response["parsed"]
    usage = extract_token_usage(response.get("raw"))
    trace = list(state.get("rag_trace") or [])
    trace.append(f"self_rag_output_check: aligned={check.aligned}")
    return {
        "alignment_check": check,
        "rag_trace": trace,
        "token_usage": merge_token_usage(state.get("token_usage"), usage),
    }


def save_passing_skill_node(
    state: BuilderState,
    store: SkillStore | None = None,
) -> dict[str, Any]:
    """Save every built app into Pinecone skill memory, tagged with its test status."""
    report = state.get("test_report")
    plan = state.get("plan")
    html_code = state.get("html_code", "")
    if not (plan and html_code):
        return {}

    if (state.get("rag_mode") or "none").lower() == "none":
        return {}

    status_tag = "passed" if (report and report.passed) else (state.get("final_status") or "unverified")
    memory = store or get_skill_store()
    doc_id = hashlib.sha1(f"{plan.project_name}:{state.get('user_request', '')}".encode()).hexdigest()[:16]
    memory.add_skill(
        SkillDocument(
            id=doc_id,
            title=plan.app_title,
            request=state.get("user_request", ""),
            snippet=html_code[:3800],
            tags=[plan.project_name, status_tag],
        )
    )
    trace = list(state.get("rag_trace") or [])
    trace.append(f"skill_memory_saved: {doc_id} ({status_tag})")
    return {"rag_trace": trace}
