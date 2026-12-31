"""Phase 7 retrieval subgraph: Basic RAG, CRAG, and Self-RAG for skill memory."""

from __future__ import annotations

import hashlib
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.llm import extract_token_usage, get_llm, invoke_with_retry, merge_token_usage
from src.state import (
    AppPlan,
    BuilderState,
    OutputAlignmentCheck,
    RetrievalDecision,
    RetrievalGrade,
)
from src.vector_store import SkillDocument, SkillStore, get_skill_store

WebSearchFn = Callable[[str], list[SkillDocument]]


class RewrittenQuery(BaseModel):
    query: str = Field(description="Cleaner, more specific search query for HTML/JS patterns.")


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
                "You are a Self-RAG router for an AI app builder. "
                "Decide whether searching a memory of previously passing HTML/CSS/JS apps "
                "would meaningfully help build this app. Provide a concise search query if yes."
            )
        ),
        HumanMessage(content=f"Request: {user_request}\nSummary: {plan_text}"),
    ]
    response = invoke_with_retry(lambda: structured.invoke(messages))
    decision: RetrievalDecision = response["parsed"]
    return decision, extract_token_usage(response.get("raw"))


def _grade_document(
    user_request: str,
    doc: SkillDocument,
    model: Any,
) -> tuple[RetrievalGrade, dict[str, int]]:
    structured = model.with_structured_output(RetrievalGrade, include_raw=True)
    messages = [
        SystemMessage(
            content=(
                "You are a CRAG relevance grader. Grade whether the retrieved HTML/JS snippet "
                "is directly useful for building the user's requested app. "
                "Be strict: mark relevant=False if it is for a different kind of app."
            )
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
    response = invoke_with_retry(lambda: structured.invoke(messages))
    grade: RetrievalGrade = response["parsed"]
    return grade, extract_token_usage(response.get("raw"))


def _rewrite_query(
    user_request: str,
    previous_query: str,
    model: Any,
) -> tuple[str, dict[str, int]]:
    structured = model.with_structured_output(RewrittenQuery, include_raw=True)
    messages = [
        SystemMessage(
            content=(
                "Rewrite the search query to find reusable HTML/CSS/JS app patterns "
                "that better match the user's request."
            )
        ),
        HumanMessage(
            content=f"User request: {user_request}\nPrevious weak query: {previous_query}"
        ),
    ]
    response = invoke_with_retry(lambda: structured.invoke(messages))
    rewritten: RewrittenQuery = response["parsed"]
    return rewritten.query, extract_token_usage(response.get("raw"))


def retrieval_node(
    state: BuilderState,
    llm: Any = None,
    store: SkillStore | None = None,
    web_search_fn: WebSearchFn | None = None,
    relevance_threshold: float = 0.6,
) -> dict[str, Any]:
    """Retrieve skill memory context according to rag_mode ('none', 'basic', 'crag_self_rag')."""
    mode = (state.get("rag_mode") or "none").lower()
    if mode == "none":
        return {"retrieved_context": "", "rag_trace": ["rag_mode=none (skipped)"]}

    user_request = state.get("user_request", "")
    plan = state.get("plan")
    memory = store or get_skill_store()
    trace: list[str] = []
    usage = dict(state.get("token_usage") or {})

    # Basic RAG: simple vector search, pass top-k directly to Coder
    if mode == "basic":
        docs = memory.search_skills(user_request, top_k=3)
        trace.append(f"basic_rag: retrieved {len(docs)} item(s)")
        return {
            "retrieved_context": _format_skills(docs),
            "rag_trace": trace,
            "token_usage": usage,
        }

    # CRAG + Self-RAG mode
    model = llm or get_llm()
    decision, d_usage = _decide_retrieval(user_request, plan, model)
    usage = merge_token_usage(usage, d_usage)
    trace.append(f"self_rag_decide: needs_retrieval={decision.needs_retrieval} ({decision.reason})")

    if not decision.needs_retrieval:
        return {"retrieved_context": "", "rag_trace": trace, "token_usage": usage}

    query = decision.query.strip() or user_request
    candidates = memory.search_skills(query, top_k=3)
    trace.append(f"retrieve(q='{query}'): found {len(candidates)} candidate(s)")

    kept: list[SkillDocument] = []
    for doc in candidates:
        grade, g_usage = _grade_document(user_request, doc, model)
        usage = merge_token_usage(usage, g_usage)
        if grade.relevant and grade.score >= relevance_threshold:
            kept.append(doc)
        trace.append(
            f"crag_grade({doc.id}): relevant={grade.relevant}, score={grade.score:.2f}"
        )

    # Weak retrieval -> rewrite query once and re-search
    if not kept:
        rewritten, r_usage = _rewrite_query(user_request, query, model)
        usage = merge_token_usage(usage, r_usage)
        trace.append(f"crag_rewrite: '{query}' -> '{rewritten}'")
        retry_docs = memory.search_skills(rewritten, top_k=3)
        for doc in retry_docs:
            grade, g_usage = _grade_document(user_request, doc, model)
            usage = merge_token_usage(usage, g_usage)
            if grade.relevant and grade.score >= relevance_threshold:
                kept.append(doc)
            trace.append(
                f"crag_regrade({doc.id}): relevant={grade.relevant}, score={grade.score:.2f}"
            )

    # Still weak -> optional web search fallback (never pass ungraded/irrelevant context)
    if not kept:
        search = web_search_fn or _default_web_search
        web_docs = search(user_request)
        if web_docs:
            trace.append(f"web_fallback: found {len(web_docs)} item(s)")
            for doc in web_docs:
                grade, g_usage = _grade_document(user_request, doc, model)
                usage = merge_token_usage(usage, g_usage)
                if grade.relevant and grade.score >= relevance_threshold:
                    kept.append(doc)
        else:
            trace.append("web_fallback: no results — passing empty context to Coder")

    return {
        "retrieved_context": _format_skills(kept),
        "rag_trace": trace,
        "token_usage": usage,
    }


def check_output_alignment_node(state: BuilderState, llm: Any = None) -> dict[str, Any]:
    """Self-RAG check: verify the generated app actually meets the user's request."""
    if (state.get("rag_mode") or "none").lower() != "crag_self_rag":
        return {"alignment_check": None}

    html_code = state.get("html_code", "")
    user_request = state.get("user_request", "")
    if not html_code:
        return {"alignment_check": None}

    model = llm or get_llm()
    structured = model.with_structured_output(OutputAlignmentCheck, include_raw=True)
    messages = [
        SystemMessage(
            content=(
                "You are a Self-RAG output verifier. Check whether the generated HTML app "
                "genuinely addresses the user's request."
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
    trace.append(f"self_rag_output_check: aligned={check.aligned} ({check.summary})")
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
