from __future__ import annotations

import json
import time
from typing import Any, TypedDict
from langgraph.graph import END, StateGraph
from pydantic import BaseModel

from app.config import settings
from app.guardrails import evaluate_hitl_guardrail, redact_phi
from app.rag import policy_rag


class CareGuardResponse(BaseModel):
    sanitized_query: str
    phi_redactions: int
    answer: str
    citations: list[str]
    retrieval_score: float
    requires_human_review: bool
    escalation_reason: str | None
    reasoning_mode: str
    latency_ms: float


class CareGuardState(TypedDict, total=False):
    raw_query: str
    sanitized_query: str
    phi_redactions: int
    retrieved_docs: list[dict[str, Any]]
    top_score: float
    answer: str
    reasoning_mode: str
    requires_human_review: bool
    escalation_reason: str | None


def _node_redact_phi(state: CareGuardState) -> CareGuardState:
    res = redact_phi(state["raw_query"])
    return {
        "sanitized_query": res.sanitized_text,
        "phi_redactions": res.redactions_applied,
    }


def _node_retrieve_policies(state: CareGuardState) -> CareGuardState:
    docs = policy_rag.retrieve(state["sanitized_query"], k=2)
    top_score = float(docs[0]["score"]) if docs else 0.0
    return {"retrieved_docs": docs, "top_score": top_score}


def _generate_with_llm(query: str, docs: list[dict[str, Any]]) -> str | None:
    if not settings.openai_api_key:
        return None
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=settings.openai_model, api_key=settings.openai_api_key, temperature=0)
        msg = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a responsible healthcare policy assistant. Answer ONLY using the provided "
                        "policy excerpts and cite policy filenames. Never fabricate clinical advice."
                    )
                ),
                HumanMessage(content=json.dumps({"query": query, "policies": docs})),
            ]
        )
        return str(msg.content)
    except Exception:
        return None


def _generate_grounded_offline(query: str, docs: list[dict[str, Any]]) -> str:
    if not docs:
        return "No matching policy guidelines were found. Routing to a care coordinator for verification."

    query_tokens = {t.strip(".,?!").lower() for t in query.split() if len(t) > 2}
    top_doc = docs[0]
    body_lines = [
        line.strip()
        for line in str(top_doc["content"]).splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    ranked = sorted(
        body_lines,
        key=lambda line: sum(1 for tok in query_tokens if tok in line.lower()),
        reverse=True,
    )
    excerpt = " ".join(ranked[:2]) if ranked else str(top_doc["title"])
    return f"Per {top_doc['title']} ({top_doc['source']}): {excerpt}"


def _node_generate_answer(state: CareGuardState) -> CareGuardState:
    docs = state.get("retrieved_docs", [])
    llm_answer = _generate_with_llm(state["sanitized_query"], docs)
    if llm_answer is not None:
        return {"answer": llm_answer, "reasoning_mode": "llm"}

    return {
        "answer": _generate_grounded_offline(state["sanitized_query"], docs),
        "reasoning_mode": "grounded_extractive",
    }


def _node_guardrail_check(state: CareGuardState) -> CareGuardState:
    decision = evaluate_hitl_guardrail(
        query=state["sanitized_query"],
        retrieval_score=state.get("top_score", 0.0),
        threshold=settings.hitl_confidence_threshold,
    )
    return {
        "requires_human_review": decision.requires_human_review,
        "escalation_reason": decision.escalation_reason,
    }


def build_careguard_graph() -> Any:
    graph = StateGraph(CareGuardState)
    graph.add_node("redact_phi", _node_redact_phi)
    graph.add_node("retrieve_policies", _node_retrieve_policies)
    graph.add_node("generate_answer", _node_generate_answer)
    graph.add_node("guardrail_check", _node_guardrail_check)

    graph.set_entry_point("redact_phi")
    graph.add_edge("redact_phi", "retrieve_policies")
    graph.add_edge("retrieve_policies", "generate_answer")
    graph.add_edge("generate_answer", "guardrail_check")
    graph.add_edge("guardrail_check", END)
    return graph.compile()


careguard_graph = build_careguard_graph()


def run_careguard_query(query: str) -> CareGuardResponse:
    t0 = time.perf_counter()
    result = careguard_graph.invoke({"raw_query": query})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    citations = [str(d["source"]) for d in result.get("retrieved_docs", [])]

    return CareGuardResponse(
        sanitized_query=result["sanitized_query"],
        phi_redactions=result["phi_redactions"],
        answer=result["answer"],
        citations=citations,
        retrieval_score=round(float(result.get("top_score", 0.0)), 4),
        requires_human_review=bool(result["requires_human_review"]),
        escalation_reason=result.get("escalation_reason"),
        reasoning_mode=result["reasoning_mode"],
        latency_ms=elapsed_ms,
    )
