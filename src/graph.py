from __future__ import annotations

from typing import TypedDict
from langgraph.graph import END, START, StateGraph

from src.config import SETTINGS
from src.guardrails import redact_phi, validate_decision_label
from src.llm_client import generate_triage_determination
from src.retriever import PolicyChunk, retrieve_policies


class TriageState(TypedDict):
    case_id: str
    raw_request: str
    redacted_request: str
    redaction_counts: dict[str, int]
    retrieved_chunks: list[PolicyChunk]
    evidence_ok: bool
    decision: str
    cited_policy_ids: list[str]
    rationale: str
    confidence: float
    model: str
    latency_ms: float
    error: str | None


def redact_node(state: TriageState) -> dict:
    result = redact_phi(state["raw_request"])
    return {
        "redacted_request": result.text,
        "redaction_counts": result.redacted_counts,
    }


def retrieve_node(state: TriageState) -> dict:
    chunks = retrieve_policies(state["redacted_request"], top_k=3)
    top_score = chunks[0].score if chunks else 0.0
    return {
        "retrieved_chunks": chunks,
        "evidence_ok": top_score >= SETTINGS.evidence_min_score,
    }


def draft_node(state: TriageState) -> dict:
    if not state["evidence_ok"]:
        return {
            "decision": "escalate_human",
            "cited_policy_ids": [],
            "rationale": "Retrieved policy evidence did not clear the minimum relevance gate.",
            "confidence": 0.0,
            "model": "gate",
            "latency_ms": 0.0,
            "error": None,
        }

    context = "\n".join(
        f"[{c.policy_id} | score={c.score}] {c.text}" for c in state["retrieved_chunks"]
    )
    try:
        resp = generate_triage_determination(
            redacted_request=state["redacted_request"],
            policy_context=context,
        )
        det = resp.determination
        return {
            "decision": validate_decision_label(det.decision),
            "cited_policy_ids": det.cited_policy_ids,
            "rationale": det.rationale,
            "confidence": det.confidence,
            "model": resp.model,
            "latency_ms": resp.latency_ms,
            "error": None,
        }
    except Exception as exc:
        return {
            "decision": "escalate_human",
            "cited_policy_ids": [],
            "rationale": "Failed closed to human escalation after LLM error.",
            "confidence": 0.0,
            "model": SETTINGS.provider,
            "latency_ms": 0.0,
            "error": str(exc),
        }


def verify_node(state: TriageState) -> dict:
    available_ids = {c.policy_id for c in state["retrieved_chunks"]}
    valid_citations = [pid for pid in state["cited_policy_ids"] if pid in available_ids]
    decision = state["decision"]

    if decision != "escalate_human" and not valid_citations:
        return {
            "decision": "escalate_human",
            "cited_policy_ids": [],
            "rationale": f"{state['rationale']} (Escalated: no verified policy citation.)",
        }

    return {"cited_policy_ids": valid_citations}


def build_triage_graph():
    graph = StateGraph(TriageState)
    graph.add_node("redact", redact_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("draft", draft_node)
    graph.add_node("verify", verify_node)

    graph.add_edge(START, "redact")
    graph.add_edge("redact", "retrieve")
    graph.add_edge("retrieve", "draft")
    graph.add_edge("draft", "verify")
    graph.add_edge("verify", END)
    return graph.compile()
