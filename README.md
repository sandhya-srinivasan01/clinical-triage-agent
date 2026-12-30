# Clinical Prior-Authorization & Triage Copilot

LangGraph-based prior-authorization triage pipeline that redacts PHI, retrieves policy chunks, gates on minimum relevance, calls Gemini for structured triage determinations, and verifies policy citations before returning a disposition.

## Architecture & Pipeline

1. **Redact (`src/guardrails.py`)**: Masks emails, phone numbers, SSNs, and MRN/ID patterns before external calls.
2. **Retrieve (`src/retriever.py`)**: Fetches top policy chunks (`top_k=3`) and checks `top_score >= SETTINGS.evidence_min_score`.
3. **Draft (`src/graph.py`, `src/llm_client.py`)**: Fails closed to `escalate_human` if evidence fails the gate or LLM calls error; otherwise requests JSON matching `decision`, `cited_policy_ids`, `rationale`, and `confidence`, unwrapping single-element JSON lists when needed.
4. **Verify (`src/graph.py`)**: Filters `cited_policy_ids` against retrieved policy IDs and escalates if a non-escalation decision has no verified citations.

## Environment Setup

Uses Conda environment `pa-copilot` with Python 3.11.


