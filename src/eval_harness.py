from __future__ import annotations

import json
from pathlib import Path

from src.config import SETTINGS
from src.graph import build_triage_graph


def load_cases(path: Path | None = None) -> list[dict]:
    target = path or SETTINGS.eval_path
    if not target.exists():
        return []
    cases: list[dict] = []
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def run_evaluation(cases_path: Path | None = None) -> dict:
    app = build_triage_graph()
    cases = load_cases(cases_path)
    if not cases:
        return {"total": 0, "route_accuracy": 0.0, "results": []}

    results: list[dict] = []
    correct_routes = 0

    for case in cases:
        state_out = app.invoke(
            {
                "case_id": case["case_id"],
                "raw_request": case["request"],
                "redacted_request": "",
                "redaction_counts": {},
                "retrieved_chunks": [],
                "evidence_ok": False,
                "decision": "",
                "cited_policy_ids": [],
                "rationale": "",
                "confidence": 0.0,
                "model": "",
                "latency_ms": 0.0,
                "error": None,
            }
        )
        expected = case.get("expected_route", "")
        actual = state_out["decision"]
        matched = actual == expected
        if matched:
            correct_routes += 1

        results.append(
            {
                "case_id": case["case_id"],
                "expected": expected,
                "actual": actual,
                "match": matched,
                "citations": state_out["cited_policy_ids"],
                "latency_ms": state_out["latency_ms"],
                "error": state_out["error"],
            }
        )

    accuracy = correct_routes / len(cases)
    return {
        "total": len(cases),
        "route_accuracy": round(accuracy, 4),
        "results": results,
    }


if __name__ == "__main__":
    summary = run_evaluation()
    print(json.dumps(summary, indent=2))
