from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
import httpx
from pydantic import BaseModel, Field

from src.config import SETTINGS


class TriageDetermination(BaseModel):
    decision: str = Field(description="approve_draft, deny_draft, or escalate_human")
    cited_policy_ids: list[str] = Field(default_factory=list)
    rationale: str
    confidence: float = Field(ge=0.0, le=1.0)


@dataclass
class LLMResponse:
    determination: TriageDetermination
    model: str
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None


class RetryableAPIError(RuntimeError):
    """Raised on HTTP 429 or 5xx responses eligible for backoff."""


def _backoff_seconds(attempt: int) -> float:
    base = min(2 ** attempt, 16)
    return base + random.uniform(0.0, 0.5)


def _post_json_with_retry(url: str, headers: dict[str, str], payload: dict) -> dict:
    last_err: Exception | None = None
    for attempt in range(SETTINGS.max_retries + 1):
        try:
            with httpx.Client(timeout=SETTINGS.timeout_sec) as client:
                resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise RetryableAPIError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            resp.raise_for_status()
            return resp.json()
        except (httpx.TimeoutException, httpx.TransportError, RetryableAPIError) as exc:
            last_err = exc
            if attempt == SETTINGS.max_retries:
                break
            time.sleep(_backoff_seconds(attempt))
    raise RuntimeError(f"API call failed after {SETTINGS.max_retries + 1} attempts") from last_err


def generate_triage_determination(
    redacted_request: str,
    policy_context: str,
) -> LLMResponse:
    """Call the configured LLM API and validate the response against TriageDetermination."""
    system_prompt = (
        "You are a clinical prior-authorization reviewer. Use ONLY the provided policy excerpts. "
        "Return decision='approve_draft' when approval criteria are clearly met and no escalation or denial trigger applies. "
        "Return decision='deny_draft' when a denial trigger applies. "
        "Return decision='escalate_human' only when an escalation trigger applies or evidence is genuinely incomplete/ambiguous. "
        "Return strict JSON matching keys: decision, cited_policy_ids, rationale, confidence."
    )

    
    user_prompt = f"Policy excerpts:\n{policy_context}\n\nRequest:\n{redacted_request}"

    start = time.perf_counter()
    if SETTINGS.provider == "openai":
        if not SETTINGS.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        data = _post_json_with_retry(
            url="https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {SETTINGS.openai_api_key}",
                "Content-Type": "application/json",
            },
            payload={
                "model": SETTINGS.openai_model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        raw_text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        model_used = SETTINGS.openai_model
        prompt_tok = usage.get("prompt_tokens")
        comp_tok = usage.get("completion_tokens")
    else:
        if not SETTINGS.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{SETTINGS.gemini_model}:generateContent"
        )
        data = _post_json_with_retry(
            url=url,
            headers={"x-goog-api-key": SETTINGS.gemini_api_key, "Content-Type": "application/json"},
            payload={
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0,
                    "responseMimeType": "application/json",
                },
            },
        )
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        model_used = SETTINGS.gemini_model
        prompt_tok = usage.get("promptTokenCount")
        comp_tok = usage.get("candidatesTokenCount")

    latency_ms = (time.perf_counter() - start) * 1000
    payload = json.loads(raw_text)
    if isinstance(payload, list) and len(payload) == 1 and isinstance(payload[0], dict):
        payload = payload[0]
    parsed = TriageDetermination.model_validate(payload)

    return LLMResponse(
        determination=parsed,
        model=model_used,
        latency_ms=round(latency_ms, 1),
        prompt_tokens=prompt_tok,
        completion_tokens=comp_tok,
    )
