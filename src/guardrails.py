from __future__ import annotations

import re
from dataclasses import dataclass

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_MRN_RE = re.compile(r"\b(?:MRN|PAT|ID)[:#\s-]*[A-Z0-9]{5,12}\b", re.IGNORECASE)

ALLOWED_DECISIONS = {"approve_draft", "deny_draft", "escalate_human"}


@dataclass(frozen=True)
class RedactionResult:
    text: str
    redacted_counts: dict[str, int]


def redact_phi(text: str) -> RedactionResult:
    """Redact common identifier patterns before external API calls."""
    counts = {"email": 0, "phone": 0, "ssn": 0, "mrn": 0}

    def _sub(pattern: re.Pattern[str], label: str, token: str, src: str) -> str:
        matches = pattern.findall(src)
        counts[label] = len(matches)
        return pattern.sub(token, src)

    out = text
    out = _sub(_EMAIL_RE, "email", "[REDACTED_EMAIL]", out)
    out = _sub(_PHONE_RE, "phone", "[REDACTED_PHONE]", out)
    out = _sub(_SSN_RE, "ssn", "[REDACTED_SSN]", out)
    out = _sub(_MRN_RE, "mrn", "[REDACTED_MRN]", out)
    return RedactionResult(text=out, redacted_counts=counts)


def validate_decision_label(decision: str) -> str:
    """Fail closed to escalation if the model emits an unknown disposition."""
    normalized = decision.strip().lower()
    return normalized if normalized in ALLOWED_DECISIONS else "escalate_human"
