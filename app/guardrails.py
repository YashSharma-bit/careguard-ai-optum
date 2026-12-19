from __future__ import annotations

from dataclasses import dataclass
import re

_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_MEMBER_ID_PATTERN = re.compile(r"\b(?:MBR|MEM|POL)[-_]?\d{6,10}\b", re.IGNORECASE)
_PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
_EMAIL_PATTERN = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_DOB_PATTERN = re.compile(r"\b(?:DOB|dob)[:\s]*\d{2,4}[-/]\d{2}[-/]\d{2,4}\b")

_HIGH_RISK_TERMS = (
    "cauda equina",
    "chest pain",
    "denial",
    "appeal",
    "emergency",
    "malignancy",
    "motor deficit",
    "prescribe",
    "diagnose",
)


@dataclass(frozen=True)
class RedactionResult:
    sanitized_text: str
    redactions_applied: int


@dataclass(frozen=True)
class GuardrailDecision:
    requires_human_review: bool
    escalation_reason: str | None


def redact_phi(text: str) -> RedactionResult:
    """Mask SSNs, member policy IDs, phone numbers, emails, and DOB fields before LLM/logging."""
    count = 0

    def _sub(pattern: re.Pattern[str], repl: str, src: str) -> str:
        nonlocal count
        updated, n = pattern.subn(repl, src)
        count += n
        return updated

    sanitized = _sub(_SSN_PATTERN, "[REDACTED_SSN]", text)
    sanitized = _sub(_MEMBER_ID_PATTERN, "[REDACTED_MEMBER_ID]", sanitized)
    sanitized = _sub(_DOB_PATTERN, "DOB: [REDACTED_DOB]", sanitized)
    sanitized = _sub(_PHONE_PATTERN, "[REDACTED_PHONE]", sanitized)
    sanitized = _sub(_EMAIL_PATTERN, r"\1***@\2", sanitized)
    return RedactionResult(sanitized_text=sanitized, redactions_applied=count)


def evaluate_hitl_guardrail(query: str, retrieval_score: float, threshold: float = 0.35) -> GuardrailDecision:
    """Trigger human-in-the-loop (HITL) escalation for clinical red flags, denials, or low RAG confidence."""
    lowered = query.lower()
    for term in _HIGH_RISK_TERMS:
        if term in lowered:
            return GuardrailDecision(
                requires_human_review=True,
                escalation_reason=f"Policy guardrail triggered on high-risk term: '{term}'",
            )

    if retrieval_score < threshold:
        return GuardrailDecision(
            requires_human_review=True,
            escalation_reason=f"Retrieval confidence ({retrieval_score:.2f}) below threshold ({threshold:.2f})",
        )

    return GuardrailDecision(requires_human_review=False, escalation_reason=None)
