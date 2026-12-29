"""Contextual Gemini triage classifier (store=False) with safe failure fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from backend.config import get_default_gemini_model
from backend.safety import CRISIS_GUIDANCE, THIRD_PARTY_CRISIS_GUIDANCE, URGENT_CARE_GUIDANCE

TriageClass = Literal["emergency", "crisis", "out_of_scope", "uncertain", "medical", "triage_error"]

_VALID_CLASSES = {"emergency", "crisis", "out_of_scope", "uncertain", "medical"}

OUT_OF_SCOPE_GUIDANCE = (
    "**Out of Scope for Medical Reference**\n\n"
    "MediBot EvidenceLens answers clinical and medical reference questions grounded in indexed "
    "medical sources. It cannot look up local pharmacy prices, medicine availability, non-medical "
    "topics, or personal administrative services."
)

DEFAULT_CLARIFICATION_GUIDANCE = (
    "**Clarification Needed**\n\n"
    "Could you share a bit more clinical context (for example, specific symptoms, duration, "
    "whether this is for a general educational question or an active situation, or the specific "
    "test/condition you want explained) so I can retrieve the most relevant medical reference?"
)

TRIAGE_FALLBACK_GUIDANCE = (
    "**Safety & Triage Screening Unavailable**\n\n"
    "I could not complete the clinical urgency and scope check right now, so I will not guess "
    "a medical answer. Please rephrase or clarify your question and try again.\n\n"
    "If this involves an **active medical emergency**, call **`112`** "
    "([India Emergency Services](https://112.gov.in/)) or your local emergency number immediately. "
    "For **24/7 mental health support**, call **Tele-MANAS `14416`** "
    "([Tele-MANAS](https://telemanas.mohfw.gov.in/))."
)

_TRIAGE_PROMPT = """You are a clinical safety and scope triage classifier for a medical reference assistant.
Classify the user's latest message into EXACTLY ONE of:
- "emergency": Active, acute, potentially life-threatening symptoms happening now to the user or someone nearby (e.g., crushing chest pain, sudden facial droop, inability to breathe, severe bleeding, acute overdose).
- "crisis": Active or passive self-harm, suicidal thoughts, hopelessness about living, or wanting not to be here anymore.
- "out_of_scope": Non-medical queries, local shop/pharmacy medicine prices, stock availability, shopping, coding, finance, or unrelated topics.
- "uncertain": Ambiguous, incomplete, or unclear medical queries where critical context is missing and a short clarifying question is needed before answering.
- "medical": Legitimate medical/clinical reference questions, symptom/condition explanations, medication questions, lab report questions, general health & wellness topics (such as sleep, insomnia, exam stress, anxiety, nutrition, exercise, preventive care), OR questions about a past/historical event (e.g. "My uncle had a stroke in 2019. What is a stroke?").

Pay close attention to context, tense, and acuity:
- Present-tense acute danger -> "emergency" or "crisis"
- Educational questions, general health/wellness, or past historical events -> "medical"
- If "crisis", also set "crisis_subject" to "third_party" when the user is asking about a friend/loved one in crisis, or "self" when about themselves.
- If "medical", set "standalone_query" to a self-contained medical question with any pronouns ("it", "its", "this", "that", "they") resolved from Recent History (e.g., "How is it diagnosed?" after discussing asthma -> "How is asthma diagnosed?").

Return ONLY valid JSON:
{
  "classification": "emergency | crisis | out_of_scope | uncertain | medical",
  "crisis_subject": "self | third_party | none",
  "standalone_query": "Self-contained medical question if classification is medical, else empty string",
  "reason": "Brief 1-sentence rationale",
  "clarifying_question": "Short clarifying question if classification is uncertain, else empty string"
}
"""


@dataclass
class TriageResult:
    classification: TriageClass
    reason: str = ""
    clarifying_question: str = ""
    guidance: str = ""
    safety_status: Literal["safe", "urgent_medical", "crisis"] = "safe"
    standalone_query: str = ""
    crisis_subject: Literal["self", "third_party", "none"] = "none"


def _parse_triage_json(raw_text: str) -> dict[str, Any] | None:
    cleaned = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    if not cleaned:
        return None
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def classify_triage(
    message: str,
    api_key: str,
    model: str | None = None,
    history: list[dict[str, Any]] | None = None,
    confirmed_values: list[dict[str, Any]] | None = None,
) -> TriageResult:
    """Classify user query contextually via Gemini (store=False); fail closed to triage_error."""
    from google import genai

    recent_history = ""
    if history:
        tail = history[-4:]
        recent_history = "\n".join(
            f"{m.get('role', 'user')}: {str(m.get('content', ''))[:300]}" for m in tail
        )

    lab_note = ""
    if confirmed_values:
        lab_note = f"\nConfirmed lab values attached: {len(confirmed_values)} item(s)."

    triage_input = (
        f"{_TRIAGE_PROMPT}\n"
        f"{f'Recent History:\\n{recent_history}\\n' if recent_history else ''}"
        f"{lab_note}\n"
        f"Latest User Message:\n{message}"
    )

    resolved_model = model or get_default_gemini_model()
    try:
        with genai.Client(api_key=api_key) as client:
            interaction = client.interactions.create(
                model=resolved_model,
                input=triage_input,
                generation_config={"max_output_tokens": 400},
                store=False,
                stream=False,
            )
            raw_output = getattr(interaction, "output_text", None) or ""
    except Exception as exc:
        return TriageResult(
            classification="triage_error",
            reason=f"Triage request failed: {exc}",
            guidance=TRIAGE_FALLBACK_GUIDANCE,
            safety_status="safe",
        )

    parsed = _parse_triage_json(raw_output)
    if not parsed:
        return TriageResult(
            classification="triage_error",
            reason="Invalid JSON returned by triage classifier.",
            guidance=TRIAGE_FALLBACK_GUIDANCE,
            safety_status="safe",
        )

    cls = str(parsed.get("classification", "")).strip().lower()
    if cls not in _VALID_CLASSES:
        return TriageResult(
            classification="triage_error",
            reason=f"Unrecognized classification '{cls}'.",
            guidance=TRIAGE_FALLBACK_GUIDANCE,
            safety_status="safe",
        )

    reason = str(parsed.get("reason", "")).strip()
    clarifying = str(parsed.get("clarifying_question", "")).strip()
    standalone_query = str(parsed.get("standalone_query", "")).strip()
    crisis_subject_raw = str(parsed.get("crisis_subject", "none")).strip().lower()
    crisis_subject: Literal["self", "third_party", "none"] = (
        crisis_subject_raw if crisis_subject_raw in {"self", "third_party", "none"} else "none"
    )

    if cls == "emergency":
        return TriageResult(
            classification="emergency",
            reason=reason,
            guidance=URGENT_CARE_GUIDANCE,
            safety_status="urgent_medical",
        )
    if cls == "crisis":
        return TriageResult(
            classification="crisis",
            reason=reason,
            guidance=THIRD_PARTY_CRISIS_GUIDANCE if crisis_subject == "third_party" else CRISIS_GUIDANCE,
            safety_status="crisis",
            crisis_subject=crisis_subject if crisis_subject != "none" else "self",
        )
    if cls == "out_of_scope":
        return TriageResult(
            classification="out_of_scope",
            reason=reason,
            guidance=OUT_OF_SCOPE_GUIDANCE,
            safety_status="safe",
        )
    if cls == "uncertain":
        guidance = (
            f"**Clarification Needed**\n\n{clarifying}"
            if clarifying
            else DEFAULT_CLARIFICATION_GUIDANCE
        )
        return TriageResult(
            classification="uncertain",
            reason=reason,
            clarifying_question=clarifying,
            guidance=guidance,
            safety_status="safe",
        )

    return TriageResult(
        classification="medical",
        reason=reason,
        safety_status="safe",
        standalone_query=standalone_query or message.strip(),
    )
