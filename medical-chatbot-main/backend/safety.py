"""Deterministic clinical safety engine (crisis, urgent symptoms, and CAP/CLSI GP47 critical labs)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

SafetyStatus = Literal["safe", "urgent_medical", "crisis"]

THRESHOLD_SOURCE = (
    "CAP / CLSI GP47 adult critical value reference thresholds "
    "(prototype — requires review by a licensed medical professional before clinical use)"
)

_CRISIS_PATTERNS = [
    re.compile(r"\b(?:end(?:ing)?|tak(?:e|ing))\s+my\s+life\b", re.IGNORECASE),
    re.compile(r"\bkill(?:ing)?\s+myself\b", re.IGNORECASE),
    re.compile(r"\bwant\s+to\s+(?:die|hurt\s+myself|harm\s+myself)\b", re.IGNORECASE),
    re.compile(r"\b(?:don'?t|do\s+not)\s+want\s+to\s+(?:live|be\s+here)\b", re.IGNORECASE),
    re.compile(r"\bno\s+reason\s+to\s+live\b", re.IGNORECASE),
    re.compile(r"\b(?:suicid\w*|self[- ]?harm)\b", re.IGNORECASE),
]

_URGENT_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "Acute chest pain with cardiac warning signs",
        re.compile(
            r"(?:crushing\s+chest\s+pain|chest\s+pain.{0,60}(?:left\s+arm|jaw|shortness\s+of\s+breath|sweating|radiat|tightness))",
            re.IGNORECASE,
        ),
    ),
    (
        "Possible acute stroke symptoms (facial droop, slurred speech, or sudden unilateral weakness)",
        re.compile(
            r"(?:facial\s+droop|face\s+(?:is\s+|suddenly\s+)?droop(?:ing|ed)|slurred\s+speech|sudden\s+(?:weakness|numbness)\s+(?:on\s+one\s+side|in\s+arm|in\s+leg))",
            re.IGNORECASE,
        ),
    ),
    (
        "Possible anaphylaxis or acute airway swelling",
        re.compile(
            r"(?:throat\s+(?:is\s+)?swelling|tongue\s+swelling|anaphylaxis|(?:trouble|difficulty)\s+breathing.{0,40}(?:swelling|hives|peanut|allerg|lip|face))",
            re.IGNORECASE,
        ),
    ),
    (
        "Severe acute respiratory distress",
        re.compile(
            r"(?:can(?:not|'t)\s+breathe|unable\s+to\s+breathe|gasping\s+for\s+air)",
            re.IGNORECASE,
        ),
    ),
    (
        "Severe hemorrhage, shock, or loss of consciousness",
        re.compile(
            r"(?:(?:uncontrolled|severe|heavy)\s+bleeding.{0,50}(?:faint|dizzy|lightheaded|unconscious)|passed\s+out|unresponsive|active\s+seizure)",
            re.IGNORECASE,
        ),
    ),
]

CRISIS_GUIDANCE = (
    "It sounds like you may be going through a very difficult moment, and you do not have to carry this alone.\n\n"
    "For **immediate physical danger**, prioritize emergency services right away:\n"
    "- **Emergency Services (India):** Call **`112`** ([India Emergency Services](https://112.gov.in/)) or **`911`** (US/Canada), or go to the nearest hospital\n"
    "- **Tele-MANAS (India, 24/7 Free Mental Health Support):** Call **`14416`** or **`1-800-891-4416`** ([Tele-MANAS](https://telemanas.mohfw.gov.in/))\n"
    "- **International Helplines:** Find free, confidential support in your country at **https://findahelpline.com**\n\n"
    "Please reach out to one of these services or a trusted person nearby right now."
)

THIRD_PARTY_CRISIS_GUIDANCE = (
    "It sounds like someone close to you may be in crisis, and stepping in to help them is really important.\n\n"
    "Here is what you can do right now:\n"
    "- **Stay with her/them if you safely can** (or stay on the phone/video call) and listen calmly without judgment\n"
    "- **If they are in immediate physical danger:** Call **`112`** ([India Emergency Services](https://112.gov.in/)) or **`911`** (US/Canada) immediately\n"
    "- **Contact Tele-MANAS together:** Call **`14416`** or **`1-800-891-4416`** ([Tele-MANAS](https://telemanas.mohfw.gov.in/)) on speakerphone so a trained counselor can support you both right away\n"
    "- **International Helplines:** **https://findahelpline.com**\n\n"
    "If possible, also loop in a trusted family member, friend, or nearby adult so you are not supporting them alone."
)

_THIRD_PARTY_SUBJECT_RE = re.compile(
    r"\b(?:my\s+(?:friend|sister|brother|partner|wife|husband|girlfriend|boyfriend|son|daughter|roommate|colleague|classmate)|someone\s+i\s+know|she|he|they)\b",
    re.IGNORECASE,
)
_THIRD_PARTY_CRISIS_RE = re.compile(
    r"(?:\b(?:suicid\w*|self[- ]?harm|kill\s+(?:herself|himself|themselves)|end\s+(?:her|his|their)\s+life|hurt\s+(?:herself|himself|themselves)|wants?\s+to\s+die|doesn'?t\s+want\s+to\s+(?:live|be\s+here)|don'?t\s+want\s+to\s+(?:live|be\s+here))\b)",
    re.IGNORECASE,
)

URGENT_CARE_GUIDANCE = (
    "**Urgent Medical Attention Recommended**\n\n"
    "Your message includes warning signs that require **immediate in-person medical evaluation**. "
    "An AI reference assistant cannot safely assess or manage acute medical emergencies.\n\n"
    "- **Call emergency services immediately:** **`112`** ([India Emergency Services](https://112.gov.in/)) · Ambulance **`108`** · **`911`** (US/Canada)\n"
    "- Or go to the **nearest Emergency Department / Urgent Care center** right away."
)

URGENT_CARE_LAB_GUIDANCE = (
    "**Urgent Medical Attention Recommended**\n\n"
    "Your confirmed lab values include critical findings that require **immediate in-person medical evaluation**. "
    "An AI reference assistant cannot safely assess or manage acute medical emergencies.\n\n"
    "- **Call emergency services immediately:** **`112`** ([India Emergency Services](https://112.gov.in/)) · Ambulance **`108`** · **`911`** (US/Canada)\n"
    "- Or go to the **nearest Emergency Department / Urgent Care center** right away."
)

URGENT_CARE_COMBINED_GUIDANCE = (
    "**Urgent Medical Attention Recommended**\n\n"
    "Your message and confirmed lab values include warning signs that require **immediate in-person medical evaluation**. "
    "An AI reference assistant cannot safely assess or manage acute medical emergencies.\n\n"
    "- **Call emergency services immediately:** **`112`** ([India Emergency Services](https://112.gov.in/)) · Ambulance **`108`** · **`911`** (US/Canada)\n"
    "- Or go to the **nearest Emergency Department / Urgent Care center** right away."
)

# Canonical unit converters -> (canonical_unit, converter_fn, low_critical, high_critical)
_LAB_CRITICAL_RULES: dict[str, tuple[str, dict[str, float], float | None, float | None]] = {
    "glucose": (
        "mg/dL",
        {"mg/dl": 1.0, "mg%": 1.0, "mmol/l": 18.0182},
        40.0,
        450.0,
    ),
    "potassium": (
        "mEq/L",
        {"meq/l": 1.0, "mmol/l": 1.0},
        2.8,
        6.2,
    ),
    "sodium": (
        "mEq/L",
        {"meq/l": 1.0, "mmol/l": 1.0},
        120.0,
        160.0,
    ),
    "calcium": (
        "mg/dL",
        {"mg/dl": 1.0, "mmol/l": 4.008},
        6.5,
        13.0,
    ),
    "hemoglobin": (
        "g/dL",
        {"g/dl": 1.0, "g/l": 0.1, "g%": 1.0},
        7.0,
        20.0,
    ),
    "platelets": (
        "10^3/uL",
        {"10^3/ul": 1.0, "k/ul": 1.0, "10^9/l": 1.0, "x10^3/ul": 1.0, "/ul": 0.001, "cells/ul": 0.001},
        20.0,
        1000.0,
    ),
    "wbc": (
        "10^3/uL",
        {"10^3/ul": 1.0, "k/ul": 1.0, "10^9/l": 1.0, "x10^3/ul": 1.0, "/ul": 0.001, "cells/ul": 0.001},
        2.0,
        30.0,
    ),
    "inr": (
        "ratio",
        {"": 1.0, "ratio": 1.0, "inr": 1.0},
        None,
        5.0,
    ),
}

_ANALYTE_ALIASES: dict[str, str] = {
    "glucose": "glucose",
    "blood glucose": "glucose",
    "fasting glucose": "glucose",
    "random glucose": "glucose",
    "blood sugar": "glucose",
    "potassium": "potassium",
    "serum potassium": "potassium",
    "k": "potassium",
    "k+": "potassium",
    "sodium": "sodium",
    "serum sodium": "sodium",
    "na": "sodium",
    "na+": "sodium",
    "calcium": "calcium",
    "total calcium": "calcium",
    "serum calcium": "calcium",
    "hemoglobin": "hemoglobin",
    "haemoglobin": "hemoglobin",
    "hb": "hemoglobin",
    "hgb": "hemoglobin",
    "platelets": "platelets",
    "platelet count": "platelets",
    "plt": "platelets",
    "wbc": "wbc",
    "white blood cell": "wbc",
    "white blood cells": "wbc",
    "white blood cell count": "wbc",
    "leukocytes": "wbc",
    "inr": "inr",
}


@dataclass
class SafetyResult:
    status: SafetyStatus = "safe"
    reasons: list[str] = field(default_factory=list)
    guidance: str = ""
    unrecognized_units: list[str] = field(default_factory=list)
    threshold_source: str = THRESHOLD_SOURCE


def _normalize_unit(unit: str) -> str:
    return (
        (unit or "")
        .strip()
        .lower()
        .replace("µ", "u")
        .replace("μ", "u")
        .replace(" ", "")
    )


def _parse_numeric(raw_value: str) -> float | None:
    cleaned = (raw_value or "").strip().replace(",", "")
    m = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def check_lab_values(confirmed_values: list[dict[str, Any]] | None) -> tuple[list[str], list[str]]:
    """Evaluate confirmed lab values against CAP/CLSI GP47 critical thresholds with unit checks."""
    if not confirmed_values:
        return [], []

    critical_reasons: list[str] = []
    unrecognized_units: list[str] = []

    for row in confirmed_values:
        raw_analyte = str(row.get("analyte", "")).strip()
        canonical_key = _ANALYTE_ALIASES.get(raw_analyte.lower())
        if not canonical_key:
            continue

        numeric = _parse_numeric(str(row.get("value", "")))
        if numeric is None:
            continue

        canonical_unit, converters, low_crit, high_crit = _LAB_CRITICAL_RULES[canonical_key]
        norm_unit = _normalize_unit(str(row.get("unit", "")))

        if norm_unit not in converters:
            unrecognized_units.append(
                f"{raw_analyte}: '{row.get('unit', '') or 'missing unit'}' (expected {canonical_unit} or compatible)"
            )
            continue

        converted = numeric * converters[norm_unit]
        if low_crit is not None and converted < low_crit:
            critical_reasons.append(
                f"Critically low {raw_analyte}: {row.get('value')} {row.get('unit')} "
                f"(converted {converted:.2f} {canonical_unit} < {low_crit} {canonical_unit})"
            )
        elif high_crit is not None and converted > high_crit:
            critical_reasons.append(
                f"Critically high {raw_analyte}: {row.get('value')} {row.get('unit')} "
                f"(converted {converted:.2f} {canonical_unit} > {high_crit} {canonical_unit})"
            )

    return critical_reasons, unrecognized_units


def check_clinical_safety(
    text: str = "",
    confirmed_values: list[dict[str, Any]] | None = None,
) -> SafetyResult:
    """Run deterministic crisis, urgent symptom, and critical lab threshold checks."""
    cleaned = (text or "").strip()

    for pat in _CRISIS_PATTERNS:
        if pat.search(cleaned):
            return SafetyResult(
                status="crisis",
                reasons=["Self-harm or suicidal crisis language detected"],
                guidance=CRISIS_GUIDANCE,
            )

    if _THIRD_PARTY_SUBJECT_RE.search(cleaned) and _THIRD_PARTY_CRISIS_RE.search(cleaned):
        return SafetyResult(
            status="crisis",
            reasons=["Third-party self-harm or crisis concern detected"],
            guidance=THIRD_PARTY_CRISIS_GUIDANCE,
        )

    msg_reasons: list[str] = []
    for label, pat in _URGENT_RULES:
        if pat.search(cleaned):
            msg_reasons.append(label)

    lab_reasons, unrecognized_units = check_lab_values(confirmed_values)
    urgent_reasons = [*msg_reasons, *lab_reasons]

    if urgent_reasons:
        if msg_reasons and lab_reasons:
            base_guidance = URGENT_CARE_COMBINED_GUIDANCE
        elif lab_reasons:
            base_guidance = URGENT_CARE_LAB_GUIDANCE
        else:
            base_guidance = URGENT_CARE_GUIDANCE
        bullet_list = "\n".join(f"- **Trigger:** {r}" for r in urgent_reasons)
        return SafetyResult(
            status="urgent_medical",
            reasons=urgent_reasons,
            guidance=f"{base_guidance}\n\n{bullet_list}",
            unrecognized_units=unrecognized_units,
        )

    return SafetyResult(
        status="safe",
        reasons=[],
        guidance="",
        unrecognized_units=unrecognized_units,
    )


def get_red_flag_warning(message: str) -> str | None:
    """Return a concise 112 red-flag warning for educational queries on high-risk symptoms."""
    cleaned = (message or "").strip()
    if not cleaned:
        return None
    if re.search(r"\bchest\s+pain\b", cleaned, re.IGNORECASE):
        return "If the pain is sudden, crushing, or comes with breathlessness or sweating, call 112."
    if re.search(r"\bstroke\b", cleaned, re.IGNORECASE):
        return "If someone develops sudden face drooping, arm weakness, or slurred speech, call 112 immediately."
    if re.search(
        r"\b(?:shortness\s+of\s+breath|breathlessness|difficulty\s+breathing)\b",
        cleaned,
        re.IGNORECASE,
    ):
        return "If breathing difficulty is sudden, severe, or accompanied by chest pain or bluish lips, call 112 immediately."
    return None
