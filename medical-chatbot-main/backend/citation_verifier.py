"""Claim-level citation verifier using a second Gemini call (store=False, no silent redaction)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from backend.config import get_default_gemini_model
from backend.llm_service import generate_gemini

_CITATION_BRACKET_RE = re.compile(r"\[p\.?\s*\d+(?:\s*,\s*(?:p\.?\s*)?\d+)*\]", re.IGNORECASE)
_SOURCE_TAG_BRACKET_RE = re.compile(r"\[S\d+(?:\s*,\s*S?\d+)*\]", re.IGNORECASE)

_VERIFIER_PROMPT = """You are a strict medical citation auditor.
Inspect the Candidate Answer against the Reference Passages and Question below.
Check BOTH:
1. Each distinct factual medical claim in the Candidate Answer is supported by the Reference Passages.
2. The Reference Passages and Candidate Answer actually address the specific medical condition or health topic asked in Question (set "on_topic" to false if the retrieved passages describe a different disease or condition than what was asked).

Return ONLY valid JSON matching this schema:
{
  "on_topic": true,
  "claims": [
    {
      "claim": "Short statement of the factual claim",
      "status": "supported | unsupported | contradicted",
      "supporting_pages": [16],
      "evidence_quote": "Short verbatim phrase from the passage if supported, else empty string"
    }
  ]
}

Rules:
- Audit at most the 10 most important factual medical claims.
- Keep evidence_quote concise (<= 120 characters) and escape any internal quotes.
- Return strictly valid JSON only (no markdown fences, no trailing commas).
- Ignore standard emergency-care disclaimers (such as advising to call 112 for sudden/severe symptoms); audit only factual medical claims.
- Set "on_topic" to false and mark off-topic claims as "unsupported" if the retrieved passages are about a different condition than the Question.
- Mark "contradicted" if the claim conflicts with the Reference Passages.
- Mark "unsupported" if the claim is not backed by the Reference Passages.
- Mark "supported" only when the Reference Passages clearly back the claim.
"""

SOURCE_SUPPORT_LABEL = "Source support checked"

DECLINE_MESSAGE = (
    "My current indexed medical reference sources do not contain enough specific, on-topic "
    "information to answer this question reliably. Please rephrase your question, upload a "
    "clearer report, or consult a qualified healthcare professional."
)


@dataclass
class ClaimVerdict:
    claim: str
    status: str
    supporting_pages: list[int] = field(default_factory=list)
    evidence_quote: str = ""


@dataclass
class VerificationResult:
    checked: bool
    passed: bool
    all_claims_supported: bool = False
    retried: bool = False
    declined: bool = False
    label: str = ""
    invalid_cited_pages: list[int] = field(default_factory=list)
    claims: list[ClaimVerdict] = field(default_factory=list)


def _extract_cited_pages(answer: str) -> list[int]:
    pages: list[int] = []
    for bracket in _CITATION_BRACKET_RE.findall(answer or ""):
        for num in re.findall(r"\d+", bracket):
            pages.append(int(num))
    return pages


def _extract_cited_sources(answer: str) -> list[int]:
    indices: list[int] = []
    for bracket in _SOURCE_TAG_BRACKET_RE.findall(answer or ""):
        for num in re.findall(r"\d+", bracket):
            indices.append(int(num))
    return indices


def _recover_partial_objects(raw_text: str, required_key: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    recovered: list[dict[str, Any]] = []
    idx = 0
    n = len(raw_text)
    while idx < n:
        brace_pos = raw_text.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(raw_text, brace_pos)
            if isinstance(obj, dict) and required_key in obj:
                recovered.append(obj)
                idx = end_idx
                continue
        except json.JSONDecodeError:
            pass
        idx = brace_pos + 1
    return recovered


def _parse_verifier_json(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)

    for candidate in (cleaned, re.sub(r",\s*([}\]])", r"\1", cleaned)):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    recovered = _recover_partial_objects(raw_text or "", "claim")
    if recovered:
        return {"claims": recovered, "_partial": True}
    return {"claims": [], "_parse_failed": True}


def verify_answer_citations(
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
    api_key: str,
    model: str | None = None,
    answer_mode: str = "strict",
) -> VerificationResult:
    """Verify inline [p. N] citations and atomic claims via a second Gemini call (store=False)."""
    from google import genai

    valid_pages = {s["page"] for s in sources if isinstance(s.get("page"), int)}
    cited_pages = _extract_cited_pages(answer)
    invalid_pages = sorted({p for p in cited_pages if p not in valid_pages})

    valid_source_indices = set(range(1, len(sources) + 1))
    cited_source_indices = _extract_cited_sources(answer)
    invalid_sources = sorted({i for i in cited_source_indices if i not in valid_source_indices})

    passages_text = "\n\n".join(
        f"[{s.get('citation_id') or f'S{idx}'} | {s.get('display_label') or s['source']}]\n{s['excerpt']}"
        for idx, s in enumerate(sources, start=1)
    )
    audit_input = (
        f"{_VERIFIER_PROMPT}\n\n"
        f"Question: {question}\n\n"
        f"Reference Passages:\n{passages_text}\n\n"
        f"Candidate Answer:\n{answer}"
    )

    resolved_model = model or get_default_gemini_model()
    with genai.Client(api_key=api_key) as client:
        interaction = client.interactions.create(
            model=resolved_model,
            input=audit_input,
            generation_config={"max_output_tokens": 4096},
            store=False,
            stream=False,
        )
        raw_output = getattr(interaction, "output_text", None) or ""

    parsed = _parse_verifier_json(raw_output)
    parse_failed = bool(parsed.get("_parse_failed"))
    on_topic_raw = parsed.get("on_topic", True)
    on_topic = True if on_topic_raw is None else bool(on_topic_raw)
    claims: list[ClaimVerdict] = []
    for item in parsed.get("claims", [])[:25]:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", "unsupported")).strip().lower()
        if status not in {"supported", "unsupported", "contradicted"}:
            status = "unsupported"
        pages = [int(p) for p in item.get("supporting_pages", []) if isinstance(p, (int, float))]
        claims.append(
            ClaimVerdict(
                claim=str(item.get("claim", "")).strip(),
                status=status,
                supporting_pages=pages,
                evidence_quote=str(item.get("evidence_quote", "")).strip(),
            )
        )

    has_contradicted = any(c.status == "contradicted" for c in claims)

    if parse_failed:
        if answer_mode == "strict":
            return VerificationResult(
                checked=True,
                passed=False,
                all_claims_supported=False,
                label="",
                invalid_cited_pages=invalid_pages,
                claims=claims,
            )
        passed = not invalid_pages and not invalid_sources
        return VerificationResult(
            checked=True,
            passed=passed,
            all_claims_supported=False,
            label="",
            invalid_cited_pages=invalid_pages,
            claims=claims,
        )

    all_claims_supported = (
        on_topic
        and not invalid_pages
        and not invalid_sources
        and len(claims) > 0
        and all(c.status == "supported" for c in claims)
    )

    if answer_mode == "strict":
        passed = all_claims_supported
    else:
        # In assistant mode, allow generation if on-topic with no invalid citations or contradictions,
        # but only show the success badge when all claims are supported.
        passed = on_topic and not invalid_pages and not invalid_sources and not has_contradicted

    return VerificationResult(
        checked=True,
        passed=passed,
        all_claims_supported=all_claims_supported,
        label=SOURCE_SUPPORT_LABEL if all_claims_supported else "",
        invalid_cited_pages=invalid_pages,
        claims=claims,
    )


def generate_and_verify_answer(
    question: str,
    prompt: str,
    sources: list[dict[str, Any]],
    api_key: str,
    model: str | None = None,
    answer_mode: str = "assistant",
    attachments: list[dict[str, str]] | None = None,
) -> tuple[str, VerificationResult]:
    """Generate answer (store=False), run claim-level check (store=False), retry once, or decline."""
    draft = str(
        generate_gemini(
            prompt=prompt,
            api_key=api_key,
            model=model,
            stream=False,
            answer_mode=answer_mode,
            attachments=attachments,
        )
    ).strip()

    verdict = verify_answer_citations(
        question=question,
        answer=draft,
        sources=sources,
        api_key=api_key,
        model=model,
        answer_mode=answer_mode,
    )
    if verdict.passed:
        return draft, verdict

    # Retry once with stricter grounding feedback (no silent sentence deletion)
    retry_prompt = (
        f"{prompt}\n\n"
        "IMPORTANT CORRECTION: Your previous draft contained unverified claims or invalid [p. N] citations "
        f"(invalid pages: {verdict.invalid_cited_pages}). Regenerate carefully: ONLY cite page numbers that "
        "appear in the Reference Context above, and state clearly if something is not covered."
    )
    retry_draft = str(
        generate_gemini(
            prompt=retry_prompt,
            api_key=api_key,
            model=model,
            stream=False,
            answer_mode=answer_mode,
            attachments=attachments,
        )
    ).strip()

    retry_verdict = verify_answer_citations(
        question=question,
        answer=retry_draft,
        sources=sources,
        api_key=api_key,
        model=model,
        answer_mode=answer_mode,
    )
    retry_verdict.retried = True
    if retry_verdict.passed:
        return retry_draft, retry_verdict

    retry_verdict.declined = True
    retry_verdict.all_claims_supported = False
    retry_verdict.label = "Declined — insufficient source support"
    return DECLINE_MESSAGE, retry_verdict
