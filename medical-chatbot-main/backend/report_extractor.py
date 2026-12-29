"""Two-step multimodal lab/report extractor with store=False and ephemeral TTL storage."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from typing import Any

from backend.config import get_default_gemini_model

_EXTRACTION_PROMPT = (
    "Extract all measurable lab test results, vital signs, or medication entries from this medical document or image.\n"
    "Return ONLY valid JSON matching this exact schema:\n"
    "{\n"
    '  "summary": "Brief 1-sentence description of the document type",\n'
    '  "values": [\n'
    "    {\n"
    '      "analyte": "Test or measurement name",\n'
    '      "value": "Exact numeric or text value as printed",\n'
    '      "unit": "Exact unit as printed (or empty string if unitless)",\n'
    '      "reference_range": "Printed reference range if shown, else empty string",\n'
    '      "flag": "normal | high | low | critical | unknown",\n'
    '      "notes": "Any brief qualifier if printed, else empty string"\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "Preserve exact decimals and units without guessing or rounding."
)

_ALLOWED_FLAGS = {"normal", "high", "low", "critical", "unknown"}


class ReportStore:
    """Thread-safe ephemeral in-memory store for extracted report summaries (auto-expiring)."""

    def __init__(self, ttl_seconds: int = 1800) -> None:
        self._ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}

    def _prune_expired(self) -> None:
        now = time.time()
        expired = [k for k, v in self._items.items() if now - v["created_at"] > self._ttl_seconds]
        for key in expired:
            self._items.pop(key, None)

    def save(self, filename: str, summary: str, values: list[dict[str, Any]]) -> str:
        report_id = f"rep_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._prune_expired()
            self._items[report_id] = {
                "report_id": report_id,
                "filename": filename,
                "summary": summary,
                "values": values,
                "created_at": time.time(),
            }
        return report_id

    def get(self, report_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._prune_expired()
            return self._items.get(report_id)

    def delete(self, report_id: str) -> bool:
        with self._lock:
            self._prune_expired()
            return self._items.pop(report_id, None) is not None


def _parse_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)

    for candidate in (cleaned, re.sub(r",\s*([}\]])", r"\1", cleaned)):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    recovered: list[dict[str, Any]] = []
    idx = 0
    src = raw_text or ""
    while idx < len(src):
        pos = src.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(src, pos)
            if isinstance(obj, dict) and "analyte" in obj:
                recovered.append(obj)
                idx = end_idx
                continue
        except json.JSONDecodeError:
            pass
        idx = pos + 1

    if recovered:
        return {"summary": "Uploaded medical report (partial extraction)", "values": recovered}
    raise ValueError("Extractor did not return valid JSON.")


def _normalize_rows(raw_values: Any) -> list[dict[str, str]]:
    if not isinstance(raw_values, list):
        return []
    rows: list[dict[str, str]] = []
    for item in raw_values[:60]:
        if not isinstance(item, dict):
            continue
        analyte = str(item.get("analyte", "")).strip()
        value = str(item.get("value", "")).strip()
        if not analyte:
            continue
        flag = str(item.get("flag", "unknown")).strip().lower()
        if flag not in _ALLOWED_FLAGS:
            flag = "unknown"
        rows.append(
            {
                "analyte": analyte,
                "value": value,
                "unit": str(item.get("unit", "")).strip(),
                "reference_range": str(item.get("reference_range", "")).strip(),
                "flag": flag,
                "notes": str(item.get("notes", "")).strip(),
            }
        )
    return rows


def extract_report_values(
    attachment: dict[str, str],
    api_key: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Extract structured lab/report rows via Gemini Interactions API with store=False."""
    from google import genai

    resolved_model = model or get_default_gemini_model()
    mime_type = attachment["mime_type"]
    block_type = "document" if mime_type == "application/pdf" else "image"

    input_blocks = [
        {"type": block_type, "mime_type": mime_type, "data": attachment["data"]},
        {"type": "text", "text": _EXTRACTION_PROMPT},
    ]

    with genai.Client(api_key=api_key) as client:
        interaction = client.interactions.create(
            model=resolved_model,
            input=input_blocks,
            generation_config={"max_output_tokens": 4096},
            store=False,
            stream=False,
        )
        raw_output = getattr(interaction, "output_text", None) or ""

    parsed = _parse_json_payload(raw_output)
    summary = str(parsed.get("summary", "")).strip() or "Uploaded medical report"
    values = _normalize_rows(parsed.get("values"))
    return {"summary": summary, "values": values}
