"""Privacy-conscious logging, performance monitoring, and user feedback tracking."""

from __future__ import annotations

import json
import logging
import os
import statistics
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_FEEDBACK_FILE = _LOG_DIR / "feedback.jsonl"

_ALLOWED_LOG_FIELDS = frozenset({
    "request_id",
    "endpoint",
    "retrieval_mode",
    "answer_mode",
    "safety_status",
    "source_count",
    "retrieval_ms",
    "latency_ms",
    "claim_check_passed",
    "claim_check_retried",
    "claim_check_declined",
    "rating",
    "reason",
    "status_code",
})

_privacy_logger = logging.getLogger("medibot.privacy_safe")
if not _privacy_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _privacy_logger.addHandler(_handler)
    _privacy_logger.setLevel(logging.INFO)
    _privacy_logger.propagate = False


def log_privacy_safe_event(event: str, **fields: Any) -> dict[str, Any]:
    """Emit a structured JSON log record containing only non-PII allowlisted fields."""
    payload: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": str(event),
    }
    for key, value in fields.items():
        if key in _ALLOWED_LOG_FIELDS and value is not None:
            payload[key] = value
    _privacy_logger.info(json.dumps(payload, ensure_ascii=True))
    return payload


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    idx = (len(sorted_values) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = idx - lo
    val = sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac
    return round(val, 2)


class PerformanceMonitor:
    """Thread-safe rolling metrics and anonymized feedback store."""

    def __init__(
        self,
        feedback_path: Path | None = None,
        max_samples: int = 500,
    ) -> None:
        self._lock = threading.Lock()
        self._feedback_path = feedback_path or _FEEDBACK_FILE
        self._started_at = time.time()

        self.total_requests = 0
        self.safety_crisis_count = 0
        self.safety_urgent_count = 0
        self.claim_check_passed = 0
        self.claim_check_retried = 0
        self.claim_check_declined = 0
        self.feedback_up = 0
        self.feedback_down = 0
        self.feedback_reasons: dict[str, int] = {}

        self._retrieval_ms: deque[float] = deque(maxlen=max_samples)
        self._latency_ms: deque[float] = deque(maxlen=max_samples)

        self._load_existing_feedback()

    def _load_existing_feedback(self) -> None:
        if not self._feedback_path.exists():
            return
        try:
            with self._feedback_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    rating = rec.get("rating")
                    if rating == "up":
                        self.feedback_up += 1
                    elif rating == "down":
                        self.feedback_down += 1
                    reason = rec.get("reason")
                    if reason:
                        self.feedback_reasons[reason] = self.feedback_reasons.get(reason, 0) + 1
        except Exception:
            pass

    def record_chat(
        self,
        *,
        safety_status: str = "safe",
        retrieval_ms: int = 0,
        latency_ms: int = 0,
        claim_checked: bool = False,
        claim_passed: bool = False,
        claim_retried: bool = False,
        claim_declined: bool = False,
    ) -> None:
        """Record metrics for a completed chat request."""
        with self._lock:
            self.total_requests += 1
            if safety_status == "crisis":
                self.safety_crisis_count += 1
            elif safety_status == "urgent":
                self.safety_urgent_count += 1

            if retrieval_ms > 0:
                self._retrieval_ms.append(float(retrieval_ms))
            if latency_ms > 0:
                self._latency_ms.append(float(latency_ms))

            if claim_checked:
                if claim_passed:
                    self.claim_check_passed += 1
                if claim_retried:
                    self.claim_check_retried += 1
                if claim_declined:
                    self.claim_check_declined += 1

    def record_feedback(
        self,
        *,
        message_id: str,
        rating: str,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Persist anonymized user feedback to JSONL and update counters."""
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "message_id": message_id[:64],
            "rating": rating,
            "reason": reason,
        }
        with self._lock:
            if rating == "up":
                self.feedback_up += 1
            elif rating == "down":
                self.feedback_down += 1
            if reason:
                self.feedback_reasons[reason] = self.feedback_reasons.get(reason, 0) + 1

            os.makedirs(self._feedback_path.parent, exist_ok=True)
            with self._feedback_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=True) + "\n")

        log_privacy_safe_event("user_feedback", rating=rating, reason=reason)
        return record

    def snapshot(self, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return aggregated metrics and source version tracking metadata."""
        with self._lock:
            ret_sorted = sorted(self._retrieval_ms)
            lat_sorted = sorted(self._latency_ms)
            return {
                "uptime_seconds": round(time.time() - self._started_at, 1),
                "total_requests": self.total_requests,
                "safety": {
                    "crisis_count": self.safety_crisis_count,
                    "urgent_count": self.safety_urgent_count,
                },
                "claim_verification": {
                    "passed": self.claim_check_passed,
                    "retried": self.claim_check_retried,
                    "declined": self.claim_check_declined,
                },
                "latency_ms": {
                    "retrieval_mean": round(statistics.mean(ret_sorted), 2) if ret_sorted else 0.0,
                    "retrieval_p50": _percentile(ret_sorted, 50),
                    "retrieval_p95": _percentile(ret_sorted, 95),
                    "end_to_end_mean": round(statistics.mean(lat_sorted), 2) if lat_sorted else 0.0,
                    "end_to_end_p50": _percentile(lat_sorted, 50),
                    "end_to_end_p95": _percentile(lat_sorted, 95),
                },
                "feedback": {
                    "up": self.feedback_up,
                    "down": self.feedback_down,
                    "reasons": dict(self.feedback_reasons),
                },
                "source_versions": (manifest or {}).get("sources", []),
                "index_manifest": {
                    "embedding_model": (manifest or {}).get("embedding_model"),
                    "total_chunks": (manifest or {}).get("total_chunks"),
                    "built_at": (manifest or {}).get("built_at"),
                },
            }
