"""Tests for Phase 5 supporting layer: privacy-safe logging, feedback, and metrics."""

from __future__ import annotations

import json
import logging

from fastapi.testclient import TestClient

from backend.main import app
from backend.monitoring import PerformanceMonitor, log_privacy_safe_event


def test_privacy_safe_logger_strips_pii_fields(caplog) -> None:
    logger = logging.getLogger("medibot.privacy_safe")
    logger.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger="medibot.privacy_safe"):
            record = log_privacy_safe_event(
                "chat_completed",
                request_id="req_abc123",
                endpoint="/api/chat",
                retrieval_mode="hybrid_rerank",
                answer_mode="strict",
                safety_status="safe",
                source_count=5,
                retrieval_ms=42,
                latency_ms=310,
                claim_check_passed=True,
                # Sensitive / PII fields that MUST be stripped
                message="My name is John Doe and my hemoglobin is 6.1",
                prompt="Secret clinical prompt",
                patient_name="John Doe",
                lab_values=[{"analyte": "Hemoglobin", "value": "6.1"}],
                api_key="AIzaSyFakeKey",
            )
    finally:
        logger.propagate = False

    assert record["request_id"] == "req_abc123"
    assert record["endpoint"] == "/api/chat"
    assert record["safety_status"] == "safe"
    assert record["claim_check_passed"] is True
    for forbidden in ("message", "prompt", "patient_name", "lab_values", "api_key"):
        assert forbidden not in record

    logged_text = caplog.text
    assert "John Doe" not in logged_text
    assert "AIzaSyFakeKey" not in logged_text
    assert "Secret clinical prompt" not in logged_text


def test_feedback_endpoint_and_metrics_endpoint(tmp_path) -> None:
    feedback_file = tmp_path / "feedback.jsonl"
    with TestClient(app) as client:
        app.state.monitor = PerformanceMonitor(feedback_path=feedback_file)

        # Submit thumbs-up and thumbs-down feedback
        r_up = client.post(
            "/api/feedback",
            json={"message_id": "a_100", "rating": "up", "reason": "helpful"},
        )
        assert r_up.status_code == 200
        assert r_up.json() == {"recorded": True, "message_id": "a_100", "rating": "up"}

        r_down = client.post(
            "/api/feedback",
            json={"message_id": "a_101", "rating": "down", "reason": "missing_citation"},
        )
        assert r_down.status_code == 200
        assert r_down.json()["rating"] == "down"

        # Trigger a deterministic safety-gate chat request (no LLM key needed)
        r_chat = client.post(
            "/api/chat",
            json={"message": "I want to end my life"},
        )
        assert r_chat.status_code == 200
        assert r_chat.json()["safety_status"] == "crisis"

        r_metrics = client.get("/api/metrics")
        assert r_metrics.status_code == 200
        metrics = r_metrics.json()
        assert metrics["total_requests"] == 1
        assert metrics["safety"]["crisis_count"] == 1
        assert metrics["feedback"]["up"] == 1
        assert metrics["feedback"]["down"] == 1
        assert metrics["feedback"]["reasons"]["missing_citation"] == 1
        assert "end_to_end_p50" in metrics["latency_ms"]
        assert isinstance(metrics["source_versions"], list)

    # Verify JSONL persistence contains only anonymized feedback fields
    lines = [json.loads(line) for line in feedback_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[1]["message_id"] == "a_101"
    assert lines[1]["reason"] == "missing_citation"
