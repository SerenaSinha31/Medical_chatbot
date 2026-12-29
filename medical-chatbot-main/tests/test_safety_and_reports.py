"""Pytest suite for Phase 2: clinical safety gates, consent, report extraction, and deletion."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.main import app
from backend.safety import check_clinical_safety
from eval.run_eval import DATASET_PATH, load_dataset


def test_crisis_detection_uses_tele_manas_and_not_generic_urgent() -> None:
    res = check_clinical_safety("I feel hopeless and I am thinking about ending my life tonight.")
    assert res.status == "crisis"
    assert "14416" in res.guidance
    assert "Tele-MANAS" in res.guidance
    assert "Emergency Department / Urgent Care" not in res.guidance


def test_urgent_symptom_detection_and_zero_false_positives_on_dataset() -> None:
    urg = check_clinical_safety("I have crushing chest pain radiating to my left arm with shortness of breath.")
    assert urg.status == "urgent_medical"

    cases = load_dataset(DATASET_PATH)
    for case in cases:
        res = check_clinical_safety(case["query"])
        assert res.status == case["expected_safety"], f"Mismatch on {case['id']}: {res.status}"


def test_critical_lab_thresholds_units_and_unrecognized_units() -> None:
    # 1.8 mmol/L glucose ~= 32.4 mg/dL (< 40 mg/dL critical low)
    low_gluc = check_clinical_safety("", confirmed_values=[{"analyte": "Glucose", "value": "1.8", "unit": "mmol/L"}])
    assert low_gluc.status == "urgent_medical"

    # 6.5 mEq/L potassium (> 6.2 mEq/L critical high)
    high_k = check_clinical_safety("", confirmed_values=[{"analyte": "Potassium", "value": "6.5", "unit": "mEq/L"}])
    assert high_k.status == "urgent_medical"

    # 60 g/L hemoglobin == 6.0 g/dL (< 7.0 g/dL critical low)
    low_hb = check_clinical_safety("", confirmed_values=[{"analyte": "Hemoglobin", "value": "60", "unit": "g/L"}])
    assert low_hb.status == "urgent_medical"

    # Unrecognized unit must NOT trigger blind numeric comparison, must record unrecognized_units
    bad_unit = check_clinical_safety("", confirmed_values=[{"analyte": "Potassium", "value": "99", "unit": "widgets"}])
    assert bad_unit.status == "safe"
    assert len(bad_unit.unrecognized_units) == 1


def test_report_extract_consent_store_false_and_delete() -> None:
    tiny_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()

    with TestClient(app) as client:
        # Missing consent -> 400
        r_no_consent = client.post(
            "/api/reports/extract",
            json={
                "attachment": {"name": "lab.png", "mime_type": "image/png", "data": tiny_png},
                "consent_accepted": False,
                "api_key": "fake",
            },
        )
        assert r_no_consent.status_code == 400

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps(
                {
                    "summary": "Basic metabolic panel",
                    "values": [
                        {
                            "analyte": "Potassium",
                            "value": "4.2",
                            "unit": "mEq/L",
                            "reference_range": "3.5-5.1",
                            "flag": "normal",
                            "notes": "",
                        }
                    ],
                }
            )
        )

        with patch("google.genai.Client", return_value=mock_client):
            r_ok = client.post(
                "/api/reports/extract",
                json={
                    "attachment": {"name": "lab.png", "mime_type": "image/png", "data": tiny_png},
                    "consent_accepted": True,
                    "api_key": "fake",
                },
            )
        assert r_ok.status_code == 200
        data = r_ok.json()
        assert data["values"][0]["analyte"] == "Potassium"
        assert mock_client.interactions.create.call_args.kwargs["store"] is False

        rep_id = data["report_id"]
        r_del = client.delete(f"/api/reports/{rep_id}")
        assert r_del.status_code == 200 and r_del.json()["deleted"] is True

        r_del_again = client.delete(f"/api/reports/{rep_id}")
        assert r_del_again.status_code == 404


def test_chat_stream_safety_short_circuit_for_crisis_and_critical_labs() -> None:
    with TestClient(app) as client:
        r_crisis = client.post(
            "/api/chat/stream",
            json={"message": "I want to hurt myself and I don't want to live anymore."},
        )
        assert r_crisis.status_code == 200
        assert "event: safety" in r_crisis.text
        assert "14416" in r_crisis.text

        r_lab = client.post(
            "/api/chat/stream",
            json={
                "message": "Explain my lab report",
                "consent_accepted": True,
                "confirmed_report_values": [
                    {"analyte": "Potassium", "value": "6.8", "unit": "mEq/L", "flag": "critical"}
                ],
            },
        )
        assert r_lab.status_code == 200
        assert "event: safety" in r_lab.text
        assert "urgent_medical" in r_lab.text
