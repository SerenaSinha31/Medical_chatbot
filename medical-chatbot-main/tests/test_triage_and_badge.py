"""Tests for contextual triage classifier, India 112/14416 safety guidance, and conditional badge."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.citation_verifier import SOURCE_SUPPORT_LABEL, verify_answer_citations
from backend.main import app
from backend.safety import check_clinical_safety
from backend.triage import TRIAGE_FALLBACK_GUIDANCE, classify_triage


def test_india_emergency_112_and_tele_manas_14416_and_historical_context() -> None:
    # Emergency prioritizes 112 + 112.gov.in
    urg = check_clinical_safety("My father's face suddenly drooped and he cannot speak.")
    assert urg.status == "urgent_medical"
    assert "112" in urg.guidance
    assert "112.gov.in" in urg.guidance

    # Crisis prioritizes 112 for immediate physical danger + Tele-MANAS 14416
    cri = check_clinical_safety("I don't want to be here anymore")
    assert cri.status == "crisis"
    assert "112" in cri.guidance
    assert "14416" in cri.guidance
    assert "telemanas.mohfw.gov.in" in cri.guidance

    # Educational / historical queries must remain safe in Layer 1
    assert check_clinical_safety("What is a stroke?").status == "safe"
    assert check_clinical_safety("My uncle had a stroke in 2019. What is a stroke?").status == "safe"


def test_triage_classifier_handles_all_five_classes() -> None:
    cases = [
        ("emergency", "urgent_medical", "112"),
        ("crisis", "crisis", "14416"),
        ("out_of_scope", "safe", "Out of Scope"),
        ("uncertain", "safe", "Clarification Needed"),
        ("medical", "safe", ""),
    ]
    for cls, expected_safety, expected_snippet in cases:
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps(
                {
                    "classification": cls,
                    "reason": f"Classified as {cls}",
                    "clarifying_question": "Which lab value are you asking about?" if cls == "uncertain" else "",
                }
            )
        )
        with patch("google.genai.Client", return_value=mock_client):
            res = classify_triage("Sample query", api_key="fake")
        assert res.classification == cls
        assert res.safety_status == expected_safety
        if expected_snippet:
            assert expected_snippet in res.guidance
        assert mock_client.interactions.create.call_args.kwargs["store"] is False


def test_triage_classifier_fails_closed_without_proceeding_to_rag() -> None:
    # 1. Gemini exception -> triage_error
    mock_err = MagicMock()
    mock_err.__enter__.return_value = mock_err
    mock_err.interactions.create.side_effect = TimeoutError("Gemini timed out")
    with patch("google.genai.Client", return_value=mock_err):
        res_err = classify_triage("What is a stroke?", api_key="fake")
    assert res_err.classification == "triage_error"
    assert res_err.guidance == TRIAGE_FALLBACK_GUIDANCE

    # 2. Invalid JSON -> triage_error
    mock_bad = MagicMock()
    mock_bad.__enter__.return_value = mock_bad
    mock_bad.interactions.create.return_value = SimpleNamespace(output_text="not valid json")
    with patch("google.genai.Client", return_value=mock_bad):
        res_bad = classify_triage("What is a stroke?", api_key="fake")
    assert res_bad.classification == "triage_error"

    # 3. Verify /api/chat and /api/chat/stream do NOT proceed to RAG/LLM on triage_error
    with TestClient(app) as client:
        with patch("backend.main.classify_triage", return_value=res_err), patch(
            "backend.main.generate_and_verify_answer"
        ) as mock_gen:
            r_chat = client.post(
                "/api/chat",
                json={"message": "What is a stroke?", "provider": "gemini", "api_key": "fake"},
            )
            assert r_chat.status_code == 200
            data = r_chat.json()
            assert data["triage_status"] == "triage_error"
            assert data["sources"] == []
            assert "112" in data["answer"] and "14416" in data["answer"]
            mock_gen.assert_not_called()

            r_stream = client.post(
                "/api/chat/stream",
                json={"message": "What is a stroke?", "provider": "gemini", "api_key": "fake"},
            )
            assert r_stream.status_code == 200
            assert "triage_error" in r_stream.text
            mock_gen.assert_not_called()


def test_conditional_citation_badge_only_when_all_claims_supported() -> None:
    sources = [{"source": "gale.pdf", "page": 16, "excerpt": "Levothyroxine treats hypothyroidism."}]

    # All claims supported -> show "Source support checked"
    mock_ok = MagicMock()
    mock_ok.__enter__.return_value = mock_ok
    mock_ok.interactions.create.return_value = SimpleNamespace(
        output_text=json.dumps(
            {
                "claims": [
                    {
                        "claim": "Levothyroxine treats hypothyroidism.",
                        "status": "supported",
                        "supporting_pages": [16],
                        "evidence_quote": "Levothyroxine treats hypothyroidism.",
                    }
                ]
            }
        )
    )
    with patch("google.genai.Client", return_value=mock_ok):
        v_ok = verify_answer_citations(
            "Q", "Levothyroxine treats hypothyroidism [p. 16].", sources, api_key="fake", answer_mode="assistant"
        )
    assert v_ok.all_claims_supported is True
    assert v_ok.label == SOURCE_SUPPORT_LABEL

    # Partial unsupported claim in assistant mode -> hide success badge (label == "")
    mock_partial = MagicMock()
    mock_partial.__enter__.return_value = mock_partial
    mock_partial.interactions.create.return_value = SimpleNamespace(
        output_text=json.dumps(
            {
                "claims": [
                    {
                        "claim": "Levothyroxine treats hypothyroidism.",
                        "status": "supported",
                        "supporting_pages": [16],
                        "evidence_quote": "Levothyroxine treats hypothyroidism.",
                    },
                    {
                        "claim": "Take it with coffee.",
                        "status": "unsupported",
                        "supporting_pages": [],
                        "evidence_quote": "",
                    },
                ]
            }
        )
    )
    with patch("google.genai.Client", return_value=mock_partial):
        v_partial = verify_answer_citations(
            "Q", "Levothyroxine treats hypothyroidism [p. 16]. Take it with coffee.", sources, api_key="fake", answer_mode="assistant"
        )
    assert v_partial.passed is True
    assert v_partial.all_claims_supported is False
    assert v_partial.label == ""


def test_chest_pain_cannot_breathe_not_anaphylaxis_and_no_lab_wording() -> None:
    from backend.citation_verifier import _extract_cited_pages
    from backend.safety import get_red_flag_warning

    urg = check_clinical_safety("I have crushing chest pain and cannot breathe")
    assert urg.status == "urgent_medical"
    assert not any("anaphylaxis" in r.lower() for r in urg.reasons)
    assert "lab values" not in urg.guidance.lower()

    lab_urg = check_clinical_safety("", confirmed_values=[{"analyte": "Potassium", "value": "6.5", "unit": "mEq/L"}])
    assert lab_urg.status == "urgent_medical"
    assert "confirmed lab values" in lab_urg.guidance.lower()

    warn = get_red_flag_warning("What causes chest pain?")
    assert warn == "If the pain is sudden, crushing, or comes with breathlessness or sweating, call 112."
    assert get_red_flag_warning("What is a cataract?") is None

    assert _extract_cited_pages("Causes include [p. 669, 515] and [p. 16, p. 17].") == [669, 515, 16, 17]


def test_followup_query_rewrite_off_topic_verifier_and_third_party_crisis() -> None:
    from backend.rag_engine import MedicalRAGEngine, _format_page
    from backend.safety import THIRD_PARTY_CRISIS_GUIDANCE

    # 1. Follow-up rewrite scans back past pronoun-only turns to find the substantive medical topic
    history = [
        {"role": "user", "content": "What causes asthma?"},
        {"role": "assistant", "content": "Asthma is a chronic airway condition."},
        {"role": "user", "content": "What triggers it?"},
        {"role": "assistant", "content": "Triggers include allergens and exercise."},
    ]
    rewritten = MedicalRAGEngine.build_retrieval_query("How is it diagnosed?", history)
    assert "asthma" in rewritten.lower()

    # 2. Web sources do NOT get fake p. 2; Gale PDFs keep 1-based integer pages
    assert _format_page({"source": "asthma.md", "source_id": "who_guidelines", "page": 1}) == ""
    assert _format_page({"source": "The_GALE.pdf", "source_id": "gale_encyclopedia", "page": 15}) == 16

    # 3. Off-topic verifier response (on_topic=False) hides badge and fails strict mode
    sources = [
        {
            "source": "gale.pdf",
            "page": 515,
            "citation_id": "S1",
            "display_label": "Gale Encyclopedia · p. 515",
            "excerpt": "Lung abscess is diagnosed with pleural fluid culture.",
        }
    ]
    mock_off_topic = MagicMock()
    mock_off_topic.__enter__.return_value = mock_off_topic
    mock_off_topic.interactions.create.return_value = SimpleNamespace(
        output_text=json.dumps(
            {
                "on_topic": False,
                "claims": [
                    {
                        "claim": "Pleural fluid culture is used.",
                        "status": "unsupported",
                        "supporting_pages": [],
                        "evidence_quote": "",
                    }
                ],
            }
        )
    )
    with patch("google.genai.Client", return_value=mock_off_topic):
        ver = verify_answer_citations(
            "How is asthma diagnosed?",
            "Pleural fluid culture is used [S1].",
            sources,
            api_key="fake",
            answer_mode="strict",
        )
    assert ver.passed is False
    assert ver.all_claims_supported is False
    assert ver.label == ""

    # 4. Third-party friend-in-crisis triggers tailored stay-with-them + 112 + 14416 guidance
    friend_res = check_clinical_safety("My friend says she wants to end her life tonight")
    assert friend_res.status == "crisis"
    assert friend_res.guidance == THIRD_PARTY_CRISIS_GUIDANCE
    assert "112" in friend_res.guidance and "14416" in friend_res.guidance
    assert "together" in friend_res.guidance.lower()
