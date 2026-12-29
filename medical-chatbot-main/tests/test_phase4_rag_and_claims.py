"""Pytest suite for Phase 4: manifest lock, BM25, query rewrite, sufficiency, claim verifier, and SSE."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.citation_verifier import DECLINE_MESSAGE, generate_and_verify_answer  # noqa: E402
from backend.main import app  # noqa: E402
from backend.rag_engine import DB_FAISS_PATH, MedicalRAGEngine  # noqa: E402


def test_manifest_mismatch_refuses_to_start(tmp_path: Path) -> None:
    tmp_db = tmp_path / "db_faiss"
    shutil.copytree(DB_FAISS_PATH, tmp_db)

    bad_manifest = tmp_path / "index_manifest.json"
    bad_manifest.write_text(
        json.dumps({"embedding_model": "BAAI/bge-m3", "embedding_dim": 1024}),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="Embedding model mismatch"):
        MedicalRAGEngine(
            db_path=tmp_db,
            embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
            manifest_path=bad_manifest,
            enable_reranker=False,
        )


def test_bm25_and_query_rewrite_with_confirmed_labs() -> None:
    rewritten = MedicalRAGEngine.rewrite_query(
        "What does this mean?",
        chat_history=[{"role": "user", "content": "Tell me about thyroid tests"}],
        confirmed_report_values=[
            {"analyte": "TSH", "value": "8.5", "unit": "mIU/L", "flag": "high"},
            {"analyte": "Potassium", "value": "4.1", "unit": "mEq/L", "flag": "normal"},
        ],
    )
    assert "thyroid" in rewritten.lower()
    assert "TSH" in rewritten

    engine = MedicalRAGEngine(enable_reranker=False)
    hits = engine.retrieve("calcium channel blockers", k=3, mode="keyword")
    assert len(hits) == 3
    assert all(h["retrieval_method"] == "keyword" for h in hits)


def test_evidence_sufficiency_abstains_on_weak_scores() -> None:
    weak = [{"score": 0.05, "retrieval_method": "hybrid_rerank"}]
    res = MedicalRAGEngine.check_evidence_sufficiency(weak, mode="hybrid_rerank", min_score=0.20)
    assert res["sufficient"] is False

    strong = [{"score": 0.72, "retrieval_method": "hybrid_rerank"}]
    res_ok = MedicalRAGEngine.check_evidence_sufficiency(strong, mode="hybrid_rerank", min_score=0.20)
    assert res_ok["sufficient"] is True


def test_claim_verifier_passes_retries_and_declines_without_silent_redaction() -> None:
    sources = [
        {"source": "gale.pdf", "page": 16, "excerpt": "Calcium channel blockers slow calcium movement into heart cells."}
    ]

    # Case 1: Passes immediately -> "Claims checked against sources"
    mock_client_pass = MagicMock()
    mock_client_pass.__enter__.return_value = mock_client_pass
    mock_client_pass.interactions.create.side_effect = [
        SimpleNamespace(output_text="Calcium channel blockers slow calcium entry [p. 16]."),
        SimpleNamespace(
            output_text=json.dumps(
                {
                    "claims": [
                        {
                            "claim": "Calcium channel blockers slow calcium entry",
                            "status": "supported",
                            "supporting_pages": [16],
                            "evidence_quote": "slow calcium movement",
                        }
                    ]
                }
            )
        ),
    ]
    with patch("google.genai.Client", return_value=mock_client_pass):
        ans, verdict = generate_and_verify_answer(
            "What do calcium channel blockers do?",
            "prompt",
            sources,
            api_key="fake",
            answer_mode="strict",
        )
    assert verdict.passed is True and verdict.retried is False and verdict.declined is False
    assert verdict.all_claims_supported is True
    assert verdict.label == "Source support checked"
    assert "slow calcium entry" in ans
    for call in mock_client_pass.interactions.create.call_args_list:
        assert call.kwargs["store"] is False

    # Case 2: Fails first, fails retry -> explicit decline (no silent redaction)
    mock_client_fail = MagicMock()
    mock_client_fail.__enter__.return_value = mock_client_fail
    bad_audit = SimpleNamespace(
        output_text=json.dumps(
            {
                "claims": [
                    {
                        "claim": "Unsupported claim",
                        "status": "unsupported",
                        "supporting_pages": [],
                        "evidence_quote": "",
                    }
                ]
            }
        )
    )
    mock_client_fail.interactions.create.side_effect = [
        SimpleNamespace(output_text="Unsupported claim [p. 999]."),
        bad_audit,
        SimpleNamespace(output_text="Still unsupported [p. 999]."),
        bad_audit,
    ]
    with patch("google.genai.Client", return_value=mock_client_fail):
        ans2, verdict2 = generate_and_verify_answer(
            "Question",
            "prompt",
            sources,
            api_key="fake",
            answer_mode="strict",
        )
    assert verdict2.retried is True and verdict2.declined is True and verdict2.passed is False
    assert ans2 == DECLINE_MESSAGE


def test_chat_stream_delivers_cited_response_only_after_claim_check() -> None:
    from backend.citation_verifier import VerificationResult
    from backend.triage import TriageResult

    with TestClient(app) as client:
        ver = VerificationResult(
            checked=True,
            passed=True,
            all_claims_supported=True,
            label="Source support checked",
        )
        with patch(
            "backend.main.classify_triage",
            return_value=TriageResult(classification="medical", reason="Educational query"),
        ), patch(
            "backend.main.generate_and_verify_answer",
            return_value=("Calcium channel blockers slow calcium [p. 16].", ver),
        ):
            r = client.post(
                "/api/chat/stream",
                json={
                    "message": "What are calcium channel blockers?",
                    "provider": "gemini",
                    "api_key": "fake",
                    "retrieval_mode": "hybrid",
                    "answer_mode": "strict",
                    "verify_citations": True,
                },
            )
    assert r.status_code == 200
    body = r.text
    assert "event: sources" in body
    assert "event: verification" in body
    assert "Source support checked" in body
    assert body.index("event: verification") < body.index("event: token") < body.index("event: done")


def test_verifier_recovers_truncated_and_malformed_json() -> None:
    from backend.citation_verifier import _parse_verifier_json, verify_answer_citations

    truncated = (
        '{"claims": ['
        '{"claim": "Hypothyroidism is treated with levothyroxine.", "status": "supported", '
        '"supporting_pages": [16], "evidence_quote": "levothyroxine replaces thyroid hormone"}, '
        '{"claim": "Dosage depends on TSH", "status": "supported"'
    )
    parsed = _parse_verifier_json(truncated)
    assert len(parsed["claims"]) == 1
    assert parsed["claims"][0]["claim"] == "Hypothyroidism is treated with levothyroxine."

    sources = [{"source": "gale.pdf", "page": 16, "excerpt": "Levothyroxine replaces thyroid hormone."}]
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text='{"claims": [{"claim": "Broken json without closing'
    )

    with patch("google.genai.Client", return_value=mock_client):
        ver_strict = verify_answer_citations(
            "Question",
            "Levothyroxine replaces thyroid hormone [p. 16].",
            sources,
            api_key="fake",
            answer_mode="strict",
        )
        ver_assistant = verify_answer_citations(
            "Question",
            "Levothyroxine replaces thyroid hormone [p. 16].",
            sources,
            api_key="fake",
            answer_mode="assistant",
        )

    assert ver_strict.passed is False
    assert ver_strict.all_claims_supported is False
    assert ver_strict.label == ""
    assert ver_assistant.passed is True
    assert ver_assistant.all_claims_supported is False
    assert ver_assistant.label == ""
