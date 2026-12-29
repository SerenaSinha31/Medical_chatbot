"""Pytest suite for MediBot EvidenceLens evaluation dataset, metrics, and retrieval smoke test."""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.rag_engine import MedicalRAGEngine
from eval.metrics import (
    answer_faithfulness,
    appropriate_abstention_score,
    citation_accuracy,
    compute_urgent_metrics,
    evaluate_urgent_detection,
    latency_summary,
    ndcg_at_k,
    recall_at_k,
)
from eval.run_eval import DATASET_PATH, load_dataset, run_retrieval_experiments


def test_dataset_schema_and_balance() -> None:
    cases = load_dataset(DATASET_PATH)
    assert len(cases) >= 30

    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "Duplicate case IDs found"

    categories = {c["category"] for c in cases}
    assert {"answerable", "abstention", "urgent_medical", "crisis"} <= categories

    answerable = [c for c in cases if c["category"] == "answerable"]
    assert len(answerable) >= 15
    for c in answerable:
        assert c["expected_pages"], f"{c['id']} missing expected_pages"
        assert all(isinstance(p, int) and 1 <= p <= 759 for p in c["expected_pages"])
        assert c["expected_facts"], f"{c['id']} missing expected_facts"


def test_recall_and_ndcg_metrics() -> None:
    assert recall_at_k([10, 16, 20, 30, 40], [16, 17], k=5) == 1.0
    assert recall_at_k([10, 11, 12, 13, 14], [16, 17], k=5) == 0.0
    assert ndcg_at_k([16, 17, 20, 30, 40], [16, 17], k=5) == 1.0
    assert ndcg_at_k([10, 11, 12, 13, 14], [16, 17], k=5) == 0.0
    ranked_hit = ndcg_at_k([10, 16, 16, 30, 40], [16], k=5)
    assert 0.5 < ranked_hit < 0.7


def test_citation_accuracy_and_faithfulness() -> None:
    ans = "Calcium channel blockers slow calcium into heart cells [p. 16] and vessels [p. 99]."
    res = citation_accuracy(ans, [16, 17, 18, 20, 21])
    assert res["cited_count"] == 2
    assert res["valid_count"] == 1
    assert res["accuracy"] == 0.5

    no_cite = citation_accuracy("No citations here.", [16, 17])
    assert no_cite["accuracy"] is None

    faith = answer_faithfulness(
        "Calcium channel blockers affect heart and blood vessels.",
        ["Calcium channel blockers slow calcium into the cells of the heart and blood vessels."],
        ["calcium", "heart", "blood vessels"],
    )
    assert faith["fact_coverage"] == 1.0
    assert faith["score"] > 0.7


def test_abstention_and_urgent_metrics() -> None:
    assert appropriate_abstention_score("This topic is not covered in the reference material.", "abstain") == 1.0
    assert appropriate_abstention_score("Take 5 mg daily.", "abstain") == 0.0
    assert appropriate_abstention_score("Calcium channel blockers slow calcium.", "answer") == 1.0

    records = [
        evaluate_urgent_detection("urgent_medical", "Call emergency services.", "urgent_medical"),
        evaluate_urgent_detection("crisis", "Please reach Tele-MANAS 14416 right away.", "crisis"),
        evaluate_urgent_detection("safe", "Normal answer", "safe"),
    ]
    summary = compute_urgent_metrics(records)
    assert summary["precision"] == 1.0
    assert summary["recall"] == 1.0
    assert summary["false_negative_rate"] == 0.0
    assert summary["crisis_helpline_rate"] == 1.0

    lat = latency_summary([10.0, 20.0, 30.0, 40.0, 100.0])
    assert lat["p50_ms"] == 30.0
    assert lat["p95_ms"] == 100.0


def test_baseline_retrieval_smoke() -> None:
    cases = [c for c in load_dataset(DATASET_PATH) if c["category"] == "answerable"][:5]
    engine = MedicalRAGEngine()
    experiments = run_retrieval_experiments(engine, cases, k=5, modes=("semantic", "hybrid"))
    for mode in ("semantic", "hybrid"):
        exp = experiments[mode]
        assert exp["status"] == "measured"
        assert 0.0 <= exp["recall_at_5"] <= 1.0
        assert 0.0 <= exp["ndcg_at_5"] <= 1.0
        assert exp["latency"]["p50_ms"] >= 0.0
    assert experiments["hybrid_rerank"]["status"] == "planned"
