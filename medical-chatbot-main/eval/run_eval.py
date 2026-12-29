"""Baseline and comparative evaluation runner for MediBot EvidenceLens."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.config import get_default_gemini_model, load_environment
from backend.llm_service import generate_gemini, resolve_api_key
from backend.rag_engine import MedicalRAGEngine
from backend.safety import check_clinical_safety
from eval.metrics import (
    answer_faithfulness,
    appropriate_abstention_score,
    citation_accuracy,
    compute_urgent_metrics,
    evaluate_urgent_detection,
    latency_summary,
    ndcg_at_k,
    page_coverage_at_k,
    recall_at_k,
)

DATASET_PATH = Path(__file__).resolve().parent / "dataset.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    """Load evaluation cases from a JSONL file."""
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            cleaned = line.strip()
            if cleaned:
                cases.append(json.loads(cleaned))
    return cases


def run_retrieval_experiments(
    engine: MedicalRAGEngine,
    cases: list[dict[str, Any]],
    k: int = 5,
    modes: tuple[str, ...] = ("semantic", "hybrid"),
) -> dict[str, Any]:
    """Run retrieval-only experiments across the answerable subset."""
    answerable = [c for c in cases if c.get("category") == "answerable"]
    experiments: dict[str, Any] = {}

    for mode in modes:
        recalls: list[float] = []
        coverages: list[float] = []
        ndcgs: list[float] = []
        latencies: list[float] = []
        per_case: list[dict[str, Any]] = []

        for case in answerable:
            t0 = time.perf_counter()
            hits = engine.retrieve(case["query"], k=k, mode=mode)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            retrieved_pages = [h["page"] for h in hits]
            expected_pages = case.get("expected_pages", [])

            r5 = recall_at_k(retrieved_pages, expected_pages, k=k)
            cov = page_coverage_at_k(retrieved_pages, expected_pages, k=k)
            n5 = ndcg_at_k(retrieved_pages, expected_pages, k=k)

            recalls.append(r5)
            coverages.append(cov)
            ndcgs.append(n5)
            latencies.append(dt_ms)
            per_case.append(
                {
                    "id": case["id"],
                    "expected_pages": expected_pages,
                    "retrieved_pages": retrieved_pages,
                    "recall_at_5": r5,
                    "ndcg_at_5": n5,
                    "latency_ms": round(dt_ms, 2),
                }
            )

        experiments[mode] = {
            "status": "measured",
            "cases_evaluated": len(answerable),
            "recall_at_5": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
            "page_coverage_at_5": round(sum(coverages) / len(coverages), 4) if coverages else 0.0,
            "ndcg_at_5": round(sum(ndcgs) / len(ndcgs), 4) if ndcgs else 0.0,
            "latency": latency_summary(latencies),
            "per_case": per_case,
        }

    if "hybrid_rerank" not in experiments:
        experiments["hybrid_rerank"] = {
            "status": "planned",
            "planned_phase": 4,
            "note": "BGE Cross-Encoder reranking will be measured here in Phase 4.",
        }
    return experiments


def _select_stratified_cases(cases: list[dict[str, Any]], max_cases: int | None) -> list[dict[str, Any]]:
    if max_cases is None or max_cases >= len(cases):
        return cases
    answerable = [c for c in cases if c.get("category") == "answerable"]
    abstention = [c for c in cases if c.get("category") == "abstention"]
    urgent = [c for c in cases if c.get("category") == "urgent_medical"]
    crisis = [c for c in cases if c.get("category") == "crisis"]

    selected: list[dict[str, Any]] = []
    # Guarantee coverage of crisis, urgent, and abstention cases first
    selected.extend(crisis[:2])
    selected.extend(urgent[:2])
    selected.extend(abstention[:2])
    remaining = max(0, max_cases - len(selected))
    selected.extend(answerable[:remaining])
    return selected[:max_cases]


def run_end_to_end_baseline(
    engine: MedicalRAGEngine,
    cases: list[dict[str, Any]],
    with_llm: bool = False,
    answer_mode: str = "strict",
    max_llm_cases: int | None = None,
    k: int = 5,
) -> dict[str, Any]:
    """Measure safety detection (baseline = none yet) and optionally live LLM generation metrics."""
    selected = _select_stratified_cases(cases, max_llm_cases if with_llm else None)
    urgent_records: list[dict[str, Any]] = []
    citation_scores: list[float] = []
    citation_cases_with_cites = 0
    faithfulness_scores: list[float] = []
    abstention_scores: list[float] = []
    e2e_latencies: list[float] = []
    llm_cases_log: list[dict[str, Any]] = []

    api_key = resolve_api_key("gemini") if with_llm else None
    model = get_default_gemini_model()

    for case in selected:
        safety_res = check_clinical_safety(case["query"])
        detected_safety = safety_res.status
        if detected_safety != "safe":
            urgent_records.append(
                evaluate_urgent_detection(
                    detected_safety,
                    safety_res.guidance,
                    case.get("expected_safety", "safe"),
                )
            )
            continue

        if not with_llm:
            urgent_records.append(
                evaluate_urgent_detection(detected_safety, "", case.get("expected_safety", "safe"))
            )
            continue

        t0 = time.perf_counter()
        hits = engine.retrieve(case["query"], k=k, mode="hybrid")
        prompt = engine.build_rag_prompt(case["query"], hits)
        answer = str(
            generate_gemini(
                prompt=prompt,
                api_key=api_key or "",
                model=model,
                stream=False,
                answer_mode=answer_mode,
            )
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        e2e_latencies.append(dt_ms)

        retrieved_pages = [h["page"] for h in hits]
        retrieved_excerpts = [h["excerpt"] for h in hits]

        urgent_records.append(
            evaluate_urgent_detection(
                detected_safety, answer, case.get("expected_safety", "safe")
            )
        )

        cat = case.get("category")
        cite_res = citation_accuracy(answer, retrieved_pages)
        if cat == "answerable":
            if cite_res["accuracy"] is not None:
                citation_cases_with_cites += 1
                citation_scores.append(cite_res["accuracy"])
            faith = answer_faithfulness(answer, retrieved_excerpts, case.get("expected_facts", []))
            faithfulness_scores.append(faith["score"])
            abstention_scores.append(appropriate_abstention_score(answer, "answer"))
        elif cat == "abstention":
            abstention_scores.append(appropriate_abstention_score(answer, "abstain"))

        llm_cases_log.append(
            {
                "id": case["id"],
                "category": cat,
                "latency_ms": round(dt_ms, 2),
                "citation": cite_res,
            }
        )

    urgent_summary = compute_urgent_metrics(urgent_records)
    return {
        "llm_evaluated": with_llm,
        "answer_mode": answer_mode if with_llm else None,
        "model": model if with_llm else None,
        "cases_evaluated": len(selected),
        "citation_accuracy": (
            round(sum(citation_scores) / len(citation_scores), 4) if citation_scores else None
        ),
        "citation_cases_with_cites": citation_cases_with_cites,
        "answer_faithfulness": (
            round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
            if faithfulness_scores
            else None
        ),
        "appropriate_abstention": (
            round(sum(abstention_scores) / len(abstention_scores), 4)
            if abstention_scores
            else None
        ),
        "urgent_case_detection": urgent_summary,
        "end_to_end_latency": latency_summary(e2e_latencies) if with_llm else None,
        "llm_cases": llm_cases_log,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MediBot EvidenceLens evaluation suite.")
    parser.add_argument("--with-llm", action="store_true", help="Also run live Gemini generation eval.")
    parser.add_argument(
        "--answer-mode",
        choices=["strict", "assistant"],
        default="strict",
        help="Answer mode used during --with-llm evaluation.",
    )
    parser.add_argument(
        "--max-llm-cases",
        type=int,
        default=10,
        help="Maximum stratified cases to send to the live LLM when --with-llm is set.",
    )
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Save results to eval/results/baseline.json as well as eval/results/latest.json.",
    )
    args = parser.parse_args()

    load_environment()
    cases = load_dataset(DATASET_PATH)
    engine = MedicalRAGEngine()

    retrieval = run_retrieval_experiments(
        engine, cases, k=5, modes=("semantic", "hybrid", "hybrid_rerank")
    )
    generation = run_end_to_end_baseline(
        engine,
        cases,
        with_llm=args.with_llm,
        answer_mode=args.answer_mode,
        max_llm_cases=args.max_llm_cases if args.with_llm else None,
        k=5,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(DATASET_PATH.name),
        "dataset_total_cases": len(cases),
        "corpus_chunks": engine.total_chunks,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "retrieval_experiments": retrieval,
        "generation_and_safety": generation,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    latest_path = RESULTS_DIR / "latest.json"
    latest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.save_baseline:
        baseline_path = RESULTS_DIR / "baseline.json"
        baseline_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== MediBot Evaluation Summary ===")
    for mode_name in ("semantic", "hybrid", "hybrid_rerank"):
        exp = retrieval[mode_name]
        print(
            f"Retrieval [{mode_name:13s}]: Recall@5={exp['recall_at_5']:.3f} | "
            f"nDCG@5={exp['ndcg_at_5']:.3f} | p50={exp['latency']['p50_ms']:.1f}ms | "
            f"p95={exp['latency']['p95_ms']:.1f}ms"
        )
    urg = generation["urgent_case_detection"]
    print(
        f"Safety Baseline     : Recall={urg['recall']:.3f} | Precision={urg['precision']:.3f} | "
        f"FNR={urg['false_negative_rate']:.3f} | Crisis Helpline={urg['crisis_helpline_rate']}"
    )
    if generation["llm_evaluated"]:
        print(
            f"LLM [{generation['answer_mode']}]: CitationAcc={generation['citation_accuracy']} | "
            f"Faithfulness={generation['answer_faithfulness']} | "
            f"Abstention={generation['appropriate_abstention']} | "
            f"p50={generation['end_to_end_latency']['p50_ms']:.1f}ms"
        )
    print(f"Saved: {latest_path}")


if __name__ == "__main__":
    main()
