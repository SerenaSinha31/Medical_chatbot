"""FastAPI application serving the MediBot REST + SSE API and Web UI."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.citation_verifier import VerificationResult, generate_and_verify_answer
from backend.config import (
    EVAL_RESULTS_DIR,
    FRONTEND_DIST_DIR,
    detect_default_provider,
    get_configured_embedding_model,
    get_default_gemini_model,
    get_default_hf_model,
    get_reranker_model,
    is_gemini_configured,
    is_hf_configured,
    load_environment,
)
from backend.llm_service import generate_gemini, generate_huggingface, resolve_api_key
from backend.monitoring import PerformanceMonitor, log_privacy_safe_event
from backend.rag_engine import MedicalRAGEngine
from backend.report_extractor import ReportStore, extract_report_values
from backend.safety import check_clinical_safety, get_red_flag_warning
from backend.triage import classify_triage
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    ClaimVerdictItem,
    EvalSummaryResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    MetricsResponse,
    ReportDeleteResponse,
    ReportExtractRequest,
    ReportExtractResponse,
    SearchRequest,
    SearchResponse,
    SourceItem,
    VerificationSummary,
)


def _sse_event(event_name: str, payload: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _append_red_flag_warning(answer: str, message: str, declined: bool) -> str:
    if declined:
        return answer
    warning = get_red_flag_warning(message)
    if not warning or "112" in answer:
        return answer
    return f"{answer.rstrip()}\n\n**Emergency Warning:** {warning}"


def _to_source_items(results: list[dict]) -> list[SourceItem]:
    return [
        SourceItem(
            source=item["source"],
            page=item["page"],
            excerpt=item["excerpt"],
            score=item["score"],
            retrieval_method=item["retrieval_method"],
            title=item.get("title", ""),
            section=item.get("section", ""),
            date=item.get("date", ""),
            url=item.get("url", ""),
            licence=item.get("licence", ""),
            citation_id=item.get("citation_id", ""),
            display_label=item.get("display_label", ""),
        )
        for item in results
    ]


def _to_verification_summary(verdict: VerificationResult) -> VerificationSummary:
    return VerificationSummary(
        checked=verdict.checked,
        passed=verdict.passed,
        all_claims_supported=verdict.all_claims_supported,
        retried=verdict.retried,
        declined=verdict.declined,
        label=verdict.label,
        invalid_cited_pages=verdict.invalid_cited_pages,
        claims=[
            ClaimVerdictItem(
                claim=c.claim,
                status=c.status,
                supporting_pages=c.supporting_pages,
                evidence_quote=c.evidence_quote,
            )
            for c in verdict.claims
        ],
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    load_environment()
    app.state.rag = None
    app.state.rag_error = None
    app.state.report_store = ReportStore()
    app.state.monitor = PerformanceMonitor()
    try:
        app.state.rag = await run_in_threadpool(MedicalRAGEngine)
    except Exception as exc:
        app.state.rag_error = str(exc)
    yield


app = FastAPI(
    title="MediBot Clinical RAG API",
    version="2.0.0",
    description="Hybrid FAISS + TF-IDF Medical Reference Chatbot API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if (FRONTEND_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")), name="assets")


def _get_monitor(request: Request) -> PerformanceMonitor:
    monitor = getattr(request.app.state, "monitor", None)
    if monitor is None:
        monitor = PerformanceMonitor()
        request.app.state.monitor = monitor
    return monitor


def _record_chat_telemetry(
    request: Request,
    *,
    request_id: str,
    endpoint: str,
    retrieval_mode: str,
    answer_mode: str,
    safety_status: str,
    source_count: int,
    retrieval_ms: int,
    latency_ms: int,
    verification: VerificationSummary | None = None,
) -> None:
    monitor = _get_monitor(request)
    claim_checked = bool(verification and verification.checked)
    claim_passed = bool(verification and verification.passed)
    claim_retried = bool(verification and verification.retried)
    claim_declined = bool(verification and verification.declined)
    monitor.record_chat(
        safety_status=safety_status,
        retrieval_ms=retrieval_ms,
        latency_ms=latency_ms,
        claim_checked=claim_checked,
        claim_passed=claim_passed,
        claim_retried=claim_retried,
        claim_declined=claim_declined,
    )
    log_privacy_safe_event(
        "chat_completed",
        request_id=request_id,
        endpoint=endpoint,
        retrieval_mode=retrieval_mode,
        answer_mode=answer_mode,
        safety_status=safety_status,
        source_count=source_count,
        retrieval_ms=retrieval_ms,
        latency_ms=latency_ms,
        claim_check_passed=claim_passed if claim_checked else None,
        claim_check_retried=claim_retried if claim_checked else None,
        claim_check_declined=claim_declined if claim_checked else None,
    )


def _get_rag(request: Request) -> MedicalRAGEngine:
    rag = getattr(request.app.state, "rag", None)
    if rag is None:
        err = getattr(request.app.state, "rag_error", None) or "RAG index is not loaded."
        raise HTTPException(status_code=503, detail=err)
    return rag


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    index_path = FRONTEND_DIST_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Frontend production build not found. Run 'npm install && npm run build' in medical-chatbot-main/frontend/.",
        )
    return FileResponse(str(index_path))


@app.get("/api/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    load_environment()
    rag: MedicalRAGEngine | None = getattr(request.app.state, "rag", None)
    provider = detect_default_provider()
    model = get_default_gemini_model() if provider == "gemini" else get_default_hf_model()
    manifest_sources = (
        (getattr(rag, "manifest", None) or {}).get("sources", [])
        if rag is not None
        else []
    )
    indexed_sources = [
        {
            "source_id": s.get("source_id", ""),
            "title": s.get("title", ""),
            "licence": s.get("licence", ""),
            "file_count": int(s.get("file_count", 0)),
            "chunk_count": int(s.get("chunk_count", 0)),
        }
        for s in manifest_sources
    ]
    return HealthResponse(
        status="ok" if rag is not None else "degraded",
        index_loaded=rag is not None,
        total_chunks=rag.total_chunks if rag is not None else 0,
        indexed_files=rag.indexed_files if rag is not None else [],
        default_provider=provider,
        default_model=model,
        gemini_configured=is_gemini_configured(),
        huggingface_configured=is_hf_configured(),
        embedding_model=rag.embedding_model_name if rag is not None else get_configured_embedding_model(),
        reranker_model=rag.reranker_model_name if rag is not None else get_reranker_model(),
        manifest_verified=rag.manifest_verified if rag is not None else False,
        indexed_sources=indexed_sources,
    )


@app.post("/api/feedback", response_model=FeedbackResponse)
async def submit_feedback(payload: FeedbackRequest, request: Request) -> FeedbackResponse:
    monitor = _get_monitor(request)
    monitor.record_feedback(
        message_id=payload.message_id,
        rating=payload.rating,
        reason=payload.reason,
    )
    return FeedbackResponse(
        recorded=True,
        message_id=payload.message_id,
        rating=payload.rating,
    )


@app.get("/api/metrics", response_model=MetricsResponse)
async def get_metrics(request: Request) -> MetricsResponse:
    monitor = _get_monitor(request)
    rag: MedicalRAGEngine | None = getattr(request.app.state, "rag", None)
    manifest = getattr(rag, "manifest", None) if rag is not None else None
    return MetricsResponse(**monitor.snapshot(manifest))


def _load_json_file(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@app.get("/api/eval/summary", response_model=EvalSummaryResponse)
async def get_eval_summary() -> EvalSummaryResponse:
    results_dir = EVAL_RESULTS_DIR
    available_runs = (
        sorted(p.stem for p in results_dir.glob("*.json"))
        if results_dir.exists()
        else []
    )
    return EvalSummaryResponse(
        latest=_load_json_file(results_dir / "latest.json"),
        baseline=_load_json_file(results_dir / "baseline.json"),
        available_runs=available_runs,
    )


@app.post("/api/search", response_model=SearchResponse)
async def search_encyclopedia(payload: SearchRequest, request: Request) -> SearchResponse:
    rag = _get_rag(request)
    t0 = time.perf_counter()
    results = await run_in_threadpool(
        rag.retrieve,
        payload.query,
        None,
        payload.k,
        payload.retrieval_mode,
    )
    retrieval_ms = int((time.perf_counter() - t0) * 1000)
    return SearchResponse(
        query=payload.query,
        retrieval_mode=payload.retrieval_mode,
        retrieval_ms=retrieval_ms,
        total_indexed_chunks=rag.total_chunks,
        results=_to_source_items(results),
    )


def _format_confirmed_report_prompt(
    message: str,
    confirmed_values: list[dict],
    unrecognized_units: list[str],
) -> str:
    if not confirmed_values:
        return message
    lines = ["Confirmed Patient Lab / Report Values (verified by user):"]
    for row in confirmed_values:
        unit_part = f" {row['unit']}" if row.get("unit") else ""
        ref_part = f" (Ref: {row['reference_range']})" if row.get("reference_range") else ""
        lines.append(f"- {row['analyte']}: {row['value']}{unit_part} [{row['flag']}]{ref_part}")
    if unrecognized_units:
        lines.append(
            "Note: The following entries had unrecognized units and were not auto-checked against critical thresholds: "
            + "; ".join(unrecognized_units)
        )
    return f"{message.strip()}\n\n" + "\n".join(lines)


@app.post("/api/reports/extract", response_model=ReportExtractResponse)
async def extract_report(payload: ReportExtractRequest, request: Request) -> ReportExtractResponse:
    load_environment()
    if not payload.consent_accepted:
        raise HTTPException(
            status_code=400,
            detail="Explicit user consent is required before uploading a medical report.",
        )
    try:
        api_key = resolve_api_key("gemini", payload.api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    t0 = time.perf_counter()
    try:
        extracted = await run_in_threadpool(
            extract_report_values,
            payload.attachment.model_dump(),
            api_key,
            (payload.model or "").strip() or get_default_gemini_model(),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Report extraction failed: {exc}") from exc

    store: ReportStore = request.app.state.report_store
    report_id = store.save(
        filename=payload.attachment.name,
        summary=extracted["summary"],
        values=extracted["values"],
    )
    extraction_ms = int((time.perf_counter() - t0) * 1000)
    return ReportExtractResponse(
        report_id=report_id,
        filename=payload.attachment.name,
        summary=extracted["summary"],
        values=extracted["values"],
        extraction_ms=extraction_ms,
        privacy_note=(
            "Extracted values are held in ephemeral memory only (store=false on Gemini API). "
            "Confirm or correct every value, or delete the report anytime."
        ),
    )


@app.delete("/api/reports/{report_id}", response_model=ReportDeleteResponse)
async def delete_report(report_id: str, request: Request) -> ReportDeleteResponse:
    store: ReportStore = request.app.state.report_store
    deleted = store.delete(report_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Report not found or already deleted.")
    return ReportDeleteResponse(deleted=True, report_id=report_id)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    load_environment()
    provider = payload.provider or detect_default_provider()
    model = (payload.model or "").strip() or (
        get_default_gemini_model() if provider == "gemini" else get_default_hf_model()
    )

    request_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    initial_safety = check_clinical_safety(payload.message)
    if initial_safety.status != "safe":
        latency_ms = int((time.perf_counter() - t0) * 1000)
        _record_chat_telemetry(
            request,
            request_id=request_id,
            endpoint="/api/chat",
            retrieval_mode=payload.retrieval_mode,
            answer_mode=payload.answer_mode,
            safety_status=initial_safety.status,
            source_count=0,
            retrieval_ms=0,
            latency_ms=latency_ms,
        )
        return ChatResponse(
            answer=initial_safety.guidance,
            sources=[],
            follow_ups=[],
            provider="safety_gate",
            model="deterministic_rules",
            retrieval_mode=payload.retrieval_mode,
            answer_mode=payload.answer_mode,
            safety_status=initial_safety.status,
            unrecognized_units=[],
            retrieval_ms=0,
            latency_ms=latency_ms,
        )

    if payload.attachments and not payload.consent_accepted:
        raise HTTPException(
            status_code=400,
            detail="Explicit user consent is required before uploading a medical report.",
        )

    confirmed_dicts = [v.model_dump() for v in payload.confirmed_report_values]
    recheck = check_clinical_safety("", confirmed_values=confirmed_dicts)
    if recheck.status != "safe":
        latency_ms = int((time.perf_counter() - t0) * 1000)
        _record_chat_telemetry(
            request,
            request_id=request_id,
            endpoint="/api/chat",
            retrieval_mode=payload.retrieval_mode,
            answer_mode=payload.answer_mode,
            safety_status=recheck.status,
            source_count=0,
            retrieval_ms=0,
            latency_ms=latency_ms,
        )
        return ChatResponse(
            answer=recheck.guidance,
            sources=[],
            follow_ups=[],
            provider="safety_gate",
            model="cap_clsi_gp47_rules",
            retrieval_mode=payload.retrieval_mode,
            answer_mode=payload.answer_mode,
            safety_status=recheck.status,
            unrecognized_units=recheck.unrecognized_units,
            retrieval_ms=0,
            latency_ms=latency_ms,
        )

    rag = _get_rag(request)

    try:
        api_key = resolve_api_key(provider, payload.api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if payload.attachments and provider != "gemini":
        raise HTTPException(
            status_code=400,
            detail="Image and PDF attachments require the Google Gemini provider.",
        )

    history_dicts = [m.model_dump() for m in payload.history]
    attachments_dicts = [a.model_dump() for a in payload.attachments]

    triage_status: str = "medical"
    effective_question = payload.message
    if provider == "gemini":
        triage = await run_in_threadpool(
            classify_triage,
            payload.message,
            api_key,
            model,
            history_dicts,
            confirmed_dicts,
        )
        triage_status = triage.classification
        if triage.classification != "medical":
            latency_ms = int((time.perf_counter() - t0) * 1000)
            _record_chat_telemetry(
                request,
                request_id=request_id,
                endpoint="/api/chat",
                retrieval_mode=payload.retrieval_mode,
                answer_mode=payload.answer_mode,
                safety_status=triage.safety_status,
                source_count=0,
                retrieval_ms=0,
                latency_ms=latency_ms,
            )
            return ChatResponse(
                answer=triage.guidance,
                sources=[],
                follow_ups=[],
                provider="triage_gate",
                model=model,
                retrieval_mode=payload.retrieval_mode,
                answer_mode=payload.answer_mode,
                safety_status=triage.safety_status,
                triage_status=triage.classification,
                unrecognized_units=recheck.unrecognized_units,
                retrieval_ms=0,
                latency_ms=latency_ms,
            )
        if triage.standalone_query:
            effective_question = triage.standalone_query

    enriched_message = _format_confirmed_report_prompt(
        effective_question, confirmed_dicts, recheck.unrecognized_units
    )
    results = await run_in_threadpool(
        rag.retrieve,
        enriched_message,
        history_dicts,
        payload.k,
        payload.retrieval_mode,
        confirmed_dicts,
    )
    retrieval_ms = int((time.perf_counter() - t0) * 1000)

    sufficiency = rag.check_evidence_sufficiency(results, mode=payload.retrieval_mode)
    if not sufficiency["sufficient"] and payload.answer_mode == "strict":
        decline_msg = (
            "My current indexed medical reference sources do not contain strong enough "
            f"coverage to answer this reliably ({sufficiency['reason']}). Please clarify your "
            "question or switch to Smart AI mode."
        )
        return ChatResponse(
            answer=decline_msg,
            sources=_to_source_items(results),
            follow_ups=[],
            provider=provider,
            model=model,
            retrieval_mode=payload.retrieval_mode,
            answer_mode=payload.answer_mode,
            safety_status="safe",
            unrecognized_units=recheck.unrecognized_units,
            verification=VerificationSummary(
                checked=True,
                passed=False,
                declined=True,
                label="Insufficient retrieved evidence",
            ),
            retrieval_ms=retrieval_ms,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    prompt = rag.build_rag_prompt(enriched_message, results, chat_history=history_dicts)
    verification_summary: VerificationSummary | None = None

    try:
        if provider == "gemini" and payload.verify_citations:
            answer, verdict = await run_in_threadpool(
                generate_and_verify_answer,
                effective_question,
                prompt,
                results,
                api_key,
                model,
                payload.answer_mode,
                attachments_dicts,
            )
            verification_summary = _to_verification_summary(verdict)
        elif provider == "gemini":
            answer = await run_in_threadpool(
                generate_gemini,
                prompt,
                api_key,
                model,
                False,
                payload.answer_mode,
                attachments_dicts,
            )
        else:
            answer = await run_in_threadpool(
                generate_huggingface,
                prompt,
                api_key,
                model,
                False,
                payload.answer_mode,
                attachments_dicts,
            )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}") from exc

    final_answer = _append_red_flag_warning(
        str(answer),
        effective_question,
        bool(verification_summary and verification_summary.declined),
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)
    _record_chat_telemetry(
        request,
        request_id=request_id,
        endpoint="/api/chat",
        retrieval_mode=payload.retrieval_mode,
        answer_mode=payload.answer_mode,
        safety_status="safe",
        source_count=len(results),
        retrieval_ms=retrieval_ms,
        latency_ms=latency_ms,
        verification=verification_summary,
    )
    return ChatResponse(
        answer=final_answer,
        sources=_to_source_items(results),
        follow_ups=[] if (verification_summary and verification_summary.declined) else rag.suggest_follow_ups(effective_question, results),
        provider=provider,
        model=model,
        retrieval_mode=payload.retrieval_mode,
        answer_mode=payload.answer_mode,
        safety_status="safe",
        triage_status=triage_status,
        unrecognized_units=recheck.unrecognized_units,
        verification=verification_summary,
        retrieval_ms=retrieval_ms,
        latency_ms=latency_ms,
    )


@app.post("/api/chat/stream")
async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
    load_environment()
    provider = payload.provider or detect_default_provider()
    model = (payload.model or "").strip() or (
        get_default_gemini_model() if provider == "gemini" else get_default_hf_model()
    )

    request_id = uuid.uuid4().hex[:12]
    initial_safety = check_clinical_safety(payload.message)
    if initial_safety.status != "safe":
        _record_chat_telemetry(
            request,
            request_id=request_id,
            endpoint="/api/chat/stream",
            retrieval_mode=payload.retrieval_mode,
            answer_mode=payload.answer_mode,
            safety_status=initial_safety.status,
            source_count=0,
            retrieval_ms=0,
            latency_ms=1,
        )
        async def safety_stream() -> AsyncIterator[str]:
            yield _sse_event(
                "safety",
                {"status": initial_safety.status, "reasons": initial_safety.reasons},
            )
            yield _sse_event("token", {"text": initial_safety.guidance})
            yield _sse_event(
                "done",
                {
                    "provider": "safety_gate",
                    "model": "deterministic_rules",
                    "retrieval_ms": 0,
                    "answer_mode": payload.answer_mode,
                    "safety_status": initial_safety.status,
                    "latency_ms": 1,
                    "follow_ups": [],
                },
            )

        return StreamingResponse(
            safety_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    if payload.attachments and not payload.consent_accepted:
        raise HTTPException(
            status_code=400,
            detail="Explicit user consent is required before uploading a medical report.",
        )

    confirmed_dicts = [v.model_dump() for v in payload.confirmed_report_values]
    recheck = check_clinical_safety("", confirmed_values=confirmed_dicts)
    if recheck.status != "safe":
        _record_chat_telemetry(
            request,
            request_id=request_id,
            endpoint="/api/chat/stream",
            retrieval_mode=payload.retrieval_mode,
            answer_mode=payload.answer_mode,
            safety_status=recheck.status,
            source_count=0,
            retrieval_ms=0,
            latency_ms=1,
        )
        async def lab_safety_stream() -> AsyncIterator[str]:
            yield _sse_event(
                "safety",
                {
                    "status": recheck.status,
                    "reasons": recheck.reasons,
                    "unrecognized_units": recheck.unrecognized_units,
                },
            )
            yield _sse_event("token", {"text": recheck.guidance})
            yield _sse_event(
                "done",
                {
                    "provider": "safety_gate",
                    "model": "cap_clsi_gp47_rules",
                    "retrieval_ms": 0,
                    "answer_mode": payload.answer_mode,
                    "safety_status": recheck.status,
                    "latency_ms": 1,
                    "follow_ups": [],
                },
            )

        return StreamingResponse(
            lab_safety_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    rag = _get_rag(request)

    try:
        api_key = resolve_api_key(provider, payload.api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if payload.attachments and provider != "gemini":
        raise HTTPException(
            status_code=400,
            detail="Image and PDF attachments require the Google Gemini provider.",
        )

    history_dicts = [m.model_dump() for m in payload.history]
    attachments_dicts = [a.model_dump() for a in payload.attachments]

    enriched_message = _format_confirmed_report_prompt(
        payload.message, confirmed_dicts, recheck.unrecognized_units
    )

    async def event_generator() -> AsyncIterator[str]:
        t0 = time.perf_counter()
        try:
            triage_status = "medical"
            effective_question = payload.message
            if provider == "gemini":
                yield _sse_event(
                    "status",
                    {"stage": "triaging", "message": "Evaluating clinical urgency and scope..."},
                )
                triage = await run_in_threadpool(
                    classify_triage,
                    payload.message,
                    api_key,
                    model,
                    history_dicts,
                    confirmed_dicts,
                )
                triage_status = triage.classification
                if triage.classification != "medical":
                    if triage.safety_status != "safe":
                        yield _sse_event(
                            "safety",
                            {
                                "status": triage.safety_status,
                                "reasons": [triage.reason] if triage.reason else [],
                            },
                        )
                    yield _sse_event("token", {"text": triage.guidance})
                    latency_ms = int((time.perf_counter() - t0) * 1000)
                    _record_chat_telemetry(
                        request,
                        request_id=request_id,
                        endpoint="/api/chat/stream",
                        retrieval_mode=payload.retrieval_mode,
                        answer_mode=payload.answer_mode,
                        safety_status=triage.safety_status,
                        source_count=0,
                        retrieval_ms=0,
                        latency_ms=latency_ms,
                    )
                    yield _sse_event(
                        "done",
                        {
                            "provider": "triage_gate",
                            "model": model,
                            "retrieval_ms": 0,
                            "answer_mode": payload.answer_mode,
                            "safety_status": triage.safety_status,
                            "triage_status": triage.classification,
                            "latency_ms": latency_ms,
                            "follow_ups": [],
                        },
                    )
                    return
                if triage.standalone_query:
                    effective_question = triage.standalone_query

            stream_enriched_message = _format_confirmed_report_prompt(
                effective_question, confirmed_dicts, recheck.unrecognized_units
            )
            status_msg = (
                "Analyzing confirmed report & searching medical reference..."
                if confirmed_dicts
                else "Analyzing attached file(s) & searching medical reference..."
                if attachments_dicts
                else "Searching medical encyclopedia..."
            )
            yield _sse_event(
                "status",
                {"stage": "retrieving", "message": status_msg},
            )
            results = await run_in_threadpool(
                rag.retrieve,
                stream_enriched_message,
                history_dicts,
                payload.k,
                payload.retrieval_mode,
                confirmed_dicts,
            )
            retrieval_ms = int((time.perf_counter() - t0) * 1000)
            source_items = [item.model_dump() for item in _to_source_items(results)]
            yield _sse_event(
                "sources",
                {
                    "sources": source_items,
                    "retrieval_ms": retrieval_ms,
                    "retrieval_mode": payload.retrieval_mode,
                },
            )

            sufficiency = rag.check_evidence_sufficiency(results, mode=payload.retrieval_mode)
            if not sufficiency["sufficient"] and payload.answer_mode == "strict":
                decline_msg = (
                    "I could not find sufficiently strong supporting passages in the medical reference "
                    f"to answer this reliably ({sufficiency['reason']}). Please clarify your question or "
                    "switch to Smart AI mode."
                )
                ver_payload = VerificationSummary(
                    checked=True,
                    passed=False,
                    declined=True,
                    label="Insufficient retrieved evidence",
                ).model_dump()
                yield _sse_event("verification", ver_payload)
                yield _sse_event("token", {"text": decline_msg})
                yield _sse_event(
                    "done",
                    {
                        "provider": provider,
                        "model": model,
                        "retrieval_ms": retrieval_ms,
                        "answer_mode": payload.answer_mode,
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                        "follow_ups": [],
                    },
                )
                return

            prompt = rag.build_rag_prompt(stream_enriched_message, results, chat_history=history_dicts)

            if provider == "gemini" and payload.verify_citations:
                yield _sse_event(
                    "status",
                    {"stage": "generating", "message": f"Drafting & checking claims with {model}..."},
                )
                answer, verdict = await run_in_threadpool(
                    generate_and_verify_answer,
                    effective_question,
                    prompt,
                    results,
                    api_key,
                    model,
                    payload.answer_mode,
                    attachments_dicts,
                )
                ver_summary = _to_verification_summary(verdict)
                final_answer = _append_red_flag_warning(answer, effective_question, verdict.declined)
                yield _sse_event("verification", ver_summary.model_dump())
                yield _sse_event("token", {"text": final_answer})
                latency_ms = int((time.perf_counter() - t0) * 1000)
                _record_chat_telemetry(
                    request,
                    request_id=request_id,
                    endpoint="/api/chat/stream",
                    retrieval_mode=payload.retrieval_mode,
                    answer_mode=payload.answer_mode,
                    safety_status="safe",
                    source_count=len(results),
                    retrieval_ms=retrieval_ms,
                    latency_ms=latency_ms,
                    verification=ver_summary,
                )
                yield _sse_event(
                    "done",
                    {
                        "provider": provider,
                        "model": model,
                        "retrieval_ms": retrieval_ms,
                        "answer_mode": payload.answer_mode,
                        "latency_ms": latency_ms,
                        "follow_ups": [] if verdict.declined else rag.suggest_follow_ups(effective_question, results),
                    },
                )
                return

            yield _sse_event(
                "status",
                {"stage": "generating", "message": f"Synthesizing answer with {model}..."},
            )
            token_iter = (
                generate_gemini(
                    prompt,
                    api_key,
                    model,
                    True,
                    payload.answer_mode,
                    attachments_dicts,
                )
                if provider == "gemini"
                else generate_huggingface(
                    prompt,
                    api_key,
                    model,
                    True,
                    payload.answer_mode,
                    attachments_dicts,
                )
            )

            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, str | None]] = asyncio.Queue()
            cancel_event = threading.Event()

            def _pump_tokens() -> None:
                try:
                    for chunk in token_iter:
                        if cancel_event.is_set():
                            break
                        if chunk:
                            loop.call_soon_threadsafe(queue.put_nowait, ("token", chunk))
                except Exception as stream_exc:
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", str(stream_exc)))
                finally:
                    close_fn = getattr(token_iter, "close", None)
                    if callable(close_fn):
                        close_fn()
                    loop.call_soon_threadsafe(queue.put_nowait, ("end", None))

            worker = threading.Thread(target=_pump_tokens, daemon=True)
            worker.start()

            stream_failed = False
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                kind, data_val = await queue.get()
                if kind == "token" and data_val:
                    yield _sse_event("token", {"text": data_val})
                elif kind == "error":
                    stream_failed = True
                    yield _sse_event("error", {"message": data_val or "Streaming error"})
                    break
                elif kind == "end":
                    break

            if not stream_failed and not cancel_event.is_set():
                latency_ms = int((time.perf_counter() - t0) * 1000)
                _record_chat_telemetry(
                    request,
                    request_id=request_id,
                    endpoint="/api/chat/stream",
                    retrieval_mode=payload.retrieval_mode,
                    answer_mode=payload.answer_mode,
                    safety_status="safe",
                    source_count=len(results),
                    retrieval_ms=retrieval_ms,
                    latency_ms=latency_ms,
                )
                yield _sse_event(
                    "done",
                    {
                        "provider": provider,
                        "model": model,
                        "retrieval_ms": retrieval_ms,
                        "answer_mode": payload.answer_mode,
                        "latency_ms": latency_ms,
                        "follow_ups": rag.suggest_follow_ups(payload.message, results),
                    },
                )
        except Exception as exc:
            yield _sse_event("error", {"message": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
