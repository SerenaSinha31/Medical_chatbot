"""FastAPI application serving the MediBot REST + SSE API and Web UI."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.config import (
    EMBEDDING_MODEL_NAME,
    FRONTEND_DIST_DIR,
    detect_default_provider,
    get_default_gemini_model,
    get_default_hf_model,
    is_gemini_configured,
    is_hf_configured,
    load_environment,
)
from backend.llm_service import generate_gemini, generate_huggingface, resolve_api_key
from backend.rag_engine import MedicalRAGEngine
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
    SourceItem,
)


def _sse_event(event_name: str, payload: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _to_source_items(results: list[dict]) -> list[SourceItem]:
    return [
        SourceItem(
            source=item["source"],
            page=item["page"],
            excerpt=item["excerpt"],
            score=item["score"],
            retrieval_method=item["retrieval_method"],
        )
        for item in results
    ]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    load_environment()
    app.state.rag = None
    app.state.rag_error = None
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
    return HealthResponse(
        status="ok" if rag is not None else "degraded",
        index_loaded=rag is not None,
        total_chunks=rag.total_chunks if rag is not None else 0,
        indexed_files=rag.indexed_files if rag is not None else [],
        default_provider=provider,
        default_model=model,
        gemini_configured=is_gemini_configured(),
        huggingface_configured=is_hf_configured(),
        embedding_model=EMBEDDING_MODEL_NAME,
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


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    load_environment()
    rag = _get_rag(request)
    provider = payload.provider or detect_default_provider()
    model = (payload.model or "").strip() or (
        get_default_gemini_model() if provider == "gemini" else get_default_hf_model()
    )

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
    t0 = time.perf_counter()
    results = await run_in_threadpool(
        rag.retrieve,
        payload.message,
        history_dicts,
        payload.k,
        payload.retrieval_mode,
    )
    retrieval_ms = int((time.perf_counter() - t0) * 1000)
    prompt = rag.build_rag_prompt(payload.message, results, chat_history=history_dicts)

    try:
        if provider == "gemini":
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

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return ChatResponse(
        answer=str(answer),
        sources=_to_source_items(results),
        follow_ups=rag.suggest_follow_ups(payload.message, results),
        provider=provider,
        model=model,
        retrieval_mode=payload.retrieval_mode,
        answer_mode=payload.answer_mode,
        retrieval_ms=retrieval_ms,
        latency_ms=latency_ms,
    )


@app.post("/api/chat/stream")
async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
    load_environment()
    rag = _get_rag(request)
    provider = payload.provider or detect_default_provider()
    model = (payload.model or "").strip() or (
        get_default_gemini_model() if provider == "gemini" else get_default_hf_model()
    )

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

    async def event_generator() -> AsyncIterator[str]:
        t0 = time.perf_counter()
        try:
            status_msg = (
                "Analyzing attached file(s) & searching medical reference..."
                if attachments_dicts
                else "Searching medical encyclopedia..."
            )
            yield _sse_event(
                "status",
                {"stage": "retrieving", "message": status_msg},
            )
            results = await run_in_threadpool(
                rag.retrieve,
                payload.message,
                history_dicts,
                payload.k,
                payload.retrieval_mode,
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

            yield _sse_event(
                "status",
                {"stage": "generating", "message": f"Synthesizing answer with {model}..."},
            )
            prompt = rag.build_rag_prompt(payload.message, results, chat_history=history_dicts)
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
