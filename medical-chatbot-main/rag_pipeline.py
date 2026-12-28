"""Backwards-compatible facade over the upgraded backend Hybrid RAG modules."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from backend.config import (
    BASE_DIR,
    DATA_PATH,
    DB_FAISS_PATH,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_HF_MODEL,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
    detect_default_provider,
    get_default_gemini_model,
    get_default_hf_model,
    load_environment,
)
from backend.llm_service import (
    SYSTEM_INSTRUCTION,
    generate_gemini as generate_answer_gemini,
    generate_huggingface as generate_answer_huggingface,
    resolve_api_key as _resolve_api_key,
)
from backend.rag_engine import MedicalRAGEngine, get_embedding_model


def load_vectorstore(db_path: Path = DB_FAISS_PATH) -> MedicalRAGEngine:
    """Load the upgraded Hybrid RAG engine (FAISS + TF-IDF)."""
    return MedicalRAGEngine(db_path=db_path)


def build_retrieval_query(
    question: str,
    chat_history: list[dict[str, Any]] | None = None,
) -> str:
    return MedicalRAGEngine.build_retrieval_query(question, chat_history=chat_history)


def retrieve_documents(
    engine: MedicalRAGEngine,
    question: str,
    chat_history: list[dict[str, Any]] | None = None,
    k: int = DEFAULT_TOP_K,
    mode: str = DEFAULT_RETRIEVAL_MODE,
) -> list[Document]:
    """Retrieve top-k Documents using Hybrid RAG."""
    if isinstance(engine, MedicalRAGEngine):
        results = engine.retrieve(question, chat_history=chat_history, k=k, mode=mode)
        return [item["document"] for item in results]
    query = MedicalRAGEngine.build_retrieval_query(question, chat_history=chat_history)
    return engine.similarity_search(query, k=k)


def format_sources(docs_or_results: list[Any]) -> list[dict[str, Any]]:
    """Format retrieved results or Documents into clean citation dicts."""
    sources: list[dict[str, Any]] = []
    for item in docs_or_results:
        if isinstance(item, dict) and "source" in item and "page" in item:
            sources.append(
                {
                    "source": item["source"],
                    "page": item["page"],
                    "excerpt": item["excerpt"],
                    "score": item.get("score"),
                    "retrieval_method": item.get("retrieval_method", "hybrid"),
                }
            )
            continue
        meta = getattr(item, "metadata", {}) or {}
        page = meta.get("page")
        sources.append(
            {
                "source": Path(str(meta.get("source", "Unknown"))).name,
                "page": page + 1 if isinstance(page, int) else "N/A",
                "excerpt": str(getattr(item, "page_content", "")).strip(),
            }
        )
    return sources


def answer_question(
    vectorstore: MedicalRAGEngine,
    question: str,
    provider: str = "gemini",
    api_key: str | None = None,
    model: str | None = None,
    chat_history: list[dict[str, Any]] | None = None,
    k: int = DEFAULT_TOP_K,
    mode: str = DEFAULT_RETRIEVAL_MODE,
) -> tuple[str, list[dict[str, Any]]]:
    """Retrieve context via Hybrid RAG and return (answer_text, formatted_sources)."""
    resolved_key = _resolve_api_key(provider, api_key)
    results = vectorstore.retrieve(question, chat_history=chat_history, k=k, mode=mode)
    prompt = vectorstore.build_rag_prompt(question, results, chat_history=chat_history)
    sources = format_sources(results)

    if provider == "gemini":
        answer = generate_answer_gemini(prompt, api_key=resolved_key, model=model, stream=False)
    else:
        answer = generate_answer_huggingface(prompt, api_key=resolved_key, model=model, stream=False)
    return str(answer), sources


def stream_answer(
    vectorstore: MedicalRAGEngine,
    question: str,
    provider: str = "gemini",
    api_key: str | None = None,
    model: str | None = None,
    chat_history: list[dict[str, Any]] | None = None,
    k: int = DEFAULT_TOP_K,
    mode: str = DEFAULT_RETRIEVAL_MODE,
) -> tuple[Iterator[str], list[dict[str, Any]]]:
    """Retrieve context via Hybrid RAG and return (token_iterator, formatted_sources)."""
    resolved_key = _resolve_api_key(provider, api_key)
    results = vectorstore.retrieve(question, chat_history=chat_history, k=k, mode=mode)
    prompt = vectorstore.build_rag_prompt(question, results, chat_history=chat_history)
    sources = format_sources(results)

    if provider == "gemini":
        token_iter = generate_answer_gemini(prompt, api_key=resolved_key, model=model, stream=True)
    else:
        token_iter = generate_answer_huggingface(prompt, api_key=resolved_key, model=model, stream=True)
    assert not isinstance(token_iter, str)
    return token_iter, sources


__all__ = [
    "BASE_DIR",
    "DATA_PATH",
    "DB_FAISS_PATH",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_HF_MODEL",
    "EMBEDDING_MODEL_NAME",
    "SYSTEM_INSTRUCTION",
    "MedicalRAGEngine",
    "answer_question",
    "build_retrieval_query",
    "detect_default_provider",
    "format_sources",
    "generate_answer_gemini",
    "generate_answer_huggingface",
    "get_default_gemini_model",
    "get_default_hf_model",
    "get_embedding_model",
    "load_environment",
    "load_vectorstore",
    "retrieve_documents",
    "stream_answer",
]
