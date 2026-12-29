"""Configuration and environment helpers for MediBot EvidenceLens."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
DB_FAISS_PATH = VECTORSTORE_DIR / "db_faiss"
BM25_INDEX_PATH = VECTORSTORE_DIR / "bm25_index.pkl"
INDEX_MANIFEST_PATH = VECTORSTORE_DIR / "index_manifest.json"
EVAL_RESULTS_DIR = BASE_DIR / "eval" / "results"
FRONTEND_DIR = BASE_DIR / "frontend"
FRONTEND_DIST_DIR = FRONTEND_DIR / "dist"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_EVIDENCE_MIN_SCORE = 0.20
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_HF_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
DEFAULT_TOP_K = 5
DEFAULT_RETRIEVAL_MODE = "hybrid"


def load_environment() -> None:
    """Load environment variables from .env files without overriding shell vars."""
    load_dotenv(BASE_DIR / ".env", override=False)
    load_dotenv(BASE_DIR.parent / ".env", override=False)


def get_configured_embedding_model() -> str:
    return os.environ.get("EMBEDDING_MODEL") or EMBEDDING_MODEL_NAME


def get_reranker_model() -> str:
    return os.environ.get("RERANKER_MODEL") or DEFAULT_RERANKER_MODEL


def get_evidence_min_score() -> float:
    raw = os.environ.get("EVIDENCE_MIN_SCORE")
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return DEFAULT_EVIDENCE_MIN_SCORE


def get_default_gemini_model() -> str:
    return os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL


def get_default_hf_model() -> str:
    return os.environ.get("HF_MODEL_ID") or DEFAULT_HF_MODEL


def is_gemini_configured() -> bool:
    return bool((os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip())


def is_hf_configured() -> bool:
    return bool((os.environ.get("HF_TOKEN") or "").strip())


def detect_default_provider() -> str:
    """Return 'gemini' unless only HF_TOKEN is configured in the environment."""
    if is_hf_configured() and not is_gemini_configured():
        return "huggingface"
    return "gemini"
