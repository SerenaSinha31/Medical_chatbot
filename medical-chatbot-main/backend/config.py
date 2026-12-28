"""Configuration and environment helpers for MediBot."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data"
DB_FAISS_PATH = BASE_DIR / "vectorstore" / "db_faiss"
FRONTEND_DIR = BASE_DIR / "frontend"
FRONTEND_DIST_DIR = FRONTEND_DIR / "dist"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_HF_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
DEFAULT_TOP_K = 5
DEFAULT_RETRIEVAL_MODE = "hybrid"


def load_environment() -> None:
    """Load environment variables from .env files without overriding shell vars."""
    load_dotenv(BASE_DIR / ".env", override=False)
    load_dotenv(BASE_DIR.parent / ".env", override=False)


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
