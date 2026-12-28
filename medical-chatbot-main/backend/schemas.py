"""Pydantic v2 request and response schemas for the MediBot API."""

from __future__ import annotations

import base64
import binascii
from typing import Literal

from pydantic import BaseModel, Field, field_validator

MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class AttachmentItem(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    mime_type: Literal["image/png", "image/jpeg", "image/webp", "application/pdf"]
    data: str = Field(min_length=1)

    @field_validator("data")
    @classmethod
    def validate_base64_size(cls, value: str) -> str:
        raw = value.strip()
        if "," in raw and raw.startswith("data:"):
            raw = raw.split(",", 1)[1]
        try:
            decoded = base64.b64decode(raw, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Attachment data must be valid base64.") from exc
        if len(decoded) > MAX_ATTACHMENT_BYTES:
            raise ValueError("Attachment exceeds maximum allowed size of 10 MB.")
        return raw


class SourceItem(BaseModel):
    source: str
    page: int | str
    excerpt: str
    score: float = Field(ge=0.0, le=1.0)
    retrieval_method: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[HistoryMessage] = Field(default_factory=list)
    provider: Literal["gemini", "huggingface"] | None = None
    model: str | None = None
    api_key: str | None = None
    k: int = Field(default=5, ge=1, le=10)
    retrieval_mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    answer_mode: Literal["assistant", "strict"] = "assistant"
    attachments: list[AttachmentItem] = Field(default_factory=list, max_length=3)


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    follow_ups: list[str]
    provider: str
    model: str
    retrieval_mode: str
    answer_mode: str = "assistant"
    retrieval_ms: int
    latency_ms: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=6, ge=1, le=20)
    retrieval_mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"


class SearchResponse(BaseModel):
    query: str
    retrieval_mode: str
    retrieval_ms: int
    total_indexed_chunks: int
    results: list[SourceItem]


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    total_chunks: int
    indexed_files: list[str]
    default_provider: str
    default_model: str
    gemini_configured: bool
    huggingface_configured: bool
    embedding_model: str
