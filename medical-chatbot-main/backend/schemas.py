"""Pydantic v2 request and response schemas for the MediBot API."""

from __future__ import annotations

import base64
import binascii
from typing import Any, Literal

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


class LabValueItem(BaseModel):
    analyte: str = Field(min_length=1, max_length=120)
    value: str = Field(default="", max_length=120)
    unit: str = Field(default="", max_length=60)
    reference_range: str = Field(default="", max_length=120)
    flag: Literal["normal", "high", "low", "critical", "unknown"] = "unknown"
    notes: str = Field(default="", max_length=300)


class ReportExtractRequest(BaseModel):
    attachment: AttachmentItem
    consent_accepted: bool = False
    api_key: str | None = None
    model: str | None = None


class ReportExtractResponse(BaseModel):
    report_id: str
    filename: str
    summary: str
    values: list[LabValueItem]
    extraction_ms: int
    privacy_note: str


class ReportDeleteResponse(BaseModel):
    deleted: bool
    report_id: str


class SourceItem(BaseModel):
    source: str
    page: int | str
    excerpt: str
    score: float = Field(ge=0.0, le=1.0)
    retrieval_method: str
    title: str = ""
    section: str = ""
    date: str = ""
    url: str = ""
    licence: str = ""
    citation_id: str = ""
    display_label: str = ""


class ClaimVerdictItem(BaseModel):
    claim: str
    status: str
    supporting_pages: list[int] = Field(default_factory=list)
    evidence_quote: str = ""


class VerificationSummary(BaseModel):
    checked: bool = False
    passed: bool = False
    all_claims_supported: bool = False
    retried: bool = False
    declined: bool = False
    label: str = ""
    invalid_cited_pages: list[int] = Field(default_factory=list)
    claims: list[ClaimVerdictItem] = Field(default_factory=list)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[HistoryMessage] = Field(default_factory=list)
    provider: Literal["gemini", "huggingface"] | None = None
    model: str | None = None
    api_key: str | None = None
    k: int = Field(default=5, ge=1, le=10)
    retrieval_mode: Literal["hybrid_rerank", "hybrid", "semantic", "keyword"] = "hybrid"
    answer_mode: Literal["assistant", "strict"] = "strict"
    verify_citations: bool = True
    attachments: list[AttachmentItem] = Field(default_factory=list, max_length=3)
    consent_accepted: bool = False
    report_id: str | None = None
    confirmed_report_values: list[LabValueItem] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    follow_ups: list[str]
    provider: str
    model: str
    retrieval_mode: str
    answer_mode: str = "strict"
    safety_status: Literal["safe", "urgent_medical", "crisis"] = "safe"
    triage_status: Literal["medical", "emergency", "crisis", "out_of_scope", "uncertain", "triage_error"] | None = None
    unrecognized_units: list[str] = Field(default_factory=list)
    verification: VerificationSummary | None = None
    retrieval_ms: int
    latency_ms: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=6, ge=1, le=20)
    retrieval_mode: Literal["hybrid_rerank", "hybrid", "semantic", "keyword"] = "hybrid"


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
    reranker_model: str = ""
    manifest_verified: bool = False
    indexed_sources: list[dict[str, Any]] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    message_id: str = Field(min_length=1, max_length=128)
    rating: Literal["up", "down"]
    reason: Literal[
        "helpful",
        "inaccurate",
        "missing_citation",
        "unclear",
        "safety_concern",
        "other",
    ] | None = None


class FeedbackResponse(BaseModel):
    recorded: bool
    message_id: str
    rating: Literal["up", "down"]


class MetricsResponse(BaseModel):
    uptime_seconds: float
    total_requests: int
    safety: dict[str, int]
    claim_verification: dict[str, int]
    latency_ms: dict[str, float]
    feedback: dict[str, Any]
    source_versions: list[dict[str, Any]]
    index_manifest: dict[str, Any]


class EvalSummaryResponse(BaseModel):
    latest: dict[str, Any] | None = None
    baseline: dict[str, Any] | None = None
    available_runs: list[str] = Field(default_factory=list)
