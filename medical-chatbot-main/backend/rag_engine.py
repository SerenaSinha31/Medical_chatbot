"""Hybrid RAG engine: Manifest Lock + FAISS Semantic + BM25 + RRF + BGE Cross-Encoder + Evidence Sufficiency."""

from __future__ import annotations

import json
import math
import os
import pickle
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import faiss  # noqa: E402,F401 - import before torch/transformers to avoid Windows OpenMP DLL clash
import numpy as np  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from backend.config import (  # noqa: E402
    DB_FAISS_PATH,
    get_configured_embedding_model,
    get_evidence_min_score,
    get_reranker_model,
)

_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
_FILLER_PATTERN = re.compile(
    r"\b(?:please|kindly|tell me|give me|explain|describe|what is|what are|how does|how do|purpose of|about)\b",
    re.IGNORECASE,
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Deterministic lowercase medical-aware tokenizer matching ingestion/build_index.py."""
    return _BM25_TOKEN_RE.findall((text or "").lower())


def get_embedding_model(model_name: str | None = None) -> HuggingFaceEmbeddings:
    """Load sentence-transformers embeddings, preferring local cache for fast startup."""
    resolved = model_name or get_configured_embedding_model()
    try:
        return HuggingFaceEmbeddings(
            model_name=resolved,
            model_kwargs={"local_files_only": True},
        )
    except Exception:
        return HuggingFaceEmbeddings(model_name=resolved)


_PRONOUN_RE = re.compile(r"\b(?:it|its|this|that|they|them|those|these)\b", re.IGNORECASE)

_SOURCE_ORIGIN_LABELS: dict[str, str] = {
    "who_guidelines": "WHO",
    "icmr_guidelines": "ICMR",
    "medlineplus_topics": "MedlinePlus",
    "pmc_open_access": "PMC",
    "gale_encyclopedia": "Gale Encyclopedia",
}


def _format_page(meta: dict[str, Any]) -> int | str:
    source_name = str(meta.get("source", "")).lower()
    source_id = str(meta.get("source_id", "")).lower()
    is_pdf = source_name.endswith(".pdf") or source_id == "gale_encyclopedia"
    if not is_pdf:
        return ""
    page = meta.get("page")
    return page + 1 if isinstance(page, int) else ""


def _doc_source_name(meta: dict[str, Any]) -> str:
    return Path(str(meta.get("source", "Unknown"))).name


def _format_source_display_label(meta: dict[str, Any], page: int | str) -> str:
    source_id = str(meta.get("source_id", "")).lower()
    source_file = _doc_source_name(meta)
    origin = _SOURCE_ORIGIN_LABELS.get(source_id)
    if not origin:
        origin = "Gale Encyclopedia" if source_file.lower().endswith(".pdf") else str(meta.get("title", "") or source_file)

    if source_file.lower().endswith(".pdf") or source_id == "gale_encyclopedia":
        return f"{origin} · p. {page}" if page != "" else origin

    topic = Path(source_file).stem
    topic = re.sub(r"_PMC\d+$", "", topic, flags=re.IGNORECASE)
    topic = topic.replace("_", " ").strip().title()
    section = str(meta.get("section", "")).strip()
    if section and section.lower() not in {"general", "introduction", topic.lower()}:
        return f"{origin} · {topic} — {section}"
    return f"{origin} · {topic}"


def validate_index_manifest(
    manifest_path: Path,
    expected_model: str,
    actual_dim: int,
) -> dict[str, Any] | None:
    """Fail fast if index_manifest.json embedding model or dimension mismatches runtime config."""
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_model = str(manifest.get("embedding_model", "")).strip()
    manifest_dim = int(manifest.get("embedding_dim", 0))

    if manifest_model and manifest_model != expected_model:
        raise RuntimeError(
            f"Embedding model mismatch: index '{manifest_path}' was built with '{manifest_model}', "
            f"but runtime is configured for '{expected_model}'. Re-index or update EMBEDDING_MODEL."
        )
    if manifest_dim and manifest_dim != actual_dim:
        raise RuntimeError(
            f"Embedding dimension mismatch: index_manifest.json expects dim={manifest_dim}, "
            f"but FAISS index has dim={actual_dim}."
        )
    return manifest


class MedicalRAGEngine:
    """Hybrid retriever (FAISS + BM25 + RRF + BGE Cross-Encoder) with startup manifest lock."""

    def __init__(
        self,
        db_path: Path = DB_FAISS_PATH,
        embedding_model_name: str | None = None,
        reranker_model_name: str | None = None,
        bm25_path: Path | None = None,
        manifest_path: Path | None = None,
        enable_reranker: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.embedding_model_name = embedding_model_name or get_configured_embedding_model()
        self.reranker_model_name = reranker_model_name or get_reranker_model()
        self.enable_reranker = enable_reranker
        self._reranker: Any = None
        self._reranker_loaded = False

        index_file = self.db_path / "index.faiss"
        if not index_file.exists():
            raise FileNotFoundError(
                f"FAISS vector store not found at '{self.db_path}'. "
                "Run 'python create_memory_for_llm.py' or 'python ingestion/build_index.py' first."
            )

        vectorstore_root = self.db_path.parent
        self.manifest_path = Path(manifest_path) if manifest_path else (vectorstore_root / "index_manifest.json")
        self.bm25_path = Path(bm25_path) if bm25_path else (vectorstore_root / "bm25_index.pkl")

        self.embedding_model = get_embedding_model(self.embedding_model_name)
        self.vectorstore = FAISS.load_local(
            str(self.db_path),
            self.embedding_model,
            allow_dangerous_deserialization=True,
        )

        self.manifest = validate_index_manifest(
            self.manifest_path,
            expected_model=self.embedding_model_name,
            actual_dim=int(self.vectorstore.index.d),
        )
        self.manifest_verified = self.manifest is not None

        self.doc_ids: list[str] = list(self.vectorstore.index_to_docstore_id.values())
        self.doc_id_to_idx: dict[str, int] = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}
        self.documents: list[Document] = [
            self.vectorstore.docstore.search(doc_id) for doc_id in self.doc_ids
        ]
        self.total_chunks = len(self.documents)
        self.indexed_files = sorted(
            {_doc_source_name(doc.metadata or {}) for doc in self.documents}
        )

        self.bm25 = self._load_or_build_bm25()

    def _load_or_build_bm25(self) -> BM25Okapi:
        if self.bm25_path.exists():
            try:
                payload = pickle.loads(self.bm25_path.read_bytes())
                if (
                    isinstance(payload, dict)
                    and payload.get("doc_count") == self.total_chunks
                    and isinstance(payload.get("bm25"), BM25Okapi)
                ):
                    return payload["bm25"]
            except Exception:
                pass
        tokenized = [tokenize_for_bm25(doc.page_content) for doc in self.documents]
        return BM25Okapi(tokenized)

    def get_reranker(self):
        """Lazily load the BGE Cross-Encoder reranker (local cache first)."""
        if not self.enable_reranker:
            return None
        if self._reranker_loaded:
            return self._reranker
        self._reranker_loaded = True
        try:
            from sentence_transformers import CrossEncoder

            try:
                self._reranker = CrossEncoder(self.reranker_model_name, local_files_only=True)
            except Exception:
                self._reranker = CrossEncoder(self.reranker_model_name)
        except Exception:
            self._reranker = None
        return self._reranker

    @staticmethod
    def build_retrieval_query(
        question: str,
        chat_history: list[dict[str, Any]] | None = None,
    ) -> str:
        """Enrich short or pronoun-containing follow-up questions with the prior substantive turn."""
        cleaned = question.strip()
        needs_context = bool(_PRONOUN_RE.search(cleaned)) or len(cleaned.split()) <= 10
        if not chat_history or not needs_context:
            return cleaned

        user_turns = [
            str(m.get("content", "")).strip()
            for m in chat_history
            if m.get("role") == "user" and str(m.get("content", "")).strip()
        ]
        for prev_q in reversed(user_turns[-6:]):
            if prev_q == cleaned:
                continue
            # Prefer an earlier turn that names a concrete condition rather than another pronoun-only follow-up
            if not _PRONOUN_RE.search(prev_q) or len(prev_q.split()) >= 5:
                return f"{prev_q} {cleaned}"
        if user_turns and user_turns[-1] != cleaned:
            return f"{user_turns[-1]} {cleaned}"
        return cleaned

    @classmethod
    def rewrite_query(
        cls,
        question: str,
        chat_history: list[dict[str, Any]] | None = None,
        confirmed_report_values: list[dict[str, Any]] | None = None,
    ) -> str:
        """Context-aware query rewrite combining question, history, and confirmed lab analytes."""
        base = cls.build_retrieval_query(question, chat_history=chat_history)
        if not confirmed_report_values:
            return base

        priority_terms: list[str] = []
        for row in confirmed_report_values:
            analyte = str(row.get("analyte", "")).strip()
            flag = str(row.get("flag", "")).lower()
            if analyte and (flag in {"high", "low", "critical"} or len(priority_terms) < 4):
                if analyte.lower() not in base.lower():
                    priority_terms.append(analyte)
            if len(priority_terms) >= 5:
                break

        if not priority_terms:
            return base
        return f"{base} {' '.join(priority_terms)}".strip()

    @staticmethod
    def _clean_lexical_query(query: str) -> str:
        stripped = _FILLER_PATTERN.sub(" ", query)
        stripped = re.sub(r"\s+", " ", stripped).strip()
        return stripped if len(stripped) >= 3 else query.strip()

    def _find_doc_index(self, doc: Document, fallback: int) -> int:
        doc_id = getattr(doc, "id", None)
        if doc_id and doc_id in self.doc_id_to_idx:
            return self.doc_id_to_idx[doc_id]
        target_page = (doc.metadata or {}).get("page")
        target_prefix = doc.page_content[:100]
        for idx, candidate in enumerate(self.documents):
            if (candidate.metadata or {}).get("page") == target_page and candidate.page_content[:100] == target_prefix:
                return idx
        return fallback

    def _semantic_candidates(self, query: str, top_n: int) -> list[tuple[int, float, Document]]:
        hits = self.vectorstore.similarity_search_with_score(query, k=top_n)
        results: list[tuple[int, float, Document]] = []
        for idx, (doc, dist) in enumerate(hits):
            sim = 1.0 / (1.0 + max(float(dist), 0.0))
            doc_idx = self._find_doc_index(doc, fallback=-(idx + 1))
            results.append((doc_idx, sim, doc))
        return results

    def _keyword_candidates(self, query: str, top_n: int) -> list[tuple[int, float, Document]]:
        cleaned = self._clean_lexical_query(query)
        tokens = tokenize_for_bm25(cleaned)
        if not tokens:
            return []
        scores = np.asarray(self.bm25.get_scores(tokens), dtype=float)
        positive_indices = np.flatnonzero(scores > 0)
        if positive_indices.size == 0:
            return []

        if positive_indices.size > top_n:
            top_local = np.argpartition(scores[positive_indices], -top_n)[-top_n:]
            chosen = positive_indices[top_local]
        else:
            chosen = positive_indices

        chosen = chosen[np.argsort(scores[chosen])[::-1]]
        max_score = float(scores[chosen[0]]) if chosen.size > 0 and scores[chosen[0]] > 0 else 1.0
        return [
            (int(idx), min(1.0, float(scores[idx]) / max_score), self.documents[int(idx)])
            for idx in chosen
        ]

    def _rrf_candidates(self, query: str, pool_n: int = 30) -> list[tuple[Document, float, str]]:
        sem_hits = self._semantic_candidates(query, top_n=pool_n)
        lex_hits = self._keyword_candidates(query, top_n=pool_n)

        rrf_scores: dict[int, float] = {}
        doc_map: dict[int, Document] = {}
        methods_map: dict[int, set[str]] = {}

        for rank, (doc_idx, _, doc) in enumerate(sem_hits, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (0.52 / (45 + rank))
            doc_map[doc_idx] = doc
            methods_map.setdefault(doc_idx, set()).add("semantic")

        for rank, (doc_idx, _, doc) in enumerate(lex_hits, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (0.48 / (45 + rank))
            doc_map[doc_idx] = doc
            methods_map.setdefault(doc_idx, set()).add("keyword")

        if not rrf_scores:
            return []

        max_possible = (0.52 / 46.0) + (0.48 / 46.0)
        sorted_ids = sorted(rrf_scores.keys(), key=lambda idx: rrf_scores[idx], reverse=True)
        ranked: list[tuple[Document, float, str]] = []
        for idx in sorted_ids:
            norm_score = min(1.0, rrf_scores[idx] / max_possible)
            mset = methods_map[idx]
            method = "hybrid" if len(mset) == 2 else next(iter(mset))
            ranked.append((doc_map[idx], norm_score, method))
        return ranked

    def _rerank_candidates(
        self,
        query: str,
        candidates: list[tuple[Document, float, str]],
        top_n: int = 30,
    ) -> list[tuple[Document, float, str]]:
        pool = candidates[:top_n]
        reranker = self.get_reranker()
        if reranker is None or not pool:
            return pool

        pairs = [(query, doc.page_content) for doc, _, _ in pool]
        raw_logits = reranker.predict(pairs)
        reranked: list[tuple[Document, float, str]] = []
        for (doc, _, _), logit in zip(pool, raw_logits):
            prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(logit)))))
            reranked.append((doc, prob, "hybrid_rerank"))

        reranked.sort(key=lambda item: item[1], reverse=True)
        return reranked

    def retrieve(
        self,
        question: str,
        chat_history: list[dict[str, Any]] | None = None,
        k: int = 5,
        mode: str = "hybrid_rerank",
        confirmed_report_values: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k deduplicated chunks with normalized relevance scores and provenance."""
        query = self.rewrite_query(
            question,
            chat_history=chat_history,
            confirmed_report_values=confirmed_report_values,
        )
        if not query:
            return []

        if mode == "semantic":
            candidates = self._semantic_candidates(query, top_n=max(k * 2, 10))
            return self._deduplicate_and_format(
                [(doc, score, "semantic") for _, score, doc in candidates],
                k=k,
            )

        if mode == "keyword":
            candidates = self._keyword_candidates(query, top_n=max(k * 2, 10))
            return self._deduplicate_and_format(
                [(doc, score, "keyword") for _, score, doc in candidates],
                k=k,
            )

        pool_n = max(k * 6, 30)
        fused = self._rrf_candidates(query, pool_n=pool_n)
        if mode == "hybrid_rerank":
            reranked = self._rerank_candidates(query, fused, top_n=30)
            return self._deduplicate_and_format(reranked, k=k)

        return self._deduplicate_and_format(fused, k=k)

    @staticmethod
    def _deduplicate_and_format(
        ranked: list[tuple[Document, float, str]],
        k: int,
    ) -> list[dict[str, Any]]:
        seen_prefixes: set[str] = set()
        results: list[dict[str, Any]] = []
        for doc, score, method in ranked:
            excerpt = doc.page_content.strip()
            prefix = re.sub(r"\s+", " ", excerpt[:120].lower())
            if not excerpt or prefix in seen_prefixes:
                continue
            seen_prefixes.add(prefix)
            meta = doc.metadata or {}
            page_val = _format_page(meta)
            results.append(
                {
                    "document": doc,
                    "source": _doc_source_name(meta),
                    "page": page_val,
                    "excerpt": excerpt,
                    "score": round(max(0.0, min(1.0, float(score))), 4),
                    "retrieval_method": method,
                    "title": str(meta.get("title", "")),
                    "section": str(meta.get("section", "")),
                    "date": str(meta.get("date", "")),
                    "url": str(meta.get("url", "")),
                    "licence": str(meta.get("licence", "")),
                    "citation_id": f"S{len(results) + 1}",
                    "display_label": _format_source_display_label(meta, page_val),
                }
            )
            if len(results) >= k:
                break
        return results

    @staticmethod
    def check_evidence_sufficiency(
        results: list[dict[str, Any]],
        mode: str = "hybrid_rerank",
        min_score: float | None = None,
    ) -> dict[str, Any]:
        """Check whether retrieved passages clear the minimum evidence threshold."""
        if not results:
            return {
                "sufficient": False,
                "top_score": 0.0,
                "threshold": min_score or get_evidence_min_score(),
                "reason": "No passages were retrieved from the medical knowledge base.",
            }

        has_rerank = any(r.get("retrieval_method") == "hybrid_rerank" for r in results)
        threshold = (
            min_score
            if min_score is not None
            else (get_evidence_min_score() if (mode == "hybrid_rerank" and has_rerank) else 0.15)
        )
        top_score = max(float(r.get("score", 0.0)) for r in results)
        sufficient = top_score >= threshold
        reason = (
            f"Top evidence score {top_score:.3f} >= {threshold:.3f}."
            if sufficient
            else f"Weak evidence: top score {top_score:.3f} is below threshold {threshold:.3f}."
        )
        return {
            "sufficient": sufficient,
            "top_score": round(top_score, 4),
            "threshold": round(threshold, 4),
            "reason": reason,
        }

    @staticmethod
    def format_context(results: list[dict[str, Any]]) -> str:
        if not results:
            return "No relevant excerpts found."
        blocks = [
            f"[{item.get('citation_id') or f'S{idx}'} | {item.get('display_label') or item['source']}]\n{item['excerpt']}"
            for idx, item in enumerate(results, start=1)
        ]
        return "\n\n".join(blocks)

    @classmethod
    def build_rag_prompt(
        cls,
        question: str,
        results: list[dict[str, Any]],
        chat_history: list[dict[str, Any]] | None = None,
    ) -> str:
        sections: list[str] = []
        if chat_history:
            history_lines: list[str] = []
            for msg in chat_history[-6:]:
                role = "User" if msg.get("role") == "user" else "Assistant"
                content = str(msg.get("content", "")).strip()
                if content:
                    history_lines.append(f"{role}: {content}")
            if history_lines:
                sections.append("Conversation History:\n" + "\n".join(history_lines))

        sections.append("Reference Context:\n" + cls.format_context(results))
        sections.append(f"Current Question:\n{question.strip()}")
        return "\n\n".join(sections)

    @staticmethod
    def suggest_follow_ups(question: str, results: list[dict[str, Any]]) -> list[str]:
        """Generate 3 relevant clinical follow-up questions with zero extra LLM latency."""
        q_lower = question.lower()
        topic = ""
        for item in results[:2]:
            lines = [ln.strip() for ln in item["excerpt"].splitlines() if ln.strip()]
            for ln in lines[:2]:
                if 3 <= len(ln) <= 45 and ln.istitle():
                    topic = ln
                    break
            if topic:
                break

        subject = topic or "this condition"
        candidates = [
            f"What are the common symptoms and causes of {subject}?",
            f"What treatments or medications are used for {subject}?",
            f"How is {subject} diagnosed and what are potential side effects?",
            f"When should a patient seek medical attention for {subject}?",
        ]
        filtered = [c for c in candidates if not any(w in q_lower for w in ["symptom", "cause"] if w in c.lower())]
        return (filtered if len(filtered) >= 3 else candidates)[:3]
