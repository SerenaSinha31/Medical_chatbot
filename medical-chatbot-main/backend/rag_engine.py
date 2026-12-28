"""Hybrid RAG engine combining FAISS semantic search with TF-IDF lexical search and RRF."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.config import DB_FAISS_PATH, EMBEDDING_MODEL_NAME

_FILLER_PATTERN = re.compile(
    r"\b(?:please|kindly|tell me|give me|explain|describe|what is|what are|how does|how do|purpose of|about)\b",
    re.IGNORECASE,
)


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Load the sentence-transformers embedding model, preferring local cache for fast startup."""
    try:
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"local_files_only": True},
        )
    except Exception:
        return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def _format_page(meta: dict[str, Any]) -> int | str:
    page = meta.get("page")
    return page + 1 if isinstance(page, int) else "N/A"


def _doc_source_name(meta: dict[str, Any]) -> str:
    return Path(str(meta.get("source", "Unknown"))).name


class MedicalRAGEngine:
    """In-memory hybrid retriever over the medical encyclopedia FAISS index."""

    def __init__(self, db_path: Path = DB_FAISS_PATH) -> None:
        self.db_path = Path(db_path)
        index_file = self.db_path / "index.faiss"
        if not index_file.exists():
            raise FileNotFoundError(
                f"FAISS vector store not found at '{self.db_path}'. "
                "Run 'python create_memory_for_llm.py' to build it first."
            )

        self.embedding_model = get_embedding_model()
        self.vectorstore = FAISS.load_local(
            str(self.db_path),
            self.embedding_model,
            allow_dangerous_deserialization=True,
        )

        self.doc_ids: list[str] = list(self.vectorstore.index_to_docstore_id.values())
        self.doc_id_to_idx: dict[str, int] = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}
        self.documents: list[Document] = [
            self.vectorstore.docstore.search(doc_id) for doc_id in self.doc_ids
        ]
        self.total_chunks = len(self.documents)
        self.indexed_files = sorted(
            {_doc_source_name(doc.metadata or {}) for doc in self.documents}
        )

        texts = [doc.page_content for doc in self.documents]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=50000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

    @staticmethod
    def build_retrieval_query(
        question: str,
        chat_history: list[dict[str, Any]] | None = None,
    ) -> str:
        """Enrich short follow-up questions with the previous user turn."""
        cleaned = question.strip()
        if not chat_history or len(cleaned.split()) > 8:
            return cleaned

        for msg in reversed(chat_history):
            if msg.get("role") == "user" and msg.get("content"):
                prev_q = str(msg["content"]).strip()
                if prev_q and prev_q != cleaned:
                    return f"{prev_q} {cleaned}"
                break
        return cleaned

    @staticmethod
    def _clean_lexical_query(query: str) -> str:
        stripped = _FILLER_PATTERN.sub(" ", query)
        stripped = re.sub(r"\s+", " ", stripped).strip()
        return stripped if len(stripped) >= 3 else query.strip()

    def _semantic_candidates(self, query: str, top_n: int) -> list[tuple[int, float, Document]]:
        hits = self.vectorstore.similarity_search_with_score(query, k=top_n)
        results: list[tuple[int, float, Document]] = []
        for idx, (doc, dist) in enumerate(hits):
            sim = 1.0 / (1.0 + max(float(dist), 0.0))
            doc_idx = self._find_doc_index(doc, fallback=-(idx + 1))
            results.append((doc_idx, sim, doc))
        return results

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

    def _keyword_candidates(self, query: str, top_n: int) -> list[tuple[int, float, Document]]:
        cleaned = self._clean_lexical_query(query)
        q_vec = self.vectorizer.transform([cleaned])
        scores = (self.tfidf_matrix @ q_vec.T).toarray().ravel()
        positive_indices = np.flatnonzero(scores > 0)
        if positive_indices.size == 0:
            return []

        if positive_indices.size > top_n:
            top_local = np.argpartition(scores[positive_indices], -top_n)[-top_n:]
            chosen = positive_indices[top_local]
        else:
            chosen = positive_indices

        chosen = chosen[np.argsort(scores[chosen])[::-1]]
        return [(int(idx), float(scores[idx]), self.documents[int(idx)]) for idx in chosen]

    def retrieve(
        self,
        question: str,
        chat_history: list[dict[str, Any]] | None = None,
        k: int = 5,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        """Retrieve top-k deduplicated chunks with normalized relevance scores."""
        query = self.build_retrieval_query(question, chat_history=chat_history)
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

        # Hybrid: FAISS semantic + TF-IDF lexical fused via Reciprocal Rank Fusion
        pool_n = max(k * 5, 25)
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

        return self._deduplicate_and_format(ranked, k=k)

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
            results.append(
                {
                    "document": doc,
                    "source": _doc_source_name(meta),
                    "page": _format_page(meta),
                    "excerpt": excerpt,
                    "score": round(max(0.0, min(1.0, float(score))), 4),
                    "retrieval_method": method,
                }
            )
            if len(results) >= k:
                break
        return results

    @staticmethod
    def format_context(results: list[dict[str, Any]]) -> str:
        if not results:
            return "No relevant excerpts found."
        blocks = [
            f"[Source {idx}: {item['source']}, p. {item['page']}]\n{item['excerpt']}"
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
