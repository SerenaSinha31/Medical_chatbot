"""Offline multi-source ingestion pipeline: Licence Validation -> Docling -> Cleaning -> Section-Aware Chunking -> FAISS + BM25 + index_manifest.json."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import faiss  # noqa: E402,F401 - load before torch to prevent Windows OpenMP DLL clash

from langchain_community.document_loaders import PyPDFLoader  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ingestion.validate_sources import ValidatedSource, validate_manifest  # noqa: E402

DEFAULT_MANIFEST_PATH = BASE_DIR / "ingestion" / "sources_manifest.yaml"
DEFAULT_VECTORSTORE_DIR = BASE_DIR / "vectorstore"
DEFAULT_DB_FAISS_PATH = DEFAULT_VECTORSTORE_DIR / "db_faiss"
DEFAULT_BM25_PATH = DEFAULT_VECTORSTORE_DIR / "bm25_index.pkl"
DEFAULT_INDEX_MANIFEST_PATH = DEFAULT_VECTORSTORE_DIR / "index_manifest.json"
DEFAULT_FULL_EMBEDDING_MODEL = "BAAI/bge-m3"
EXISTING_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)


def tokenize_for_bm25(text: str) -> list[str]:
    """Deterministic lowercase medical-aware tokenizer shared between indexing and retrieval."""
    return _BM25_TOKEN_RE.findall((text or "").lower())


def clean_medical_text(text: str) -> str:
    """De-hyphenate line breaks, strip running encyclopedia headers, and normalize whitespace."""
    cleaned = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"([a-zA-Z])-\n([a-zA-Z])", r"\1\2", cleaned)
    cleaned = re.sub(r"(?im)^.*GALE\s+ENCYCLOPEDIA\s+OF\s+MEDICINE.*$", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def parse_document(file_path: Path, parser: str = "docling") -> list[dict[str, Any]]:
    """Parse PDF/Markdown/Text/HTML into page/section records."""
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return [{"page": 1, "text": file_path.read_text(encoding="utf-8", errors="ignore")}]

    if parser == "docling":
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(str(file_path))
        md_text = result.document.export_to_markdown()
        return [{"page": 1, "text": md_text}]

    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
        pages = loader.load()
        return [
            {"page": int((p.metadata or {}).get("page", idx)) + 1, "text": p.page_content}
            for idx, p in enumerate(pages)
        ]

    return [{"page": 1, "text": file_path.read_text(encoding="utf-8", errors="ignore")}]


def _split_by_headings(text: str) -> list[tuple[str, str]]:
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("General", text)]

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("Introduction", preamble))

    for idx, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((heading, f"{heading}\n\n{body}"))
    return sections


def section_aware_chunk(
    pages: list[dict[str, Any]],
    source: ValidatedSource,
    file_path: Path,
    chunk_size: int = 600,
    chunk_overlap: int = 80,
) -> list[Document]:
    """Clean text, split on section headings, and chunk with rich provenance metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks: list[Document] = []
    for record in pages:
        cleaned = clean_medical_text(record.get("text", ""))
        if not cleaned:
            continue
        page_num = record.get("page", 0)
        for section_name, section_text in _split_by_headings(cleaned):
            for part in splitter.split_text(section_text):
                part_clean = part.strip()
                if not part_clean:
                    continue
                chunks.append(
                    Document(
                        page_content=part_clean,
                        metadata={
                            "title": source.title,
                            "source": file_path.name,
                            "source_id": source.source_id,
                            "date": source.publication_date,
                            "url": source.url,
                            "licence": source.licence,
                            "section": section_name,
                            "page": page_num,
                        },
                    )
                )
    return chunks


def build_bm25_index(documents: list[Document], output_path: Path) -> None:
    """Build and pickle a BM25Okapi index aligned with FAISS document order."""
    tokenized_corpus = [tokenize_for_bm25(doc.page_content) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as fh:
        pickle.dump(
            {
                "bm25": bm25,
                "doc_count": len(documents),
                "tokenizer": "medical_alnum_v1",
            },
            fh,
        )


def write_index_manifest(
    output_path: Path,
    embedding_model: str,
    embedding_dim: int,
    chunk_count: int,
    sources_info: list[dict[str, Any]],
    bm25_filename: str = "bm25_index.pkl",
) -> dict[str, Any]:
    """Write vectorstore/index_manifest.json locking embedding model, dimension, and source versions."""
    manifest = {
        "schema_version": 1,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": embedding_model,
        "embedding_dim": embedding_dim,
        "bm25_index_file": bm25_filename,
        "chunk_count": chunk_count,
        "sources": sources_info,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_embeddings(embedding_model: str) -> HuggingFaceEmbeddings:
    try:
        return HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"local_files_only": True},
        )
    except Exception:
        return HuggingFaceEmbeddings(model_name=embedding_model)


def build_full_index(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    base_dir: Path = BASE_DIR,
    vectorstore_dir: Path = DEFAULT_VECTORSTORE_DIR,
    embedding_model: str = DEFAULT_FULL_EMBEDDING_MODEL,
    parser: str = "docling",
    chunk_size: int = 600,
    chunk_overlap: int = 80,
) -> dict[str, Any]:
    """Run full multi-source ingestion: validate -> parse -> clean -> chunk -> FAISS + BM25 + manifest."""
    validated_sources = validate_manifest(manifest_path, base_dir)
    all_docs: list[Document] = []
    sources_info: list[dict[str, Any]] = []

    for src in validated_sources:
        src_chunks = 0
        for file_path in src.files:
            pages = parse_document(file_path, parser=parser)
            chunks = section_aware_chunk(
                pages,
                src,
                file_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            all_docs.extend(chunks)
            src_chunks += len(chunks)

        sources_info.append(
            {
                "source_id": src.source_id,
                "title": src.title,
                "licence": src.licence,
                "url": src.url,
                "publication_date": src.publication_date,
                "file_count": len(src.files),
                "file_hashes": src.file_hashes,
                "chunk_count": src_chunks,
            }
        )

    if not all_docs:
        raise RuntimeError("No documents were parsed from any source in sources_manifest.yaml.")

    embeddings = _load_embeddings(embedding_model)
    db = FAISS.from_documents(all_docs, embeddings)
    db_faiss_dir = vectorstore_dir / "db_faiss"
    db_faiss_dir.mkdir(parents=True, exist_ok=True)
    db.save_local(str(db_faiss_dir))

    bm25_path = vectorstore_dir / "bm25_index.pkl"
    build_bm25_index(all_docs, bm25_path)

    manifest = write_index_manifest(
        output_path=vectorstore_dir / "index_manifest.json",
        embedding_model=embedding_model,
        embedding_dim=int(db.index.d),
        chunk_count=len(all_docs),
        sources_info=sources_info,
        bm25_filename=bm25_path.name,
    )
    return manifest


def sync_existing_faiss_index(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    base_dir: Path = BASE_DIR,
    db_path: Path = DEFAULT_DB_FAISS_PATH,
    bm25_path: Path = DEFAULT_BM25_PATH,
    manifest_out_path: Path = DEFAULT_INDEX_MANIFEST_PATH,
    embedding_model: str = EXISTING_EMBEDDING_MODEL,
) -> dict[str, Any]:
    """Generate bm25_index.pkl and index_manifest.json for the existing pre-built FAISS index."""
    validated_sources = validate_manifest(manifest_path, base_dir)
    embeddings = _load_embeddings(embedding_model)
    db = FAISS.load_local(str(db_path), embeddings, allow_dangerous_deserialization=True)
    doc_ids = list(db.index_to_docstore_id.values())
    documents = [db.docstore.search(doc_id) for doc_id in doc_ids]

    build_bm25_index(documents, bm25_path)

    sources_info = [
        {
            "source_id": src.source_id,
            "title": src.title,
            "licence": src.licence,
            "url": src.url,
            "publication_date": src.publication_date,
            "file_count": len(src.files),
            "file_hashes": src.file_hashes,
            "chunk_count": len(documents) if src.source_id == "gale_encyclopedia" else 0,
        }
        for src in validated_sources
    ]

    return write_index_manifest(
        output_path=manifest_out_path,
        embedding_model=embedding_model,
        embedding_dim=int(db.index.d),
        chunk_count=len(documents),
        sources_info=sources_info,
        bm25_filename=bm25_path.name,
    )


def merge_new_sources_into_index(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    base_dir: Path = BASE_DIR,
    vectorstore_dir: Path = DEFAULT_VECTORSTORE_DIR,
    embedding_model: str = EXISTING_EMBEDDING_MODEL,
    parser: str = "docling",
    chunk_size: int = 600,
    chunk_overlap: int = 80,
) -> dict[str, Any]:
    """Idempotently merge non-Gale validated sources with pre-embedded Gale Encyclopedia chunks."""
    validated_sources = validate_manifest(manifest_path, base_dir)
    gale_src = next((s for s in validated_sources if s.source_id == "gale_encyclopedia"), None)
    embeddings = _load_embeddings(embedding_model)

    db_faiss_dir = vectorstore_dir / "db_faiss"
    existing_db = FAISS.load_local(str(db_faiss_dir), embeddings, allow_dangerous_deserialization=True)

    gale_docs: list[Document] = []
    gale_text_embeddings: list[tuple[str, list[float]]] = []
    gale_metadatas: list[dict[str, Any]] = []

    for idx_pos, doc_id in sorted(existing_db.index_to_docstore_id.items()):
        doc = existing_db.docstore.search(doc_id)
        if not isinstance(doc, Document):
            continue
        meta = dict(doc.metadata or {})
        src_id = meta.get("source_id")
        if src_id not in (None, "", "gale_encyclopedia"):
            continue

        if gale_src is not None:
            meta.setdefault("source_id", gale_src.source_id)
            meta.setdefault("title", gale_src.title)
            meta.setdefault("licence", gale_src.licence)
            meta.setdefault("url", gale_src.url)
            meta.setdefault("date", gale_src.publication_date)

        vec = existing_db.index.reconstruct(int(idx_pos)).tolist()
        gale_docs.append(Document(page_content=doc.page_content, metadata=meta))
        gale_text_embeddings.append((doc.page_content, vec))
        gale_metadatas.append(meta)

    new_docs: list[Document] = []
    sources_info: list[dict[str, Any]] = []

    for src in validated_sources:
        if src.source_id == "gale_encyclopedia":
            sources_info.append(
                {
                    "source_id": src.source_id,
                    "title": src.title,
                    "licence": src.licence,
                    "url": src.url,
                    "publication_date": src.publication_date,
                    "file_count": len(src.files),
                    "file_hashes": src.file_hashes,
                    "chunk_count": len(gale_docs),
                }
            )
            continue

        src_chunks = 0
        for file_path in src.files:
            try:
                pages = parse_document(file_path, parser=parser)
            except Exception:
                pages = parse_document(file_path, parser="pypdf")
            chunks = section_aware_chunk(
                pages,
                src,
                file_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            new_docs.extend(chunks)
            src_chunks += len(chunks)

        sources_info.append(
            {
                "source_id": src.source_id,
                "title": src.title,
                "licence": src.licence,
                "url": src.url,
                "publication_date": src.publication_date,
                "file_count": len(src.files),
                "file_hashes": src.file_hashes,
                "chunk_count": src_chunks,
            }
        )

    merged_db = FAISS.from_embeddings(gale_text_embeddings, embeddings, metadatas=gale_metadatas)
    if new_docs:
        merged_db.add_documents(new_docs)
    merged_db.save_local(str(db_faiss_dir))

    all_docs = gale_docs + new_docs
    bm25_path = vectorstore_dir / "bm25_index.pkl"
    build_bm25_index(all_docs, bm25_path)

    return write_index_manifest(
        output_path=vectorstore_dir / "index_manifest.json",
        embedding_model=embedding_model,
        embedding_dim=int(merged_db.index.d),
        chunk_count=len(all_docs),
        sources_info=sources_info,
        bm25_filename=bm25_path.name,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="MediBot EvidenceLens offline knowledge pipeline.")
    parser.add_argument(
        "--sync-existing-index",
        action="store_true",
        help="Build bm25_index.pkl and index_manifest.json for the existing FAISS index.",
    )
    parser.add_argument(
        "--merge-existing-gale",
        action="store_true",
        help="Idempotently merge non-Gale sources into existing pre-embedded Gale FAISS index.",
    )
    parser.add_argument(
        "--parser",
        choices=["docling", "pypdf"],
        default="docling",
        help="PDF parser for full builds (default: docling).",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_FULL_EMBEDDING_MODEL,
        help="Embedding model for full builds (default: BAAI/bge-m3).",
    )
    args = parser.parse_args()

    if args.sync_existing_index:
        manifest = sync_existing_faiss_index()
        print(
            f"SYNC_OK chunks={manifest['chunk_count']} dim={manifest['embedding_dim']} "
            f"model={manifest['embedding_model']}"
        )
    elif args.merge_existing_gale:
        manifest = merge_new_sources_into_index(parser=args.parser)
        print(
            f"MERGE_OK chunks={manifest['chunk_count']} dim={manifest['embedding_dim']} "
            f"model={manifest['embedding_model']}"
        )
    else:
        manifest = build_full_index(
            embedding_model=args.embedding_model,
            parser=args.parser,
        )
        print(
            f"BUILD_OK chunks={manifest['chunk_count']} dim={manifest['embedding_dim']} "
            f"model={manifest['embedding_model']}"
        )


if __name__ == "__main__":
    main()
