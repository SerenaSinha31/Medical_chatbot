"""Pytest suite for Phase 3: source/licence validation, Docling, cleaning, section chunking, BM25, and manifest."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ingestion.build_index import (  # noqa: E402
    DEFAULT_BM25_PATH,
    DEFAULT_INDEX_MANIFEST_PATH,
    build_full_index,
    clean_medical_text,
    section_aware_chunk,
    tokenize_for_bm25,
)
from ingestion.validate_sources import ValidatedSource, validate_manifest  # noqa: E402


def test_manifest_validation_rejects_disallowed_or_missing_licence(tmp_path: Path) -> None:
    bad_manifest = tmp_path / "sources_manifest.yaml"
    bad_manifest.write_text(
        """
allowed_licences:
  - "CC BY 4.0"
sources:
  - source_id: "bad_src"
    title: "Proprietary Textbook"
    path: "data/book.pdf"
    licence: "All Rights Reserved"
    url: "https://example.com"
    publication_date: "2024"
    allowed_for_rag: true
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disallowed licence"):
        validate_manifest(bad_manifest, tmp_path)

    blocked_manifest = tmp_path / "blocked_manifest.yaml"
    blocked_manifest.write_text(
        """
allowed_licences:
  - "CC BY 4.0"
sources:
  - source_id: "blocked_src"
    title: "Blocked Source"
    path: "data/book.pdf"
    licence: "CC BY 4.0"
    url: "https://example.com"
    publication_date: "2024"
    allowed_for_rag: false
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="allowed_for_rag=false"):
        validate_manifest(blocked_manifest, tmp_path)


def test_clean_medical_text_and_section_aware_chunking_preserves_metadata(tmp_path: Path) -> None:
    raw = (
        "GALE ENCYCLOPEDIA OF MEDICINE 2\n"
        "42\n"
        "# Hypothyroidism\n"
        "Hypothyroidism is a com-\nmon endocrine disorder.\n\n"
        "## Treatment\n"
        "Levothyroxine replaces missing thyroid hormone."
    )
    cleaned = clean_medical_text(raw)
    assert "GALE ENCYCLOPEDIA" not in cleaned
    assert "common endocrine disorder" in cleaned

    src = ValidatedSource(
        source_id="who_test",
        title="WHO Clinical Guide",
        licence="CC BY-NC-SA 3.0 IGO",
        url="https://www.who.int/test",
        publication_date="2024",
        files=[tmp_path / "guide.md"],
        file_hashes={},
    )
    chunks = section_aware_chunk(
        [{"page": 3, "text": raw}],
        source=src,
        file_path=tmp_path / "guide.md",
        chunk_size=120,
        chunk_overlap=20,
    )
    assert len(chunks) >= 2
    sections = {c.metadata["section"] for c in chunks}
    assert "Hypothyroidism" in sections
    assert "Treatment" in sections
    for c in chunks:
        assert c.metadata["title"] == "WHO Clinical Guide"
        assert c.metadata["licence"] == "CC BY-NC-SA 3.0 IGO"
        assert c.metadata["url"] == "https://www.who.int/test"
        assert c.metadata["date"] == "2024"
        assert c.metadata["page"] == 3


def test_docling_import_and_markdown_conversion_available() -> None:
    from docling.document_converter import DocumentConverter

    assert DocumentConverter is not None


def test_full_pipeline_builds_faiss_bm25_and_manifest_in_tmp_dir(tmp_path: Path) -> None:
    who_dir = tmp_path / "sources" / "who"
    who_dir.mkdir(parents=True)
    (who_dir / "thyroid.md").write_text(
        "# Thyroid Disorders\n"
        "Hypothyroidism occurs when the thyroid gland produces too little hormone.\n\n"
        "## Medications\n"
        "Levothyroxine is the standard hormone replacement therapy.\n\n"
        "## Diabetes\n"
        "Type 2 diabetes involves insulin resistance.\n\n"
        "## Hypertension\n"
        "Blood pressure management includes dietary sodium reduction.\n",
        encoding="utf-8",
    )

    manifest_yaml = tmp_path / "sources_manifest.yaml"
    manifest_yaml.write_text(
        """
allowed_licences:
  - "CC BY-NC-SA 3.0 IGO"
sources:
  - source_id: "who_guidelines"
    title: "WHO Guidelines"
    path: "sources/who"
    licence: "CC BY-NC-SA 3.0 IGO"
    url: "https://www.who.int"
    publication_date: "2024"
    allowed_for_rag: true
""",
        encoding="utf-8",
    )

    vs_dir = tmp_path / "vectorstore"
    manifest = build_full_index(
        manifest_path=manifest_yaml,
        base_dir=tmp_path,
        vectorstore_dir=vs_dir,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        parser="docling",
    )

    assert manifest["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert manifest["embedding_dim"] == 384
    assert manifest["chunk_count"] >= 2
    assert (vs_dir / "db_faiss" / "index.faiss").exists()
    assert (vs_dir / "bm25_index.pkl").exists()
    assert (vs_dir / "index_manifest.json").exists()

    bm25_payload = pickle.loads((vs_dir / "bm25_index.pkl").read_bytes())
    scores = bm25_payload["bm25"].get_scores(tokenize_for_bm25("levothyroxine replacement"))
    assert len(scores) == manifest["chunk_count"]
    assert max(scores) > 0


def test_synced_vectorstore_manifest_and_bm25_files_exist() -> None:
    assert DEFAULT_INDEX_MANIFEST_PATH.exists(), "Run ingestion/build_index.py --sync-existing-index"
    assert DEFAULT_BM25_PATH.exists(), "Run ingestion/build_index.py --sync-existing-index"

    manifest = json.loads(DEFAULT_INDEX_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert manifest["embedding_dim"] == 384
    assert manifest["chunk_count"] >= 7079

    non_gale_chunks = sum(
        s.get("chunk_count", 0)
        for s in manifest.get("sources", [])
        if s.get("source_id") != "gale_encyclopedia"
    )
    assert non_gale_chunks > 0

    bm25_payload = pickle.loads(DEFAULT_BM25_PATH.read_bytes())
    assert bm25_payload["doc_count"] == manifest["chunk_count"]
