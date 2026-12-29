"""Source and licence validation for multi-source medical RAG ingestion."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".html", ".htm"}
REQUIRED_FIELDS = ("source_id", "title", "path", "licence", "url", "publication_date", "allowed_for_rag")


@dataclass
class ValidatedSource:
    source_id: str
    title: str
    licence: str
    url: str
    publication_date: str
    files: list[Path]
    file_hashes: dict[str, str]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_source_files(raw_path: str, base_dir: Path) -> list[Path]:
    target = Path(raw_path)
    if not target.is_absolute():
        target = base_dir / target
    if not target.exists():
        return []
    if target.is_file():
        return [target] if target.suffix.lower() in SUPPORTED_EXTENSIONS else []
    files = [
        p
        for p in sorted(target.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and p.name.lower() != "readme.md"
    ]
    return files


def validate_manifest(manifest_path: Path, base_dir: Path) -> list[ValidatedSource]:
    """Load and strictly validate source licences, metadata, and files from sources_manifest.yaml."""
    raw: dict[str, Any] = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    allowed_licences = set(raw.get("allowed_licences") or [])
    if not allowed_licences:
        raise ValueError("sources_manifest.yaml must define a non-empty 'allowed_licences' list.")

    entries = raw.get("sources") or []
    if not isinstance(entries, list) or not entries:
        raise ValueError("sources_manifest.yaml must define at least one entry under 'sources'.")

    validated: list[ValidatedSource] = []
    seen_ids: set[str] = set()

    for entry in entries:
        for field_name in REQUIRED_FIELDS:
            if field_name not in entry or entry[field_name] in (None, ""):
                raise ValueError(f"Source entry missing required field '{field_name}': {entry}")

        source_id = str(entry["source_id"]).strip()
        if source_id in seen_ids:
            raise ValueError(f"Duplicate source_id '{source_id}' in manifest.")
        seen_ids.add(source_id)

        if not bool(entry["allowed_for_rag"]):
            raise ValueError(f"Source '{source_id}' has allowed_for_rag=false and cannot be ingested.")

        licence = str(entry["licence"]).strip()
        if licence not in allowed_licences:
            raise ValueError(
                f"Source '{source_id}' has disallowed licence '{licence}'. Allowed: {sorted(allowed_licences)}"
            )

        files = _resolve_source_files(str(entry["path"]), base_dir)
        hashes = {str(f.relative_to(base_dir)).replace("\\", "/"): compute_sha256(f) for f in files}

        validated.append(
            ValidatedSource(
                source_id=source_id,
                title=str(entry["title"]).strip(),
                licence=licence,
                url=str(entry["url"]).strip(),
                publication_date=str(entry["publication_date"]).strip(),
                files=files,
                file_hashes=hashes,
            )
        )

    return validated
