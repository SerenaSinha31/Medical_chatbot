"""Tests for Phase 6: Evaluation Dashboard API and Docker deployment artifacts."""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

import backend.main as main_module
from backend.main import app

BASE_DIR = Path(__file__).resolve().parent.parent


def test_eval_summary_endpoint_returns_latest_and_baseline() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/eval/summary")
        assert resp.status_code == 200
        data = resp.json()

        assert "latest" in data and data["latest"] is not None
        assert "baseline" in data and data["baseline"] is not None
        assert "latest" in data["available_runs"]
        assert "baseline" in data["available_runs"]

        latest_exps = data["latest"]["retrieval_experiments"]
        for mode in ("semantic", "hybrid", "hybrid_rerank"):
            assert mode in latest_exps
            assert latest_exps[mode]["status"] == "measured"

        assert data["latest"]["generation_and_safety"]["urgent_case_detection"]["recall"] == 1.0
        assert data["baseline"]["generation_and_safety"]["llm_evaluated"] is True


def test_eval_summary_handles_missing_files_gracefully(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(main_module, "EVAL_RESULTS_DIR", tmp_path)
    with TestClient(app) as client:
        resp = client.get("/api/eval/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["latest"] is None
        assert data["baseline"] is None
        assert data["available_runs"] == []


def test_docker_deployment_files_valid() -> None:
    dockerfile = BASE_DIR / "Dockerfile"
    dockerignore = BASE_DIR / ".dockerignore"
    compose_file = BASE_DIR / "docker-compose.yml"

    assert dockerfile.exists()
    assert dockerignore.exists()
    assert compose_file.exists()

    df_text = dockerfile.read_text(encoding="utf-8")
    assert "FROM node:24-alpine AS frontend-builder" in df_text
    assert "FROM python:3.12-slim" in df_text
    assert "EXPOSE 8000" in df_text
    assert "HEALTHCHECK" in df_text
    assert "uvicorn" in df_text and "backend.main:app" in df_text

    di_lines = {line.strip() for line in dockerignore.read_text(encoding="utf-8").splitlines() if line.strip()}
    assert ".env" in di_lines
    assert ".venv/" in di_lines
    assert "frontend/node_modules/" in di_lines
    assert "vectorstore/" not in di_lines
    assert "eval/results/" not in di_lines

    compose_data = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
    assert "services" in compose_data
    assert "medibot" in compose_data["services"]
    assert "8000:8000" in compose_data["services"]["medibot"]["ports"]
