# MediBot EvidenceLens — Remaining Work & Future Improvements

This document tracks what is **complete** and what **remains** for production readiness, clinical validation, and demo polish.

---

## 1. Completed Core System (Phases 1–6 + Safety & Triage Hardening)
- **Safety Layer 1:** Deterministic crisis detection (`112` + Tele-MANAS `14416`), third-party friend-in-crisis support (`stay with them`, `112`, `14416` together), emergency symptom rules (`112`), and CAP/CLSI GP47 lab value unit validation.
- **Contextual Triage Classifier (Layer 2):** Gemini classifier (`store=False`, fail-closed `triage_error`) distinguishing active emergencies, crisis, out-of-scope queries, general health/wellness (sleep, stress, anxiety), educational/historical questions, and pronoun-resolved `standalone_query` rewrites.
- **Two-Step Report Upload & Confirmation:** Explicit consent modal before upload, `store=False` extraction, editable confirmation table, and `DELETE /api/reports/{id}`.
- **Multi-Source Hybrid RAG:** `FAISS` + `BM25Okapi` + `RRF` (`hybrid` default) across **WHO**, **MedlinePlus**, **PMC Open Access**, and **Gale Encyclopedia** (`7,500+` chunks), with clean `[S1]` source + section citations (no fake page numbers on web sources).
- **On-Topic Claim Verification & Conditional Badge:** Second Gemini call (`store=False`) checks both claim support and whether passages match the asked condition; `"Source support checked"` badge appears **only** when all claims are supported and on-topic.
- **Interactive Evidence Explorer, Monitoring & Eval Dashboard:** Clickable inline source citations, `POST /api/feedback`, `GET /api/metrics`, `GET /api/eval/summary`, and Docker deployment files (`Dockerfile`, `docker-compose.yml`).

---

## 2. Remaining Work (Prioritized)

### P0 — Corpus & Clinical Governance
1. **Add ICMR Standard Treatment Workflow (STW) PDFs:**
   - `stw.icmr.org.in` does not expose static PDF links for automated scraping. Download official STW PDFs manually into `medical-chatbot-main/data/sources/icmr/` and run:
     ```powershell
     medical-chatbot-main\.venv\Scripts\python.exe medical-chatbot-main\ingestion\build_index.py --merge-existing-gale
     ```
2. **Clinician Review of Critical Lab Thresholds & Red-Flag Disclaimers:**
   - Have a licensed medical professional review `backend/safety.py` CAP/CLSI GP47 thresholds, unit conversions, and red-flag guidance before any real-world deployment.

### P1 — Evaluation & Retrieval Quality
3. **Expand Multi-Turn & General-Health Evaluation Dataset (`eval/dataset.jsonl`):**
   - Add automated multi-turn follow-up cases (e.g., `"Asthma"` → `"How is it diagnosed?"`), third-party crisis paraphrases, and sleep/stress wellness queries to `eval/dataset.jsonl` and run `eval/run_eval.py --with-llm`.
4. **Source-Authority Ranking Calibration:**
   - Optionally tune RRF weights or metadata authority weighting so clinical guidelines (WHO / ICMR / MedlinePlus) rank ahead of older Gale background passages when scores tie.

### P2 — Performance & Operations
5. **Embedding & Reranker Latency Optimization:**
   - Re-index with `BAAI/bge-m3` and run `BAAI/bge-reranker-base` on GPU (currently ~14–16s p50 on CPU for `hybrid_rerank`).
6. **Live Docker Container Verification:**
   - Run `cd medical-chatbot-main; docker compose up --build` in an environment with Docker Desktop running and verify `/api/health` and the full UI on `http://127.0.0.1:8000`.
7. **Git Commit & Release Tagging:**
   - Commit the verified changes to a feature branch / `main` and tag the prototype release.
