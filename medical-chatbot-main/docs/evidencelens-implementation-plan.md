# MediBot EvidenceLens — Multimodal Medical RAG with Hybrid Retrieval and Claim-Level Citation Verification

> **Prototype Disclaimer:** Treat **MediBot EvidenceLens** as a medical reference prototype. Safety gates, evidence sufficiency checks, and claim-level citation checks reduce hallucination and omission risks, **but they do not establish clinical reliability without formal clinical validation.**

---

## 1. Current Status Matrix (Built vs. Planned)

For demo and submission transparency, every architectural component is explicitly marked against the current codebase in `medical-chatbot-main/`:

| Layer | Component | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Frontend** | React 19 + TypeScript + Tailwind v4 SPA (`ChatView`, `SearchView`, `SettingsDialog`) | **Built** | Serves compiled bundle via FastAPI (`/` & `/assets`) |
| **Frontend** | Multi-session chat history & `light-dark()` theming | **Built** | Persisted in `localStorage` |
| **Frontend** | Multimodal file upload (`PNG`, `JPG`, `WebP`, `PDF`) | **Built** | Currently passes attachments directly to Gemini |
| **Frontend** | Consent Before Upload Gate & Report Value Confirmation Table | **Built** | Phase 2 (`ConsentModal.tsx`, `ReportConfirmationCard.tsx`) |
| **Frontend** | Interactive Evidence Panel (claim-to-passage inspector) | **Built** | Phase 5 |
| **Frontend** | Evaluation Dashboard View | **Built** | Phase 6 (`EvalDashboardView.tsx`, `GET /api/eval/summary`) |
| **Backend** | FastAPI + Pydantic v2 + SSE Streaming (`/api/health`, `/api/search`, `/api/chat/stream`) | **Built** | Single-thread `asyncio.Queue` SSE delivery |
| **Backend** | Initial Safety Check (Crisis + Urgent) & Post-Report Safety Recheck | **Built** | Phase 2 (`backend/safety.py` with Tele-MANAS `14416` & CAP/CLSI GP47) |
| **Backend** | Two-Step Multimodal Report Extraction (`store=false`) + Report Deletion (`DELETE /api/reports/{id}`) | **Built** | Phase 2 (`backend/report_extractor.py`, `POST /api/reports/extract`) |
| **Backend** | Context-Aware Query Rewrite (Question + History + Confirmed Report) | **Built** | Phase 4 (`MedicalRAGEngine.rewrite_query`) |
| **RAG** | Hybrid Search (`FAISS` + `BM25` + `RRF`) | **Built** | `BM25Okapi` (`bm25_index.pkl`) + `FAISS` + `RRF` |
| **RAG** | `BGE-M3` / `index_manifest.json` Lock + `BGE Cross-Encoder` Reranker (`Top 30 -> Top 5`) | **Built** | Phase 4 (`BAAI/bge-reranker-base` default on CPU, fail-fast manifest lock) |
| **RAG** | Evidence Sufficiency Check & Claim-Level Citation Check (Gemini 2nd call, `store=false`) | **Built** | Phase 4 (`backend/citation_verifier.py`, SSE after check) |
| **Offline** | Gale Encyclopedia FAISS Index (`7,079` chunks) | **Built** | `vectorstore/db_faiss/` |
| **Offline** | Multi-Source Ingestion (`WHO`, `ICMR`, `MedlinePlus`, `PMC`) + `Docling` + Licence Validation | **Built** | Phase 3 (`ingestion/build_index.py`, `sources_manifest.yaml`, `bm25_index.pkl`, `index_manifest.json`) |
| **Evaluation** | Baseline Benchmark Dataset & `pytest` Metrics (`Recall@5`, `nDCG@5`, Urgent-Case Detection, etc.) | **Built** | Phase 1 complete (`eval/dataset.jsonl`, `eval/results/baseline.json`) |
| **Supporting** | Feedback, Privacy-Conscious Logging, Source Version Tracking, Performance Monitoring | **Built** | Phase 5 |
| **Deployment** | Docker & Production Containerization | **Built** | Phase 6 (`Dockerfile`, `docker-compose.yml`, `.dockerignore`) |

---

## 2. Final System Architecture

### 2.1 Offline Knowledge Pipeline

```mermaid
flowchart TB
    Sources["Medical Knowledge Sources\n(WHO, ICMR, MedlinePlus, PMC Reviews + Gale Encyclopedia Background)"]
    Validate["Source & Licence Validation"]
    Parse["Document Parsing (Docling)"]
    Clean["Text Cleaning"]
    Chunk["Section-Aware Chunking"]
    Meta["Metadata Extraction\n(Title, Source, Date, URL, Licence)"]
    Dense["Dense Embeddings (BGE-M3)"]
    Sparse["Keyword Indexing (BM25)"]
    FAISS[("FAISS Index")]
    BM25[("BM25 Index")]
    Manifest["index_manifest.json\n(Model Lock, Dim, Source Versions)"]
    Layer["Unified Retrieval Layer"]

    Sources --> Validate --> Parse --> Clean --> Chunk --> Meta
    Meta --> Dense --> FAISS --> Layer
    Meta --> Sparse --> BM25 --> Layer
    Meta --> Manifest --> Layer
```

### 2.2 Online RAG Pipeline (Consent Before Upload, User Confirmation & Cited Response)

```mermaid
flowchart TB
    User["USER"]
    UI["React + TypeScript UI\n(Chat / Search)"]
    Consent["Consent Before Upload Gate\n(Required Only When Attaching a Report)"]
    Upload["Upload PDF / Image / Lab Report"]
    API["FastAPI Backend"]
    Safety1["Initial Safety Check"]
    Crisis["Supportive Crisis Response\n(Tele-MANAS 14416 / Local Helpline)"]
    Urgent1["Urgent-Care Guidance\n(Bypass RAG / Immediate Escalation)"]
    Extract["Multimodal Report Extraction\n(Gemini, store=false)"]
    Confirm["User Confirms / Corrects Extracted Values"]
    Safety2["Safety Recheck\n(Published Critical Ranges + Unit Check)"]
    Urgent2["Urgent-Care Guidance"]
    Rewrite["Context-Aware Query Rewrite\n(Question + History + Confirmed Report)"]
    FAISS["FAISS Search (Semantic)"]
    BM25["BM25 Search (Keyword)"]
    RRF["Reciprocal Rank Fusion (RRF)"]
    Rerank["Cross-Encoder Reranker\n(Top 30 -> Top 5)"]
    Sufficiency["Evidence Sufficiency Check"]
    Abstain1["Clarify / Decline"]
    Gen["Gemini LLM Generation\n(Evidence-Grounded Answer, store=false)"]
    ClaimCheck["Claim-Level Citation Check\n(Gemini Second Call, store=false)"]
    Abstain2["Retry Once / Decline\n(No Silent Redaction)"]
    Cited["Cited Response"]
    SSE["SSE Delivery\n(Streams status live; delivers answer only after claim check passes)"]
    Panel["Answer + Interactive Evidence Panel"]

    User -- "Text-Only Query (Skips Upload Consent)" --> UI --> API
    User -- "Attaches Report" --> Consent -- "Accepted" --> Upload --> API
    API --> Safety1
    Safety1 -- "Self-Harm / Crisis" --> Crisis
    Safety1 -- "Urgent Medical" --> Urgent1
    Safety1 -- "Safe + Has Report" --> Extract --> Confirm --> Safety2
    Safety1 -- "Safe + Text-Only" --> Rewrite
    Safety2 -- "Urgent Medical" --> Urgent2
    Safety2 -- "Safe" --> Rewrite
    Rewrite --> FAISS --> RRF
    Rewrite --> BM25 --> RRF
    RRF --> Rerank --> Sufficiency
    Sufficiency -- "Weak" --> Abstain1
    Sufficiency -- "Sufficient" --> Gen --> ClaimCheck
    ClaimCheck -- "Fail" --> Abstain2
    ClaimCheck -- "Pass" --> Cited --> SSE --> Panel
```

### 2.3 Evaluation & Supporting Layers

```mermaid
flowchart LR
    subgraph Eval["Evaluation Pipeline (Baseline in Phase 1, Dashboard in Phase 6)"]
        DS["Medical Evaluation Dataset"]
        Exp["Retrieval Experiments\n(Semantic Only / Hybrid / Hybrid + Reranking)"]
        Metrics["Evaluation Metrics\n(Recall@5, nDCG@5, Citation Accuracy,\nAnswer Faithfulness, Appropriate Abstention,\nUrgent-Case Detection, Response Latency)"]
        Dash["Evaluation Dashboard"]
        DS --> Exp --> Metrics --> Dash
    end

    subgraph Support["Supporting Layer"]
        S1["Chat History Management"]
        S2["Consent, store=false & Report Deletion"]
        S3["Privacy-Conscious Logging"]
        S4["Source Version Tracking"]
        S5["User Feedback"]
        S6["Performance Monitoring"]
    end
```

---

## 3. Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | React, TypeScript, Tailwind CSS |
| **Backend** | FastAPI, Pydantic |
| **Document parsing** | Docling |
| **Embeddings** | BGE-M3 |
| **Vector search** | FAISS |
| **Keyword search** | BM25 |
| **Fusion** | RRF |
| **Reranking** | BGE Cross-Encoder |
| **Generation** | Google Gemini (`store=false`) |
| **Claim check** | Gemini (second call, `store=false`) |
| **Multimodal** | Gemini (`store=false`) + document extraction |
| **Streaming** | SSE |
| **Evaluation** | Python, pytest |
| **Deployment** | Docker |

> **Embedding Index Lock & Local CPU Hardware Note:**
> - **Embedding Lock:** An index built with one embedding model (e.g., `BAAI/bge-m3`) **cannot** be queried with a different embedding model. `vectorstore/index_manifest.json` must record `embedding_model` and `embedding_dim`, and `MedicalRAGEngine` must **fail fast and refuse to start** if the runtime model or vector dimension does not match the loaded index.
> - **Reranker Swapping:** This workspace runs on 8 CPU cores (`CUDA: False`). You may swap `RERANKER_MODEL` (e.g., `BAAI/bge-reranker-base` on CPU vs. `BAAI/bge-reranker-v2-m3` in Docker) without re-indexing, **provided you retune `EVIDENCE_MIN_SCORE` on the evaluation set** whenever the reranker changes.

---

## 4. Phased Implementation Blueprint

### Phase Roadmap Summary

| Phase | Focus | Key Deliverables | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **Baseline Evaluation Suite** | `eval/dataset.jsonl`, `eval/run_eval.py`, `tests/test_eval.py`, `eval/results/baseline.json` | Baseline metrics recorded across all 7 metrics on current system |
| **Phase 2** | **Safety Gates, Consent & Report Confirmation** | `backend/safety.py`, `backend/report_extractor.py`, `ConsentModal.tsx`, `ReportConfirmationCard.tsx`, `DELETE /api/reports/{id}` | Crisis (Tele-MANAS 14416), critical lab unit checks, consent gate, and `store=false` verified by `pytest` |
| **Phase 3** | **Multi-Source Offline Pipeline** | `ingestion/sources_manifest.yaml`, `ingestion/build_index.py`, `Docling` + `BGE-M3` + `BM25` + `index_manifest.json` | Multi-source index built with licence checks & embedding model lock |
| **Phase 4** | **Online Hybrid RAG, Reranker & Claim Check** | Upgraded `backend/rag_engine.py`, `backend/citation_verifier.py`, updated `backend/main.py` SSE | Index mismatch fails fast; `Cited Response` sent only after claim check passes |
| **Phase 5** | **Interactive Evidence Panel & Supporting Layer** | `EvidencePanel.tsx`, `POST /api/feedback`, `GET /api/metrics`, privacy-conscious logging | Clickable citations highlight exact passage + metadata; no PII logged |
| **Phase 6** | **Evaluation Dashboard & Docker Deployment** | `GET /api/eval/summary`, `EvalDashboardView.tsx`, `Dockerfile`, `docker-compose.yml` | Dashboard reports honest Semantic vs. Hybrid vs. Reranker results; Docker health `200 OK` |

---

### Phase 1: Baseline Evaluation Suite (Measure Current System First)
Build the evaluation harness **first** so every subsequent change is measured against the current system:
1. **Evaluation Dataset (`eval/dataset.jsonl`):**
   - Curate labeled test cases covering:
     - Standard medical Q&A with expected source/page ground truth.
     - Unanswerable or out-of-scope queries (**Appropriate Abstention**).
     - Medical emergencies & self-harm statements (**Urgent-Case Detection**).
2. **Automated Benchmark Runner (`eval/run_eval.py`, `tests/test_eval.py`):**
   - Measure the **current baseline system** (`all-MiniLM-L6-v2` + `TfidfVectorizer` + `RRF`) across all 7 metrics:
     1. `Recall@5`
     2. `nDCG@5`
     3. `Citation Accuracy`
     4. `Answer Faithfulness`
     5. `Appropriate Abstention`
     6. `Urgent-Case Detection`
     7. `Response Latency`
   - Save results to `eval/results/baseline.json` and `eval/results/latest.json`.

### Phase 2: Safety Gates, Consent Before Upload & Report Value Confirmation
1. **Safety Engine (`backend/safety.py`):**
   - Implement `check_clinical_safety(text: str, confirmed_values: list[dict] | None = None) -> SafetyResult` returning `status: "safe" | "urgent_medical" | "crisis"`.
   - **Crisis / Self-Harm Branch:** Detect suicidal or self-harm statements and return a dedicated, empathetic, non-judgmental crisis message with **Tele-MANAS (`14416` / `1-800-891-4416`)** and local emergency/helpline guidance—never generic urgent-care text.
   - **Urgent Medical & Critical Lab Thresholds:**
     - Source all critical lab thresholds from a published clinical reference (e.g., **CAP / CLSI GP47** critical value standards).
     - Enforce strict **unit validation and normalization** (e.g., `mg/dL` vs. `mmol/L`, `mEq/L`); flag or refuse unrecognized units rather than guessing.
     - Require **review by a licensed medical professional** before any real-world deployment.
2. **Consent Gate, Extraction (`store=false`) & Deletion (`backend/report_extractor.py`, `backend/main.py`):**
   - **Consent Before Upload (`ConsentModal.tsx`):** Shown in the UI *before* any report file is uploaded; text-only questions skip this modal completely. The modal explicitly discloses:
     - Extracted data is held only in ephemeral server memory until deleted (`DELETE /api/reports/{report_id}`).
     - All Gemini API calls set `store=false` (disabling Interactions API server-side storage), **and** advises users to avoid uploading identifying PHI and to review Google's Gemini API data-use terms for their API tier.
   - **`POST /api/reports/extract`:** Requires `consent_accepted: true` (HTTP `400` otherwise). Calls Gemini with **`store=false`** to return editable `{ analyte, value, unit, reference_range, flag, notes }` rows and an ephemeral `report_id`.
   - **`DELETE /api/reports/{report_id}`:** Immediately purges the ephemeral report from server memory.
3. **User Confirmation Table (`frontend/src/components/ReportConfirmationCard.tsx`):**
   - Displays extracted values, units, and flags in an editable table so the user can **confirm or correct any misread decimal or unit** before submitting to the Safety Recheck and RAG pipeline.

### Phase 3: Multi-Source Offline Knowledge Pipeline (`ingestion/`)
1. **Source Registry (`ingestion/sources_manifest.yaml`):**
   - Register `WHO`, `ICMR`, `MedlinePlus`, `PMC`, and `Gale Encyclopedia` (background) with `source_id`, `title`, `url`, `publication_date`, `licence`, and `allowed_for_rag: true`.
2. **Docling Ingestion Script (`ingestion/build_index.py`):**
   - Validate licences against `sources_manifest.yaml` before parsing.
   - Parse documents with **Docling**, clean boilerplate, and perform **section-aware chunking** preserving `title`, `source`, `date`, `url`, `licence`, `section`, and `page`.
   - Build and save:
     - `vectorstore/db_faiss/` with `BAAI/bge-m3` embeddings.
     - `vectorstore/bm25_index.pkl` with `rank-bm25` (`BM25Okapi`).
     - `vectorstore/index_manifest.json` recording `embedding_model`, `embedding_dim`, `built_at`, `chunk_count`, and per-source SHA-256 hashes/versions.

### Phase 4: Online Hybrid RAG, Reranker, Sufficiency & Claim-Level Citation Check
1. **Upgrade `backend/rag_engine.py`:**
   - **Startup Manifest Validation:** Verify `index_manifest.json` `embedding_model` and `embedding_dim` match the configured embedding model; **refuse to start** with a clear error on any mismatch.
   - Replace `TfidfVectorizer` with `BM25Okapi` loaded from `bm25_index.pkl`.
   - Implement **Context-Aware Query Rewrite** combining current question + chat history + confirmed report values.
   - Retrieve `Top 30` candidates via **FAISS + BM25 + RRF**, then rerank with **BGE Cross-Encoder** (`Top 30 -> Top 5`).
   - Implement **Evidence Sufficiency Check**: compare top cross-encoder scores against `EVIDENCE_MIN_SCORE` (calibrated on the Phase 1 evaluation set for the active reranker); if weak, clarify or decline rather than guessing.
2. **Claim-Level Citation Verifier (`backend/citation_verifier.py`):**
   - Make a **second Gemini call with `store=false`** (structured JSON output) that decomposes the draft answer into atomic claims and checks each against the Top 5 retrieved passages (`supported` / `unsupported` / `contradicted`).
   - **No Silent Redaction:** If unsupported or contradicted claims are found, retry generation once with stricter grounding (`store=false`). If verification still fails, **decline/abstain explicitly** rather than silently removing sentences (which can alter clinical meaning).
3. **Update Generation & SSE Streaming (`backend/llm_service.py`, `backend/main.py`):**
   - Set **`store=false`** on all Gemini `client.interactions.create(...)` calls (extraction, generation, and claim check).
   - Stream live `event: status` updates during safety check, retrieval, reranking, generation, and claim check; emit `event: sources`, the **Cited Response**, and `event: done` **only after** `Claim-Level Citation Check` passes.

### Phase 5: Interactive Evidence Panel & Supporting Layer
1. **Interactive Evidence Panel (`frontend/src/components/EvidencePanel.tsx`):**
   - Clicking any inline citation (`[p. N]` / `[S1]`) highlights the exact retrieved passage, reranker score, and source metadata (`Title`, `Source`, `Date`, `Licence`, `URL`).
   - Display a groundedness badge reading **`"Claims checked against sources"`** (never overpromising *"All claims verified"*).
2. **Supporting Services (`backend/main.py`):**
   - `POST /api/feedback` (user thumbs up/down + reason tag).
   - `DELETE /api/reports/{report_id}` (wired to a UI "Delete Report" button).
   - `GET /api/metrics` (latency, retrieval timings, abstention/safety counts).
   - **Privacy-Conscious Logging:** Log only request IDs, stage timings, and outcomes—never raw lab values, uploaded files, or PII.

### Phase 6: Evaluation Dashboard UI & Docker Deployment
1. **Evaluation Dashboard (`GET /api/eval/summary`, `frontend/src/components/EvalDashboardView.tsx`):**
   - Display side-by-side results from `eval/results/latest.json` comparing `Semantic Only`, `Hybrid (FAISS + BM25)`, and `Hybrid + Reranking` across all 7 metrics (`Recall@5`, `nDCG@5`, `Citation Accuracy`, `Answer Faithfulness`, `Appropriate Abstention`, `Urgent-Case Detection`, `Response Latency`).
   - Report actual measured numbers and latency tradeoffs honestly (do not assume reranking wins on every metric).
2. **Containerized Deployment (`Dockerfile`, `docker-compose.yml`, `.dockerignore`):**
   - Multi-stage `Dockerfile` (Node 24 frontend build + Python 3.12 FastAPI runtime) serving on port `8000`.

---

## 5. Verification Plan

1. **Phase 1 Baseline:** Run `python eval/run_eval.py` on the current system and record baseline numbers in `eval/results/baseline.json`.
2. **Safety, Consent & Privacy Tests (`pytest`):**
   - Verify suicidal/crisis prompts return the dedicated **Tele-MANAS 14416** supportive message.
   - Verify medical urgent prompts and critical lab values (with validated units) trigger urgent-care guidance, while unrecognized units are flagged/refused.
   - Verify `POST /api/reports/extract` rejects missing consent (`400`), `DELETE /api/reports/{id}` clears server memory, and all Gemini SDK calls pass `store=False`.
3. **Index Lock & Claim-Check Tests (`pytest`):**
   - Verify `MedicalRAGEngine` refuses to start when `index_manifest.json` embedding model or dimension mismatches config.
   - Verify claim-check failures retry once and then decline explicitly without silent sentence removal.
4. **Post-Upgrade Evaluation:** Re-run `python eval/run_eval.py` across `Semantic Only`, `Hybrid`, and `Hybrid + Reranking` and report actual measured metrics and latencies honestly.
5. **Frontend & Docker:** `npm run build` (`0` TS errors) and `docker compose build && docker compose up -d` (`GET /api/health` → `200 OK`).
