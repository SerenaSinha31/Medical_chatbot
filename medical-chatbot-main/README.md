# MediBot EvidenceLens — Multimodal Medical RAG Chatbot

A full-stack **Multimodal Retrieval-Augmented Generation (RAG)** medical reference prototype built with **FastAPI**, **React 19 + TypeScript + Vite + Tailwind CSS v4**, **Hybrid RAG (FAISS Dense Semantic + BM25Okapi Lexical + Reciprocal Rank Fusion + BGE Cross-Encoder Reranking)**, **Claim-Level Citation Verification**, **Safety & Consent Gates**, and **Google Gemini** (`gemini-3.5-flash-lite` via `google-genai` with `store=false`, plus HuggingFace Inference API fallback), grounded in *The Gale Encyclopedia of Medicine (2nd Ed.)*.

> **Disclaimer:** Treat **MediBot EvidenceLens** as a medical reference prototype. Safety gates, evidence sufficiency checks, and claim-level citation checks reduce hallucination and omission risks, **but they do not establish clinical reliability without formal clinical validation.**

---

## Key Features

- **Safety Gates & Two-Step Report Confirmation:** Dedicated crisis detection (Tele-MANAS `14416`), CAP/CLSI GP47 critical lab threshold checks with unit validation, explicit consent before upload, ephemeral server memory with `DELETE /api/reports/{id}`, and editable value confirmation before RAG.
- **Hybrid Retrieval + Cross-Encoder Reranking:** Combines **FAISS** dense semantic search and **BM25Okapi** (`vectorstore/bm25_index.pkl`) via RRF, followed by **BGE Cross-Encoder** reranking (`Top 30 -> Top 5`), startup `index_manifest.json` lock, and evidence sufficiency checks.
- **Claim-Level Citation Check & Interactive Evidence Panel:** Second Gemini call (`store=false`) checks claims against retrieved passages (`"Claims checked against sources"`), clickable `[p. N]` badges open the Evidence & Claim Inspector, and thumbs-up/down feedback is persisted via `POST /api/feedback`.
- **Evaluation Dashboard (`Eval` tab / `GET /api/eval/summary`):** Side-by-side comparison of `Semantic Only`, `Hybrid (FAISS + BM25)`, and `Hybrid + Reranking` against Phase 1 baseline across all 7 metrics (`Recall@5`, `nDCG@5`, `Citation Accuracy`, `Answer Faithfulness`, `Appropriate Abstention`, `Urgent-Case Detection`, `Response Latency`) plus live `/api/metrics` runtime telemetry.

---

## Quick Start — How to Start the Application

> **Prerequisites:** Ensure `medical-chatbot-main\.env` contains your `GEMINI_API_KEY` (or `HF_TOKEN`). The Python `.venv` and React production bundle (`frontend/dist/`) are already built in this workspace.

### Option 1: Production Mode (Recommended — Single Command)
From the repository root (`C:\medical_chatbot\Medical_chatbot`):
```powershell
medical-chatbot-main\.venv\Scripts\python.exe medical-chatbot-main\run.py
```
Then open in your browser:
- **Web App:** `http://127.0.0.1:8000`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`

### Option 2: Development Mode (Frontend Hot Reload)
1. **Terminal 1 (Backend API):**
   ```powershell
   medical-chatbot-main\.venv\Scripts\python.exe medical-chatbot-main\run.py
   ```
2. **Terminal 2 (Vite React Dev Server):**
   ```powershell
   npm --prefix medical-chatbot-main\frontend run dev
   ```
Then open **`http://localhost:5173`** in your browser.

### Option 3: Docker Deployment
From `medical-chatbot-main/` (ensure `medical-chatbot-main/.env` exists):
```powershell
cd medical-chatbot-main
docker compose up --build
```
Then open **`http://127.0.0.1:8000`** in your browser (`GET /api/health` is wired as the container `HEALTHCHECK`).

---

## Architecture

- **`backend/`**: FastAPI server (`main.py`), Hybrid RAG + BGE Reranker (`rag_engine.py`), Claim-Level Citation Verifier (`citation_verifier.py`), Safety Gates (`safety.py`), Multimodal Report Extractor (`report_extractor.py`), Privacy-Safe Monitoring (`monitoring.py`), Gemini/HuggingFace LLM service (`llm_service.py`), Pydantic v2 schemas (`schemas.py`), and environment config (`config.py`).
- **`frontend/`**: Production **React 19 + TypeScript + Vite + Tailwind CSS v4** SPA (`src/components/`, `src/hooks/`, `src/services/`) with SSE token streaming, Consent Modal & Report Confirmation table, Interactive Evidence & Claim Inspector (`EvidencePanel.tsx`), Evaluation Dashboard (`EvalDashboardView.tsx`), Encyclopedia Search tab, multi-session chat history, and System/Light/Dark appearance settings.
- **`ingestion/` & `eval/`**: Docling + licence-validated multi-source ingestion (`build_index.py`, `sources_manifest.yaml`) and automated 7-metric evaluation harness (`run_eval.py`, `dataset.jsonl`, `results/`).

---

## Documentation

- [MediBot EvidenceLens — Full Implementation Plan](docs/evidencelens-implementation-plan.md)
- [Architecture & How MediBot Works](docs/architecture.md)
- [Smart AI Medical Assistant & Multimodal Uploads Plan](docs/smart-ai-implementation-plan.md)

---

## First-Time Setup (Fresh Machine)

### 1. Python Environment
```powershell
cd medical-chatbot-main
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

Or with standard `venv`:
```powershell
cd medical-chatbot-main
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Frontend Dependencies & Production Build
```powershell
cd medical-chatbot-main\frontend
npm install
npm run build
cd ..\..
```

### 3. Configure API Keys
Copy `.env.example` to `.env` inside `medical-chatbot-main/`:
```powershell
Copy-Item medical-chatbot-main\.env.example medical-chatbot-main\.env
```

Add your **Gemini API key** (recommended, from [Google AI Studio](https://aistudio.google.com/apikey)):
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Or configure the **HuggingFace Inference API** fallback:
```env
HF_TOKEN=your_huggingface_token_here
HF_MODEL_ID=mistralai/Mistral-7B-Instruct-v0.3
```

---

## Other Ways to Run (Optional)

### Interactive CLI
```powershell
medical-chatbot-main\.venv\Scripts\python.exe medical-chatbot-main\connect_memory_with_llm.py
```

### Streamlit UI
```powershell
medical-chatbot-main\.venv\Scripts\streamlit.exe run medical-chatbot-main\medibot.py
```

### Rebuild the FAISS Vector Store
A pre-built FAISS index (7,079 chunks) is already included in `medical-chatbot-main/vectorstore/db_faiss/`. To rebuild it from PDFs in `medical-chatbot-main/data/`:
```powershell
medical-chatbot-main\.venv\Scripts\python.exe medical-chatbot-main\create_memory_for_llm.py
```
