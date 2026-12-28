# MediBot — Clinical Reference RAG Chatbot

A full-stack Retrieval-Augmented Generation (RAG) medical reference application built with **FastAPI**, **React 19 + TypeScript + Vite + Tailwind CSS v4**, **Hybrid RAG (FAISS Dense Semantic + TF-IDF Lexical + Reciprocal Rank Fusion)**, and **Google Gemini** (`gemini-3.5-flash-lite` via `google-genai`, with HuggingFace Inference API fallback), grounded in *The Gale Encyclopedia of Medicine (2nd Ed.)*.

> **Disclaimer:** This project is for educational and informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.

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

---

## Architecture

- **`backend/`**: FastAPI server (`main.py`), Hybrid RAG engine (`rag_engine.py`), Gemini/HuggingFace LLM service (`llm_service.py`), Pydantic v2 schemas (`schemas.py`), and environment config (`config.py`).
- **`frontend/`**: Production **React 19 + TypeScript + Vite + Tailwind CSS v4** SPA (`src/components/`, `src/hooks/`, `src/services/`) with SSE token streaming, inline `[p. N]` citations, Evidence & Sources accordion with match scores, Encyclopedia Search tab, multi-session chat history, and System/Light/Dark appearance settings.
- **`rag_pipeline.py`, `medibot.py`, `connect_memory_with_llm.py`**: Unified backwards-compatible facade, optional Streamlit UI, and interactive CLI all powered by the same Hybrid RAG engine.

---

## Documentation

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
