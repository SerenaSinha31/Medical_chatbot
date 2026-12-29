# MediBot — Multimodal Medical RAG Chatbot Architecture & Working Guide

## 1. Overview & Tech Stack

**MediBot** is a full-stack **Retrieval-Augmented Generation (RAG)** medical reference assistant grounded in *The Gale Encyclopedia of Medicine (2nd Ed.)*. It combines a local **Hybrid Search** engine (dense vector embeddings + lexical TF-IDF fused via Reciprocal Rank Fusion) with **Google Gemini** (`gemini-3.5-flash-lite`) for fast, citation-backed responses and multimodal analysis of uploaded lab reports, prescriptions, and PDFs.

> **Scope:** This document describes the **currently built** system. For the planned 6-phase **MediBot EvidenceLens** upgrade (baseline evaluation, safety gates, consent + value confirmation, Docling/BGE-M3/BM25/Cross-Encoder, claim-level citation check, and Docker), see [evidencelens-implementation-plan.md](evidencelens-implementation-plan.md).

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, TypeScript 5.7, Vite 6, Tailwind CSS v4, Lucide Icons, `react-markdown` + `remark-gfm` |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, Server-Sent Events (SSE) |
| **Hybrid RAG** | FAISS (`faiss-cpu`), `sentence-transformers/all-MiniLM-L6-v2`, `scikit-learn` `TfidfVectorizer`, Reciprocal Rank Fusion |
| **LLM Providers** | Google Gemini (`google-genai` Interactions API — primary), HuggingFace `InferenceClient` (fallback) |
| **Document Ingestion** | `PyPDFLoader`, `RecursiveCharacterTextSplitter` |
| **Alternative Entrypoints** | Interactive CLI (`connect_memory_with_llm.py`), Streamlit UI (`medibot.py`) |

---

## 2. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Ingestion["1. Offline Ingestion Pipeline"]
        PDF["The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf"]
        Loader["PyPDFLoader + RecursiveCharacterTextSplitter (500 chars / 50 overlap)"]
        Embed["HuggingFaceEmbeddings (all-MiniLM-L6-v2)"]
        FAISSStore[("FAISS Index (7,079 chunks)\nvectorstore/db_faiss/")]
        PDF --> Loader --> Embed --> FAISSStore
    end

    subgraph Client["2. React 19 + TypeScript Frontend (frontend/)"]
        UI["ChatView & SearchView\n(MarkdownBody, SourcesPanel, SettingsDialog)"]
        APIClient["services/api.ts\n(fetch + ReadableStream SSE Parser)"]
        State["useChatSessions (localStorage)\nuseTheme (light-dark color-scheme)"]
        UI <--> State
        UI <--> APIClient
    end

    subgraph Server["3. FastAPI Backend (backend/)"]
        FastAPI["backend/main.py\n(/api/health, /api/search, /api/chat, /api/chat/stream)"]
        Schemas["backend/schemas.py\n(Pydantic v2 Validation & Base64 Limits)"]
        Config["backend/config.py\n(.env & Model Defaults)"]
        FastAPI --> Schemas
        FastAPI --> Config
    end

    subgraph RAG["4. Hybrid RAG Engine (backend/rag_engine.py)"]
        Dense["FAISS Dense Semantic Search"]
        Lexical["scikit-learn TF-IDF (1-2 ngrams)"]
        RRF["Reciprocal Rank Fusion (RRF) + Deduplication"]
        FAISSStore --> Dense
        FAISSStore --> Lexical
        Dense --> RRF
        Lexical --> RRF
    end

    subgraph LLM["5. LLM Service (backend/llm_service.py)"]
        Gemini["Google Gemini Interactions API\n(gemini-3.5-flash-lite + Multimodal Images/PDFs)"]
        HF["HuggingFace InferenceClient\n(Fallback Text Chat)"]
    end

    APIClient -- "HTTPS / JSON / SSE" --> FastAPI
    FastAPI --> RAG
    RAG -- "Top-k Cited Passages + History" --> LLM
    FastAPI -- "Single-Thread asyncio.Queue SSE" --> APIClient
```

---

## 3. End-to-End Request Flow (`POST /api/chat/stream`)

```mermaid
sequenceDiagram
    actor User
    participant UI as "React ChatView"
    participant API as "FastAPI (/api/chat/stream)"
    participant RAG as "MedicalRAGEngine"
    participant LLM as "Gemini Interactions API"

    User->>UI: Enter question (+ optional PNG/JPG/WebP/PDF)
    UI->>API: POST /api/chat/stream (message, history, answer_mode, attachments)
    API-->>UI: SSE event: status ("Searching medical encyclopedia...")
    API->>RAG: retrieve(question, history, k=5, mode="hybrid")
    RAG->>RAG: Enrich short follow-ups + FAISS + TF-IDF + RRF
    RAG-->>API: Top-k passages with [p. N] & match scores
    API-->>UI: SSE event: sources (passages + retrieval_ms)
    UI->>UI: Populate collapsible Evidence & Sources panel
    API-->>UI: SSE event: status ("Synthesizing answer...")
    API->>LLM: Dedicated worker thread -> client.interactions.create(stream=True)
    loop Token Stream via asyncio.Queue
        LLM-->>API: step.delta (text chunk)
        API-->>UI: SSE event: token
        UI->>UI: Render live Markdown + [p. N] citation badges
    end
    LLM-->>API: interaction.completed
    API-->>UI: SSE event: done (latency_ms, follow_ups)
    UI->>User: Display action chips (Copy, Regenerate, Follow-ups)
```

---

## 4. How Each Component Works

### 4.1 Offline Knowledge Base Indexing (`create_memory_for_llm.py`)
1. Reads PDFs from `medical-chatbot-main/data/` using `PyPDFLoader`.
2. Splits text into overlapping chunks (`chunk_size=500`, `chunk_overlap=50`) with `RecursiveCharacterTextSplitter`, preserving source filename and page metadata.
3. Generates 384-dimensional embeddings with `sentence-transformers/all-MiniLM-L6-v2` and saves `index.faiss` and `index.pkl` to `vectorstore/db_faiss/` (**7,079 indexed chunks**).

### 4.2 Hybrid RAG Engine (`backend/rag_engine.py`)
At FastAPI startup (`lifespan`), `MedicalRAGEngine` loads the FAISS index once (preferring `local_files_only=True` for fast offline startup) and builds an in-memory `TfidfVectorizer` matrix (`ngram_range=(1, 2)`, `sublinear_tf=True`, `max_features=50000`) across all 7,079 chunks.

For every query, the engine performs:
1. **Follow-up Query Enrichment (`build_retrieval_query`):** If a follow-up question is short (`<= 8` words), it prepends the previous user message so pronoun references like *"What are its side effects?"* retrieve relevant chunks.
2. **Three Retrieval Modes:**
   - **Hybrid (`mode="hybrid"`, default):** Runs both FAISS dense semantic search (`top_n = max(k * 5, 25)`) and TF-IDF cosine lexical search (`top_n = max(k * 5, 25)`), strips conversational filler words for lexical precision, and fuses rankings using **Reciprocal Rank Fusion**:
     $$\text{RRF}(d) = \frac{0.52}{45 + \text{rank}_{\text{semantic}}(d)} + \frac{0.48}{45 + \text{rank}_{\text{lexical}}(d)}$$
   - **Semantic (`mode="semantic"`):** Pure FAISS L2-distance similarity search.
   - **Keyword (`mode="keyword"`):** Pure TF-IDF exact-term matching.
3. **Deduplication & Scoring:** Removes near-duplicate chunks (matching normalized 120-char prefixes), normalizes match scores to `0.0–1.0`, and formats numbered `[Source N: <file>, p. <N>]` context blocks.

### 4.3 LLM Service & Multimodal Support (`backend/llm_service.py`)
- **Answer Modes:**
  - **Smart AI (`answer_mode="assistant"`, default):** Answers any clinical question completely and clearly. Uses retrieved encyclopedia excerpts first with inline `[p. N]` citations and supplements missing details (e.g., modern medications) from broader clinical knowledge without fabricating page numbers.
  - **Strict Encyclopedia (`answer_mode="strict"`):** Restricts answers exclusively to the retrieved PDF excerpts.
- **Multimodal Inputs:** When images (`image/png`, `image/jpeg`, `image/webp`) or PDFs (`application/pdf`) are attached, `_build_gemini_input` constructs `{"type": "image" | "document", "mime_type": ..., "data": ...}` blocks alongside the RAG prompt for `client.interactions.create(...)`.
- **Socket-Safe Streaming:** `genai.Client(api_key=...)` is managed inside a `with` context manager *within* the streaming generator (closing `events` in `finally:`) to prevent premature socket closure (`WinError 10038`) on Windows.

### 4.4 FastAPI Server (`backend/main.py` & `backend/schemas.py`)
- **Lifespan Preloading:** Loads `MedicalRAGEngine` once at startup onto `app.state.rag`.
- **Single-Thread SSE Pump:** `POST /api/chat/stream` runs the synchronous LLM iterator on one dedicated background thread pushing events to an `asyncio.Queue` via `loop.call_soon_threadsafe`, avoiding cross-thread socket issues while supporting client disconnect cancellation (`AbortController`).
- **API Endpoints:**
  - `GET /` — Serves the compiled React SPA (`frontend/dist/index.html`).
  - `GET /docs` — Interactive OpenAPI / Swagger UI.
  - `GET /api/health` — Returns index status, chunk count (`7079`), indexed files, and configured provider status (never exposing API keys).
  - `POST /api/search` — Direct Hybrid/Semantic/Keyword encyclopedia passage search.
  - `POST /api/chat` — Non-streaming JSON chat response.
  - `POST /api/chat/stream` — Real-time SSE streaming (`status`, `sources`, `token`, `done`, `error`).

### 4.5 Production React Frontend (`frontend/src/`)
- **ChatView & MessageCard:** Live SSE token streaming, **Stop** button (`AbortController`), `react-markdown` + `remark-gfm` rendering with inline `[p. N]` citation pills, **Copy** / **Regenerate** actions, and follow-up suggestion chips.
- **Multimodal Composer:** Paperclip attachment picker (max 3 files, 10 MB each) with removable preview chips, **Mode** (`Smart AI` / `Strict PDF`) and **Retrieval** (`Hybrid` / `Semantic` / `Keyword`) selectors.
- **SourcesPanel:** Collapsible evidence drawer showing page numbers, retrieval method, visual match-percentage bars, and excerpts.
- **SearchView:** Dedicated Encyclopedia Search tab with term highlighting and one-click *"Ask MediBot about this"*.
- **State & Theming:** Multi-session chat history in `localStorage` (storing only lightweight attachment metadata, never base64 blobs), optional API key override in `sessionStorage`, and 3-state `System / Light / Dark` theming via `<meta name="color-scheme">` and CSS `light-dark()`.

---

## 5. Project Structure

```text
medical-chatbot-main/
├── run.py                          # Production launcher (Uvicorn on 127.0.0.1:8000)
├── rag_pipeline.py                 # Backwards-compatible facade for CLI & Streamlit
├── connect_memory_with_llm.py      # Interactive multi-turn CLI
├── medibot.py                      # Optional Streamlit web interface
├── create_memory_for_llm.py        # Offline PDF -> FAISS index builder
├── requirements.txt / Pipfile      # Python dependencies
├── .env / .env.example             # API keys (GEMINI_API_KEY, HF_TOKEN)
├── backend/
│   ├── config.py                   # Paths, model defaults, .env loader
│   ├── schemas.py                  # Pydantic v2 models & attachment validation
│   ├── rag_engine.py               # FAISS + TF-IDF Hybrid RAG + RRF
│   ├── llm_service.py              # Gemini Interactions API & HF fallback
│   └── main.py                     # FastAPI routes, SSE queue, static SPA serving
├── frontend/
│   ├── package.json / vite.config.ts / tsconfig.app.json
│   ├── index.html
│   └── src/
│       ├── App.tsx                 # Root state, SSE orchestration, attachment handling
│       ├── index.css               # Tailwind v4 + light-dark() design tokens
│       ├── types/api.ts            # TypeScript contracts matching backend schemas
│       ├── services/api.ts         # Fetch & SSE ReadableStream client
│       ├── hooks/                  # useTheme.ts, useChatSessions.ts
│       └── components/             # Sidebar, Topbar, ChatView, SearchView, MessageCard,
│                                   # MarkdownBody, SourcesPanel, SettingsDialog
├── data/                           # Source medical PDF
├── vectorstore/db_faiss/           # Pre-built FAISS index & docstore pickle
└── docs/
    ├── architecture.md                    # Currently built architecture
    ├── evidencelens-implementation-plan.md # 6-phase EvidenceLens roadmap
    └── smart-ai-implementation-plan.md
```
