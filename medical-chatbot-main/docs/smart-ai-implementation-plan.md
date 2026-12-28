# Implementation Plan: Smart AI Medical Assistant & Multimodal Uploads

## Overview

Upgrade **MediBot** from a strict-PDF-only RAG responder into a **Smart AI Medical Assistant** that preserves its clinical UI and *Gale Encyclopedia of Medicine* Hybrid RAG grounding while:
1. Always delivering complete, helpful, structured answers to medical questions (even when a modern drug or topic is missing from the PDF).
2. Offering a one-click toggle between **Smart AI** (default) and **Strict Encyclopedia (PDF-only)** modes.
3. Supporting **image and PDF uploads** in chat (lab reports, prescriptions, medical documents) via Google Gemini's native multimodal Interactions API.

---

## 1. Backend Changes (`medical-chatbot-main/backend/`)

### 1.1 `backend/schemas.py`
- Add `AttachmentItem` Pydantic model:
  - `name: str`
  - `mime_type: Literal["image/png", "image/jpeg", "image/webp", "application/pdf"]`
  - `data: str` (base64-encoded payload, validated to `<= 10 MB` decoded size)
- Update `ChatRequest`:
  - `answer_mode: Literal["assistant", "strict"] = "assistant"`
  - `attachments: list[AttachmentItem] = Field(default_factory=list, max_length=3)`
- Update `ChatResponse`:
  - Include `answer_mode: str`.

### 1.2 `backend/llm_service.py`
- Split system instructions into two modes:
  - **`ASSISTANT_SYSTEM_INSTRUCTION` (Default — Smart AI):**
    - Answers any medical or clinical question clearly and thoroughly.
    - Uses retrieved *Gale Encyclopedia of Medicine* excerpts first, citing inline page numbers as `[p. N]` wherever supported.
    - Seamlessly supplements missing details (e.g., modern medications, mechanisms, general clinical context) using the model's broader medical knowledge instead of refusing to answer, while clearly distinguishing general clinical information from encyclopedia-cited facts.
  - **`STRICT_SYSTEM_INSTRUCTION` (`answer_mode="strict"`):**
    - Restricts responses strictly to the provided Reference Context excerpts and refuses unsupported claims.
- Update `generate_gemini(...)`:
  - Accept `answer_mode: str = "assistant"` and `attachments: list[dict[str, str]] | None = None`.
  - When `attachments` are present, build a multimodal `input` list for `client.interactions.create(...)`:
    - Images (`image/*`) -> `{"type": "image", "mime_type": item["mime_type"], "data": item["data"]}`
    - PDFs (`application/pdf`) -> `{"type": "document", "mime_type": "application/pdf", "data": item["data"]}`
    - Prompt text -> `{"type": "text", "text": prompt}`
- Update `generate_huggingface(...)`:
  - Accept `answer_mode: str = "assistant"`.
  - Reject requests containing `attachments` with a clear `ValueError` explaining that image/PDF analysis requires the Google Gemini provider.

### 1.3 `backend/main.py`
- Pass `payload.answer_mode` and `[a.model_dump() for a in payload.attachments]` in both `POST /api/chat` and `POST /api/chat/stream`.
- Include `answer_mode` in the `ChatResponse` and SSE `done` event metadata.

---

## 2. Frontend Changes (`medical-chatbot-main/frontend/`)

### 2.1 `src/types/api.ts` & `src/services/api.ts`
- Add `AnswerMode = "assistant" | "strict"` and `AttachmentPayload` (`name`, `mime_type`, `data`).
- Extend `ChatMessage`, `AppSettings`, and `ChatStreamRequest` with `answerMode` / `answer_mode` and `attachments`.

### 2.2 `src/components/ChatView.tsx`
- **Answer Mode Switcher:** Add a compact `Smart AI` / `Strict PDF` selector in the composer toolbar alongside the Retrieval strategy selector (`Hybrid` / `Semantic` / `Keyword`).
- **Multimodal File Upload:**
  - Add an **Attach File** button (paperclip icon) accepting `.png,.jpg,.jpeg,.webp,.pdf` up to 10 MB per file (max 3 files per message).
  - Read files client-side via `FileReader` (base64) and render removable attachment chips above the textarea.
- **Cleaner Layout:** Move the medical disclaimer from the top banner into a subtle, single-line footer note beneath the composer box.

### 2.3 `src/components/MessageCard.tsx`
- Render attached file/image badges on user message bubbles.
- Keep `MarkdownBody` (`react-markdown` + `remark-gfm`), inline `[p. N]` citation badges, expandable `Evidence & Sources` panel, Copy/Regenerate actions, and follow-up chips.

### 2.4 `src/components/Topbar.tsx`, `src/components/SettingsDialog.tsx`, & `src/App.tsx`
- Persist `answerMode` (default `"assistant"`) in `localStorage`.
- Display the active answer mode in the topbar badge (e.g., `gemini-3.5-flash-lite · Smart AI · hybrid`).
- Allow configuring the default `Answer Mode` inside `SettingsDialog`.

---

## 3. Security & Validation Guardrails
- Validate attachment MIME types and maximum decoded payload size (`10 MB`) on both client and server.
- Never persist base64 attachment payloads in `localStorage` chat history (store only lightweight `{ name, mime_type }` metadata on saved messages to avoid browser quota exhaustion).
- Preserve all `.env` secret protections (keys remain server-side or in `sessionStorage` only).

---

## 4. Build & Verification Checklist
1. **Frontend Build:** Run `npm --prefix medical-chatbot-main/frontend run build` (`tsc -b && vite build`) and confirm zero TypeScript errors.
2. **Backend Tests:** Run `py_compile` and FastAPI `TestClient` tests covering `answer_mode="assistant"`, `answer_mode="strict"`, and multimodal attachment validation.
3. **Live End-to-End Check:** Start `medical-chatbot-main/run.py` and verify `POST /api/chat/stream` with `"give me medicines and purpose of thyroid"` in `assistant` mode returns both thyroid purpose + medications alongside `[p. N]` encyclopedia citations.
