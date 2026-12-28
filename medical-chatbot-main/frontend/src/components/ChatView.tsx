import { useEffect, useRef, useState } from "react";
import { FileText, Image as ImageIcon, Paperclip, Send, Square, X } from "lucide-react";
import type { AnswerMode, AttachmentPayload, ChatMessage, RetrievalMode } from "../types/api";
import { MessageCard } from "./MessageCard";

const STARTER_PROMPTS = [
  {
    title: "Thyroid Function & Medicines",
    desc: "Hormone regulation, hypothyroidism, and standard treatments",
    prompt: "What is the purpose of the thyroid gland and what medicines treat thyroid disorders?",
  },
  {
    title: "Type 2 Diabetes Overview",
    desc: "Causes, warning signs, and management approaches",
    prompt: "What are the primary causes, symptoms, and treatments for Type 2 diabetes?",
  },
  {
    title: "Hypertension Management",
    desc: "Diagnostic thresholds and antihypertensive options",
    prompt: "How is hypertension diagnosed and what lifestyle or medication options exist?",
  },
  {
    title: "Asthma & Bronchodilators",
    desc: "Triggers, airway inflammation, and rescue vs. controller therapy",
    prompt: "What triggers asthma attacks and how do bronchodilators help?",
  },
];

interface ChatViewProps {
  messages: ChatMessage[];
  draft: string;
  onDraftChange: (value: string) => void;
  retrievalMode: RetrievalMode;
  onRetrievalModeChange: (mode: RetrievalMode) => void;
  answerMode: AnswerMode;
  onAnswerModeChange: (mode: AnswerMode) => void;
  attachments: AttachmentPayload[];
  onAddAttachments: (files: FileList) => void;
  onRemoveAttachment: (index: number) => void;
  attachmentError: string | null;
  isStreaming: boolean;
  onSend: (overrideText?: string) => void;
  onStop: () => void;
  onRegenerate: () => void;
}

export function ChatView({
  messages,
  draft,
  onDraftChange,
  retrievalMode,
  onRetrievalModeChange,
  answerMode,
  onAnswerModeChange,
  attachments,
  onAddAttachments,
  onRemoveAttachment,
  attachmentError,
  isStreaming,
  onSend,
  onStop,
  onRegenerate,
}: ChatViewProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [autoScroll, setAutoScroll] = useState(true);

  useEffect(() => {
    if (autoScroll && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, autoScroll]);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 180)}px`;
    }
  }, [draft]);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 90;
    setAutoScroll(nearBottom);
  };

  let lastAssistantIdx = -1;
  messages.forEach((m, idx) => {
    if (m.role === "assistant") lastAssistantIdx = idx;
  });

  const canSubmit = draft.trim().length > 0 || attachments.length > 0;

  return (
    <section className="flex min-h-0 flex-1 flex-col" aria-label="Clinical chat">
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className="flex-1 overflow-y-auto px-4 py-6 sm:px-6"
      >
        {messages.length === 0 ? (
          <div className="mx-auto my-6 max-w-3xl text-center">
            <span className="inline-block rounded-full bg-brand-soft px-3 py-1 text-xs font-semibold text-brand">
              Smart Clinical AI · Hybrid RAG
            </span>
            <h2 className="mt-3 text-2xl font-bold tracking-tight text-ink">
              Ask any medical question or upload a report
            </h2>
            <p className="mx-auto mt-2 max-w-xl text-sm text-muted">
              MediBot combines 7,079 indexed passages from{" "}
              <em>The Gale Encyclopedia of Medicine</em> with clinical AI reasoning and supports
              lab reports, prescriptions, and PDFs.
            </p>

            <div className="mt-6 grid grid-cols-1 gap-3 text-left sm:grid-cols-2">
              {STARTER_PROMPTS.map((item) => (
                <button
                  key={item.title}
                  type="button"
                  onClick={() => onSend(item.prompt)}
                  className="flex flex-col gap-1 rounded-xl border border-line bg-card p-4 shadow-xs transition-all hover:-translate-y-0.5 hover:border-brand hover:shadow-sm cursor-pointer"
                >
                  <span className="text-sm font-semibold text-ink">{item.title}</span>
                  <span className="text-xs text-muted">{item.desc}</span>
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto flex max-w-3xl flex-col gap-5" role="log" aria-live="polite">
            {messages.map((msg, idx) => (
              <MessageCard
                key={msg.id}
                message={msg}
                isLastAssistant={idx === lastAssistantIdx}
                isStreaming={isStreaming}
                onRegenerate={onRegenerate}
                onSelectFollowUp={(q) => onSend(q)}
              />
            ))}
          </div>
        )}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (canSubmit) onSend();
        }}
        className="px-4 pb-3 pt-2 sm:px-6"
      >
        <div className="mx-auto max-w-3xl rounded-2xl border border-line bg-card p-3 shadow-md">
          {attachments.length > 0 && (
            <div className="mb-2 flex flex-wrap gap-2">
              {attachments.map((att, idx) => (
                <span
                  key={`${att.name}-${idx}`}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-subtle px-2.5 py-1 text-xs text-ink"
                >
                  {att.mime_type === "application/pdf" ? (
                    <FileText className="h-3.5 w-3.5 text-brand" />
                  ) : (
                    <ImageIcon className="h-3.5 w-3.5 text-brand" />
                  )}
                  <span className="max-w-44 truncate">{att.name}</span>
                  <button
                    type="button"
                    onClick={() => onRemoveAttachment(idx)}
                    className="rounded p-0.5 text-muted hover:bg-danger-soft hover:text-danger cursor-pointer"
                    aria-label={`Remove ${att.name}`}
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              ))}
            </div>
          )}

          {attachmentError && (
            <div className="mb-2 rounded-lg bg-danger-soft px-3 py-1.5 text-xs text-danger">
              {attachmentError}
            </div>
          )}

          <textarea
            ref={textareaRef}
            rows={1}
            value={draft}
            onChange={(e) => onDraftChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                if (canSubmit) onSend();
              }
            }}
            placeholder="Ask a medical question or attach a prescription, lab image, or PDF…"
            aria-label="Medical question"
            className="max-h-44 min-h-7 w-full resize-none bg-transparent px-1.5 py-1 text-sm text-ink placeholder:text-muted focus:outline-none"
          />

          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp,application/pdf"
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onAddAttachments(e.target.files);
                e.target.value = "";
              }
            }}
          />

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={isStreaming || attachments.length >= 3}
                className="inline-flex items-center gap-1.5 rounded-md border border-line bg-subtle px-2.5 py-1 text-xs font-medium text-ink hover:border-brand disabled:opacity-50 cursor-pointer"
                title="Attach image or PDF (max 3 files, 10 MB each)"
              >
                <Paperclip className="h-3.5 w-3.5 text-brand" />
                <span>Attach</span>
              </button>

              <label className="inline-flex items-center gap-1.5 text-xs text-muted">
                <span>Mode</span>
                <select
                  value={answerMode}
                  onChange={(e) => onAnswerModeChange(e.target.value as AnswerMode)}
                  aria-label="Answer mode"
                  className="rounded-md border border-line bg-subtle px-2 py-1 text-xs text-ink"
                >
                  <option value="assistant">Smart AI</option>
                  <option value="strict">Strict PDF</option>
                </select>
              </label>

              <label className="inline-flex items-center gap-1.5 text-xs text-muted">
                <span>Retrieval</span>
                <select
                  value={retrievalMode}
                  onChange={(e) => onRetrievalModeChange(e.target.value as RetrievalMode)}
                  aria-label="Retrieval mode"
                  className="rounded-md border border-line bg-subtle px-2 py-1 text-xs text-ink"
                >
                  <option value="hybrid">Hybrid (RRF)</option>
                  <option value="semantic">Semantic (FAISS)</option>
                  <option value="keyword">Keyword (TF-IDF)</option>
                </select>
              </label>
            </div>

            <div className="flex items-center gap-2">
              {isStreaming ? (
                <button
                  type="button"
                  onClick={onStop}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-danger-soft px-3.5 py-2 text-xs font-semibold text-danger hover:opacity-90 cursor-pointer"
                >
                  <Square className="h-3.5 w-3.5 fill-current" />
                  <span>Stop</span>
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!canSubmit}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-brand px-4 py-2 text-xs font-semibold text-brand-ink hover:bg-brand-strong disabled:cursor-not-allowed disabled:opacity-50 transition-colors cursor-pointer"
                >
                  <span>Send</span>
                  <Send className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>
        </div>

        <p className="mx-auto mt-2 max-w-3xl text-center text-[11px] text-muted">
          MediBot is an AI medical reference assistant grounded in{" "}
          <em>The Gale Encyclopedia of Medicine</em> and clinical knowledge — not a substitute for
          professional medical advice.
        </p>
      </form>
    </section>
  );
}
