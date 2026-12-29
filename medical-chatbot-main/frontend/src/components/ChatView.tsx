import { useEffect, useRef, useState } from "react";
import { Loader2, Paperclip, Send, Square } from "lucide-react";
import type {
  ActiveReport,
  AnswerMode,
  ChatMessage,
  FeedbackRating,
  FeedbackReason,
  HealthResponse,
  LabValueItem,
  RetrievalMode,
} from "../types/api";

const SOURCE_SHORT_LABELS: Record<string, string> = {
  who_guidelines: "WHO",
  icmr_guidelines: "ICMR",
  medlineplus_topics: "MedlinePlus",
  pmc_open_access: "PMC",
  gale_encyclopedia: "Gale",
};
import type { CiteClickTarget } from "./MarkdownBody";
import { MessageCard } from "./MessageCard";
import { ReportConfirmationCard } from "./ReportConfirmationCard";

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
  activeReport: ActiveReport | null;
  extractingReport: boolean;
  reportError: string | null;
  onRequestUpload: () => void;
  onUpdateReportValues: (values: LabValueItem[]) => void;
  onToggleReportConfirm: (confirmed: boolean) => void;
  onDeleteReport: () => void;
  isStreaming: boolean;
  health?: HealthResponse | null;
  onSend: (overrideText?: string) => void;
  onStop: () => void;
  onRegenerate: () => void;
  onInspectEvidence?: (message: ChatMessage, target?: CiteClickTarget) => void;
  onFeedback?: (messageId: string, rating: FeedbackRating, reason?: FeedbackReason) => void;
}

export function ChatView({
  messages,
  draft,
  onDraftChange,
  retrievalMode,
  onRetrievalModeChange,
  answerMode,
  onAnswerModeChange,
  activeReport,
  extractingReport,
  reportError,
  onRequestUpload,
  onUpdateReportValues,
  onToggleReportConfirm,
  onDeleteReport,
  isStreaming,
  health,
  onSend,
  onStop,
  onRegenerate,
  onInspectEvidence,
  onFeedback,
}: ChatViewProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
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

  const needsReportConfirmation = Boolean(activeReport && !activeReport.confirmed);
  const canSubmit =
    !needsReportConfirmation &&
    !extractingReport &&
    (draft.trim().length > 0 || Boolean(activeReport?.confirmed));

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
              MediBot combines{" "}
              {(health?.total_chunks ?? 7517).toLocaleString()} indexed passages across multiple
              medical references with clinical AI reasoning and two-step report value confirmation.
            </p>

            {(() => {
              const activeSources = (health?.indexed_sources ?? []).filter(
                (s) => s.chunk_count > 0,
              );
              if (activeSources.length === 0) return null;
              return (
                <div className="mt-3 flex flex-wrap items-center justify-center gap-1.5">
                  {activeSources.map((src) => (
                    <span
                      key={src.source_id}
                      title={`${src.title} · ${src.chunk_count.toLocaleString()} chunks`}
                      className="inline-flex items-center gap-1 rounded-full border border-line bg-card px-2.5 py-0.5 text-[11px] font-medium text-ink"
                    >
                      <span>{SOURCE_SHORT_LABELS[src.source_id] ?? src.title}</span>
                      <span className="font-mono text-[10px] text-muted">
                        {src.chunk_count.toLocaleString()}
                      </span>
                    </span>
                  ))}
                </div>
              );
            })()}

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
                onInspectEvidence={onInspectEvidence}
                onFeedback={onFeedback}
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
        {extractingReport && (
          <div className="mx-auto mb-2.5 flex max-w-3xl items-center gap-2 rounded-xl border border-line bg-card px-3.5 py-2.5 text-xs text-muted shadow-xs">
            <Loader2 className="h-4 w-4 animate-spin text-brand" />
            <span>Extracting lab values from report (store=false)…</span>
          </div>
        )}

        {activeReport && (
          <ReportConfirmationCard
            report={activeReport}
            onUpdateValues={onUpdateReportValues}
            onToggleConfirm={onToggleReportConfirm}
            onDeleteReport={onDeleteReport}
          />
        )}

        <div className="mx-auto max-w-3xl rounded-2xl border border-line bg-card p-3 shadow-md">
          {reportError && (
            <div className="mb-2 rounded-lg bg-danger-soft px-3 py-1.5 text-xs text-danger">
              {reportError}
            </div>
          )}

          {needsReportConfirmation && (
            <div className="mb-2 rounded-lg bg-amber-500/12 px-3 py-1.5 text-xs text-amber-700 dark:text-amber-300">
              Please click <strong>Confirm Values</strong> (or <strong>Delete Report</strong>) above before sending.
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
            placeholder="Ask a medical question or attach a lab report / PDF…"
            aria-label="Medical question"
            className="max-h-44 min-h-7 w-full resize-none bg-transparent px-1.5 py-1 text-sm text-ink placeholder:text-muted focus:outline-none"
          />

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={onRequestUpload}
                disabled={isStreaming || extractingReport}
                className="inline-flex items-center gap-1.5 rounded-md border border-line bg-subtle px-2.5 py-1 text-xs font-medium text-ink hover:border-brand disabled:opacity-50 cursor-pointer"
                title="Upload medical report (requires consent)"
              >
                <Paperclip className="h-3.5 w-3.5 text-brand" />
                <span>Attach Report</span>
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
                  <option value="hybrid_rerank">Hybrid + Reranker</option>
                  <option value="hybrid">Hybrid (RRF)</option>
                  <option value="semantic">Semantic (FAISS)</option>
                  <option value="keyword">Keyword (BM25)</option>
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
          MediBot EvidenceLens is a medical reference prototype — not a substitute for professional
          medical advice, diagnosis, or emergency care.
        </p>
      </form>
    </section>
  );
}
