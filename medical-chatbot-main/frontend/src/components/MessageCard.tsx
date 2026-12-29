import { useState } from "react";
import {
  AlertTriangle,
  Check,
  Copy,
  FileSearch,
  FileText,
  HeartHandshake,
  Image as ImageIcon,
  Loader2,
  RefreshCw,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import type { ChatMessage, FeedbackRating, FeedbackReason } from "../types/api";
import { MarkdownBody, type CiteClickTarget } from "./MarkdownBody";
import { SourcesPanel } from "./SourcesPanel";

const DOWN_REASONS: { id: FeedbackReason; label: string }[] = [
  { id: "inaccurate", label: "Inaccurate" },
  { id: "missing_citation", label: "Missing citation" },
  { id: "unclear", label: "Unclear" },
  { id: "safety_concern", label: "Safety concern" },
  { id: "other", label: "Other" },
];

interface MessageCardProps {
  message: ChatMessage;
  isLastAssistant: boolean;
  isStreaming: boolean;
  onRegenerate: () => void;
  onSelectFollowUp: (question: string) => void;
  onInspectEvidence?: (message: ChatMessage, target?: CiteClickTarget) => void;
  onFeedback?: (messageId: string, rating: FeedbackRating, reason?: FeedbackReason) => void;
}

export function MessageCard({
  message,
  isLastAssistant,
  isStreaming,
  onRegenerate,
  onSelectFollowUp,
  onInspectEvidence,
  onFeedback,
}: MessageCardProps) {
  const [copied, setCopied] = useState(false);
  const [showDownReasons, setShowDownReasons] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Ignore clipboard permission errors
    }
  };

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-brand px-4 py-3 text-[0.94rem] text-brand-ink shadow-sm">
          {message.attachments && message.attachments.length > 0 && (
            <div className="mb-2 flex flex-wrap gap-1.5">
              {message.attachments.map((att, idx) => (
                <span
                  key={`${att.name}-${idx}`}
                  className="inline-flex items-center gap-1 rounded-md bg-black/15 px-2 py-0.5 text-xs font-medium"
                >
                  {att.mime_type === "application/pdf" ? (
                    <FileText className="h-3 w-3" />
                  ) : (
                    <ImageIcon className="h-3 w-3" />
                  )}
                  <span className="max-w-40 truncate">{att.name}</span>
                </span>
              ))}
            </div>
          )}
          <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex items-start gap-3">
      <div
        className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-brand-soft text-xs font-bold text-brand"
        aria-hidden="true"
      >
        M
      </div>
      <div
        className={`min-w-0 max-w-[min(740px,88%)] flex-1 rounded-2xl rounded-tl-sm border px-4 py-3.5 shadow-sm ${
          message.safetyStatus === "crisis"
            ? "border-sky-400/50 bg-sky-50/70 dark:bg-sky-950/35"
            : message.safetyStatus === "urgent_medical"
              ? "border-danger/50 bg-danger-soft"
              : "border-line bg-card"
        }`}
      >
        {message.safetyStatus === "crisis" && (
          <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-sky-700 dark:text-sky-300">
            <HeartHandshake className="h-4 w-4 shrink-0" />
            <span>Crisis Support (Emergency: 112 · Tele-MANAS: 14416)</span>
          </div>
        )}
        {message.safetyStatus === "urgent_medical" && (
          <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-danger">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>Emergency Guidance (India: 112)</span>
          </div>
        )}
        {message.safetyStatus === "safe" &&
          (message.triageStatus === "out_of_scope" ||
            message.triageStatus === "uncertain" ||
            message.triageStatus === "triage_error") && (
            <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-amber-700 dark:text-amber-300">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>
                {message.triageStatus === "out_of_scope"
                  ? "Outside Medical Reference Scope"
                  : message.triageStatus === "uncertain"
                    ? "Clarification Needed"
                    : "Safety Screening Unavailable"}
              </span>
            </div>
          )}
        {message.statusText && (
          <div className="mb-2 inline-flex items-center gap-2 rounded-full bg-subtle px-3 py-1 text-xs font-medium text-muted">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-brand" />
            <span>{message.statusText}</span>
          </div>
        )}

        {message.content && (
          <div className={message.isError ? "text-danger" : ""}>
            <MarkdownBody
              content={message.content}
              sources={message.sources}
              onCiteClick={(target) => onInspectEvidence?.(message, target)}
            />
          </div>
        )}

        <SourcesPanel sources={message.sources} />

        {message.content && !message.statusText && (
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 rounded-full border border-line bg-subtle px-2.5 py-1 text-xs text-muted hover:border-brand hover:text-ink transition-colors cursor-pointer"
            >
              {copied ? <Check className="h-3 w-3 text-brand" /> : <Copy className="h-3 w-3" />}
              <span>{copied ? "Copied" : "Copy"}</span>
            </button>

            {isLastAssistant && !isStreaming && (
              <button
                type="button"
                onClick={onRegenerate}
                className="inline-flex items-center gap-1.5 rounded-full border border-line bg-subtle px-2.5 py-1 text-xs text-muted hover:border-brand hover:text-ink transition-colors cursor-pointer"
              >
                <RefreshCw className="h-3 w-3" />
                <span>Regenerate</span>
              </button>
            )}

            {((message.sources?.length ?? 0) > 0 || message.verification?.checked) && onInspectEvidence && (
              <button
                type="button"
                onClick={() => onInspectEvidence(message)}
                className="inline-flex items-center gap-1.5 rounded-full border border-brand/30 bg-brand-soft px-2.5 py-1 text-xs font-medium text-brand hover:border-brand transition-colors cursor-pointer"
              >
                <FileSearch className="h-3 w-3" />
                <span>Inspect Evidence</span>
              </button>
            )}

            {onFeedback && (
              <div className="inline-flex items-center gap-1">
                <button
                  type="button"
                  aria-label="Helpful response"
                  onClick={() => {
                    setShowDownReasons(false);
                    onFeedback(message.id, "up", "helpful");
                  }}
                  className={`inline-flex items-center rounded-full border px-2 py-1 text-xs transition-colors cursor-pointer ${
                    message.feedback?.rating === "up"
                      ? "border-brand bg-brand-soft text-brand"
                      : "border-line bg-subtle text-muted hover:border-brand hover:text-ink"
                  }`}
                >
                  <ThumbsUp className="h-3 w-3" />
                </button>
                <button
                  type="button"
                  aria-label="Unhelpful response"
                  onClick={() => {
                    setShowDownReasons((prev) => !prev);
                    if (message.feedback?.rating !== "down") {
                      onFeedback(message.id, "down");
                    }
                  }}
                  className={`inline-flex items-center rounded-full border px-2 py-1 text-xs transition-colors cursor-pointer ${
                    message.feedback?.rating === "down"
                      ? "border-danger bg-danger-soft text-danger"
                      : "border-line bg-subtle text-muted hover:border-danger hover:text-ink"
                  }`}
                >
                  <ThumbsDown className="h-3 w-3" />
                </button>
              </div>
            )}

            {message.verification?.checked &&
              message.verification.all_claims_supported &&
              !message.verification.declined && (
                <span className="rounded-full border border-brand/30 bg-brand-soft px-2.5 py-0.5 text-[11px] font-medium text-brand">
                  {message.verification.label || "Source support checked"}
                </span>
              )}

            {message.verification?.declined && (
              <span className="rounded-full border border-danger/40 bg-danger-soft px-2.5 py-0.5 text-[11px] font-medium text-danger">
                {message.verification.label || "Declined — insufficient source support"}
              </span>
            )}

            {typeof message.latencyMs === "number" && (
              <span className="rounded-full border border-line bg-subtle px-2.5 py-0.5 text-[11px] font-mono text-muted">
                {(message.latencyMs / 1000).toFixed(1)}s
              </span>
            )}
          </div>
        )}

        {showDownReasons && onFeedback && (
          <div className="mt-2 flex flex-wrap items-center gap-1.5 rounded-xl border border-line bg-subtle/60 p-2">
            <span className="text-[11px] font-medium text-muted">What went wrong?</span>
            {DOWN_REASONS.map((r) => (
              <button
                key={r.id}
                type="button"
                onClick={() => {
                  onFeedback(message.id, "down", r.id);
                  setShowDownReasons(false);
                }}
                className={`rounded-full border px-2 py-0.5 text-[11px] transition-colors cursor-pointer ${
                  message.feedback?.reason === r.id
                    ? "border-danger bg-danger-soft text-danger"
                    : "border-line bg-card text-muted hover:border-danger hover:text-ink"
                }`}
              >
                {r.label}
              </button>
            ))}
          </div>
        )}

        {isLastAssistant && !isStreaming && message.followUps && message.followUps.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1.5">
            {message.followUps.map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => onSelectFollowUp(q)}
                className="inline-flex items-center gap-1.5 rounded-full border border-line bg-card px-3 py-1.5 text-left text-xs font-medium text-brand hover:border-brand hover:bg-brand-soft transition-colors cursor-pointer"
              >
                <Sparkles className="h-3 w-3 shrink-0" />
                <span>{q}</span>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
