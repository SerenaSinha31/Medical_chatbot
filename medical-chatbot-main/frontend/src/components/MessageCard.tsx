import { useState } from "react";
import { Check, Copy, FileText, Image as ImageIcon, Loader2, RefreshCw, Sparkles } from "lucide-react";
import type { ChatMessage } from "../types/api";
import { MarkdownBody } from "./MarkdownBody";
import { SourcesPanel } from "./SourcesPanel";

interface MessageCardProps {
  message: ChatMessage;
  isLastAssistant: boolean;
  isStreaming: boolean;
  onRegenerate: () => void;
  onSelectFollowUp: (question: string) => void;
}

export function MessageCard({
  message,
  isLastAssistant,
  isStreaming,
  onRegenerate,
  onSelectFollowUp,
}: MessageCardProps) {
  const [copied, setCopied] = useState(false);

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
      <div className="min-w-0 max-w-[min(740px,88%)] flex-1 rounded-2xl rounded-tl-sm border border-line bg-card px-4 py-3.5 shadow-sm">
        {message.statusText && (
          <div className="mb-2 inline-flex items-center gap-2 rounded-full bg-subtle px-3 py-1 text-xs font-medium text-muted">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-brand" />
            <span>{message.statusText}</span>
          </div>
        )}

        {message.content && (
          <div className={message.isError ? "text-danger" : ""}>
            <MarkdownBody content={message.content} />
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

            {typeof message.latencyMs === "number" && (
              <span className="rounded-full border border-line bg-subtle px-2.5 py-0.5 text-[11px] font-mono text-muted">
                {(message.latencyMs / 1000).toFixed(1)}s
              </span>
            )}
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
