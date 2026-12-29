import { useState } from "react";
import { BookOpen, ChevronDown, ChevronRight } from "lucide-react";
import type { SourceItem } from "../types/api";

interface SourcesPanelProps {
  sources?: SourceItem[];
}

export function SourcesPanel({ sources }: SourcesPanelProps) {
  const [open, setOpen] = useState(false);

  if (!sources || sources.length === 0) {
    return null;
  }

  return (
    <div className="mt-3 border-t border-line pt-2.5">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        className="flex items-center gap-1.5 text-xs font-semibold text-muted hover:text-ink transition-colors cursor-pointer"
        aria-expanded={open}
      >
        {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
        <BookOpen className="h-3.5 w-3.5 text-brand" />
        <span>Evidence &amp; Sources ({sources.length} passages)</span>
      </button>

      {open && (
        <div className="mt-2.5 flex flex-col gap-2">
          {sources.map((src, idx) => {
            const matchPct = Math.round((src.score ?? 0) * 100);
            return (
              <div
                key={`${src.source}-${src.page}-${idx}`}
                className="rounded-lg border border-line bg-subtle p-3 text-xs"
              >
                <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-ink">
                    {idx + 1}.{" "}
                    {src.display_label ||
                      (src.page !== "" ? `${src.source} — Page ${src.page}` : src.source)}
                  </span>
                  <div className="flex items-center gap-1.5">
                    <span className="rounded-full border border-line bg-card px-2 py-0.5 text-[11px] font-medium text-muted">
                      {src.retrieval_method}
                    </span>
                    <span className="rounded-full border border-line bg-card px-2 py-0.5 text-[11px] font-medium text-brand">
                      {matchPct}% match
                    </span>
                  </div>
                </div>
                <div className="mb-2 h-1 w-full overflow-hidden rounded-full bg-card">
                  <div
                    className="h-full rounded-full bg-brand transition-all"
                    style={{ width: `${Math.max(8, Math.min(100, matchPct))}%` }}
                  />
                </div>
                <p className="whitespace-pre-wrap leading-relaxed text-muted">{src.excerpt}</p>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
