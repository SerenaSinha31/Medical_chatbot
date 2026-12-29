import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  ExternalLink,
  FileSearch,
  ShieldAlert,
  X,
} from "lucide-react";
import type { ChatMessage } from "../types/api";

interface EvidencePanelProps {
  message: ChatMessage | null;
  highlightedPage?: number;
  highlightedSourceIndex?: number;
  onSelectPage: (page: number) => void;
  onClose: () => void;
}

function getOriginBadge(src: { title?: string; source: string; url?: string }): string {
  const hay = `${src.title ?? ""} ${src.source} ${src.url ?? ""}`.toLowerCase();
  if (hay.includes("who")) return "WHO";
  if (hay.includes("medlineplus")) return "MedlinePlus";
  if (hay.includes("pmc")) return "PMC";
  if (hay.includes("icmr")) return "ICMR";
  if (hay.includes("gale")) return "Gale";
  return "Reference";
}

export function EvidencePanel({
  message,
  highlightedPage,
  highlightedSourceIndex,
  onSelectPage,
  onClose,
}: EvidencePanelProps) {
  const passageRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const [claimFilter, setClaimFilter] = useState<"all" | "supported" | "flagged">("all");

  useEffect(() => {
    if (highlightedSourceIndex !== undefined) {
      const el = passageRefs.current[`idx:${highlightedSourceIndex}`];
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "nearest" });
        return;
      }
    }
    if (highlightedPage === undefined) return;
    const key = String(highlightedPage);
    const el = passageRefs.current[key];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [highlightedPage, highlightedSourceIndex, message?.id]);

  if (!message) return null;

  const sources = message.sources ?? [];
  const verification = message.verification;
  const claims = verification?.claims ?? [];
  const filteredClaims = claims.filter((c) => {
    if (claimFilter === "supported") return c.status === "supported";
    if (claimFilter === "flagged") return c.status !== "supported";
    return true;
  });

  return (
    <aside
      aria-label="Evidence and claim inspector"
      className="fixed inset-0 z-50 flex justify-end bg-black/40 lg:static lg:inset-auto lg:z-auto lg:block lg:w-[400px] lg:shrink-0 lg:border-l lg:border-line lg:bg-card"
    >
      <div className="flex h-full w-full max-w-md flex-col bg-card shadow-xl lg:max-w-none lg:shadow-none">
        <div className="flex items-center justify-between border-b border-line px-4 py-3">
          <div className="flex items-center gap-2">
            <FileSearch className="h-4 w-4 text-brand" />
            <h2 className="text-sm font-semibold text-ink">Evidence &amp; Claim Inspector</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close evidence panel"
            className="rounded-lg p-1 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-5">
          {verification?.checked && (
            <section className="rounded-xl border border-line bg-subtle/60 p-3">
              <div className="flex items-start gap-2">
                {verification.declined ? (
                  <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-danger" />
                ) : verification.all_claims_supported ? (
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-brand" />
                ) : (
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
                )}
                <div className="min-w-0 flex-1">
                  <p className="text-xs font-semibold text-ink">
                    {verification.declined
                      ? verification.label || "Declined — insufficient source support"
                      : verification.all_claims_supported
                        ? verification.label || "Source support checked"
                        : "Claim support incomplete — not all claims confirmed"}
                  </p>
                  {verification.invalid_cited_pages.length > 0 && (
                    <p className="mt-1 text-[11px] text-danger">
                      Unmatched page citations: {verification.invalid_cited_pages.join(", ")}
                    </p>
                  )}
                </div>
              </div>

              {claims.length > 0 && (
                <div className="mt-3 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                      Claim-Level Check ({filteredClaims.length}/{claims.length})
                    </p>
                    <div className="inline-flex rounded-lg border border-line bg-card p-0.5 text-[10px]">
                      {(["all", "supported", "flagged"] as const).map((tab) => (
                        <button
                          key={tab}
                          type="button"
                          onClick={() => setClaimFilter(tab)}
                          className={`rounded-md px-2 py-0.5 font-medium capitalize transition-colors cursor-pointer ${
                            claimFilter === tab
                              ? "bg-brand-soft text-brand"
                              : "text-muted hover:text-ink"
                          }`}
                        >
                          {tab}
                        </button>
                      ))}
                    </div>
                  </div>
                  {filteredClaims.map((item, idx) => {
                    const isSupported = item.status === "supported";
                    const isContradicted = item.status === "contradicted";
                    return (
                      <div
                        key={`${idx}-${item.claim.slice(0, 24)}`}
                        className="rounded-lg border border-line bg-card p-2.5 text-xs"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span
                            className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                              isSupported
                                ? "bg-brand-soft text-brand"
                                : isContradicted
                                  ? "bg-danger-soft text-danger"
                                  : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                            }`}
                          >
                            {isSupported ? (
                              <CheckCircle2 className="h-3 w-3" />
                            ) : (
                              <AlertCircle className="h-3 w-3" />
                            )}
                            {item.status}
                          </span>
                          {item.supporting_pages.length > 0 && (
                            <div className="flex flex-wrap gap-1">
                              {item.supporting_pages.map((p) => (
                                <button
                                  key={p}
                                  type="button"
                                  onClick={() => onSelectPage(p)}
                                  className="cite-badge cursor-pointer hover:opacity-80"
                                >
                                  p. {p}
                                </button>
                              ))}
                            </div>
                          )}
                        </div>
                        <p className="mt-1.5 font-medium text-ink">{item.claim}</p>
                        {item.evidence_quote && (
                          <blockquote className="mt-1.5 border-l-2 border-brand/40 pl-2 text-[11px] italic text-muted">
                            &ldquo;{item.evidence_quote}&rdquo;
                          </blockquote>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </section>
          )}

          <section className="space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-muted">
                <BookOpen className="h-3.5 w-3.5" />
                <span>Retrieved Passages ({sources.length})</span>
              </h3>
              {highlightedSourceIndex !== undefined ? (
                <span className="text-[11px] font-medium text-brand">
                  Focused: S{highlightedSourceIndex + 1}
                </span>
              ) : highlightedPage !== undefined ? (
                <span className="text-[11px] font-medium text-brand">
                  Focused: p. {highlightedPage}
                </span>
              ) : null}
            </div>

            {sources.length === 0 ? (
              <p className="rounded-xl border border-line bg-subtle/50 p-3 text-xs text-muted">
                No retrieved reference passages were attached to this response.
              </p>
            ) : (
              sources.map((src, idx) => {
                const pageStr = String(src.page);
                const isHighlighted =
                  (highlightedSourceIndex !== undefined && highlightedSourceIndex === idx) ||
                  (highlightedPage !== undefined && pageStr !== "" && pageStr === String(highlightedPage));
                const pct = Math.max(0, Math.min(100, Math.round(src.score * 100)));

                return (
                  <div
                    key={`${src.source}-${pageStr}-${idx}`}
                    ref={(el) => {
                      passageRefs.current[`idx:${idx}`] = el;
                      if (pageStr && !passageRefs.current[pageStr]) {
                        passageRefs.current[pageStr] = el;
                      }
                    }}
                    className={`rounded-xl border bg-card p-3 transition-all ${
                      isHighlighted
                        ? "border-brand ring-2 ring-brand/40"
                        : "border-line hover:border-brand/50"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span className="shrink-0 rounded bg-subtle px-1.5 py-0.5 text-[9px] font-semibold uppercase tracking-wide text-muted">
                            {getOriginBadge(src)}
                          </span>
                          <p className="truncate text-xs font-semibold text-ink">
                            {src.display_label || src.title || src.source}
                          </p>
                        </div>
                        {src.section && (
                          <p className="truncate text-[11px] text-muted">{src.section}</p>
                        )}
                      </div>
                      <span className="shrink-0 rounded-full bg-brand-soft px-2 py-0.5 text-[11px] font-semibold text-brand">
                        {src.page !== "" ? `p. ${src.page}` : src.citation_id || `S${idx + 1}`}
                      </span>
                    </div>

                    <div className="mt-2 flex items-center gap-2 text-[10px] text-muted">
                      <span className="rounded bg-subtle px-1.5 py-0.5 font-mono uppercase">
                        {src.retrieval_method}
                      </span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-subtle">
                        <div
                          className="h-full rounded-full bg-brand"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      <span className="font-mono">{src.score.toFixed(2)}</span>
                    </div>

                    <p className="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-ink/90">
                      {src.excerpt}
                    </p>

                    {(src.date || src.licence || src.url) && (
                      <div className="mt-2 flex flex-wrap items-center gap-2 border-t border-line pt-2 text-[10px] text-muted">
                        {src.date && <span>Date: {src.date}</span>}
                        {src.licence && <span>Licence: {src.licence}</span>}
                        {src.url && (
                          <a
                            href={src.url}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center gap-0.5 text-brand hover:underline"
                          >
                            Source <ExternalLink className="h-2.5 w-2.5" />
                          </a>
                        )}
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </section>
        </div>
      </div>
    </aside>
  );
}
