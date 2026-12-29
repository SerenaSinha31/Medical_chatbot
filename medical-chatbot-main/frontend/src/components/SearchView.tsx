import React, { useState } from "react";
import { ArrowRight, Loader2, Search } from "lucide-react";
import { searchEncyclopedia } from "../services/api";
import type { RetrievalMode, SearchResponse } from "../types/api";

interface SearchViewProps {
  onAskAboutPassage: (promptText: string) => void;
}

function highlightQuery(text: string, query: string): React.ReactNode {
  const terms = query
    .trim()
    .split(/\s+/)
    .filter((t) => t.length >= 3)
    .slice(0, 6);
  if (terms.length === 0) return text;

  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const regex = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = text.split(regex);

  return parts.map((part, idx) =>
    regex.test(part) ? (
      <mark key={`hl-${idx}`} className="rounded bg-brand-soft px-0.5 text-brand font-medium">
        {part}
      </mark>
    ) : (
      <React.Fragment key={`plain-${idx}`}>{part}</React.Fragment>
    ),
  );
}

export function SearchView({ onAskAboutPassage }: SearchViewProps) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rerank");
  const [limit, setLimit] = useState(6);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SearchResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = query.trim();
    if (!cleaned) return;
    setLoading(true);
    setError(null);
    try {
      const data = await searchEncyclopedia(cleaned, limit, mode);
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="flex-1 overflow-y-auto px-4 py-6 sm:px-6" aria-label="Encyclopedia search">
      <div className="mx-auto max-w-4xl">
        <form onSubmit={handleSubmit} className="flex flex-wrap gap-2">
          <div className="relative min-w-[240px] flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search encyclopedia passages (e.g., levothyroxine, insulin resistance, migraine)…"
              aria-label="Search encyclopedia passages"
              required
              className="w-full rounded-lg border border-line bg-card py-2.5 pl-9 pr-3 text-sm text-ink placeholder:text-muted"
            />
          </div>

          <select
            value={mode}
            onChange={(e) => setMode(e.target.value as RetrievalMode)}
            aria-label="Search mode"
            className="rounded-lg border border-line bg-card px-3 py-2.5 text-sm text-ink"
          >
            <option value="hybrid_rerank">Hybrid + Reranker</option>
            <option value="hybrid">Hybrid</option>
            <option value="semantic">Semantic</option>
            <option value="keyword">Keyword</option>
          </select>

          <select
            value={limit}
            onChange={(e) => setLimit(Number(e.target.value))}
            aria-label="Result limit"
            className="rounded-lg border border-line bg-card px-3 py-2.5 text-sm text-ink"
          >
            <option value={6}>6 results</option>
            <option value={10}>10 results</option>
            <option value={15}>15 results</option>
          </select>

          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg bg-brand px-4 py-2.5 text-sm font-semibold text-brand-ink hover:bg-brand-strong disabled:opacity-50 cursor-pointer"
          >
            {loading && <Loader2 className="h-4 w-4 animate-spin" />}
            <span>Search</span>
          </button>
        </form>

        {error && (
          <div className="mt-4 rounded-lg border border-danger/30 bg-danger-soft px-4 py-3 text-sm text-danger">
            {error}
          </div>
        )}

        {result && (
          <div className="mt-4">
            <div className="mb-3 text-xs font-medium text-muted">
              Found {result.results.length} passages across{" "}
              {result.total_indexed_chunks.toLocaleString()} chunks in {result.retrieval_ms} ms (
              {result.retrieval_mode}).
            </div>

            <div className="flex flex-col gap-3">
              {result.results.map((item, idx) => {
                const matchPct = Math.round(item.score * 100);
                return (
                  <article
                    key={`${item.source}-${item.page}-${idx}`}
                    className="rounded-xl border border-line bg-card p-4 shadow-xs"
                  >
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-ink">
                        {item.display_label ||
                          (item.page !== "" ? `${item.source} — Page ${item.page}` : item.source)}
                      </span>
                      <span className="rounded-full border border-line bg-subtle px-2.5 py-0.5 text-xs font-medium text-brand">
                        {matchPct}% match · {item.retrieval_method}
                      </span>
                    </div>
                    <p className="whitespace-pre-wrap text-xs leading-relaxed text-muted">
                      {highlightQuery(item.excerpt, result.query)}
                    </p>
                    <div className="mt-3 flex justify-end">
                      <button
                        type="button"
                        onClick={() =>
                          onAskAboutPassage(
                            `Explain the clinical details from ${item.display_label || item.source} regarding: ${result.query}`,
                          )
                        }
                        className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-subtle px-3 py-1.5 text-xs font-medium text-ink hover:border-brand hover:text-brand transition-colors cursor-pointer"
                      >
                        <span>Ask MediBot about this</span>
                        <ArrowRight className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
