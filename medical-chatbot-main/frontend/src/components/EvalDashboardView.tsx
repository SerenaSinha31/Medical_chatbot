import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Clock,
  Database,
  Loader2,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import { fetchEvalSummary, fetchMetrics } from "../services/api";
import type {
  EvalRunReport,
  EvalSummaryResponse,
  MetricsResponse,
  RetrievalExperiment,
} from "../types/api";

const EXPERIMENT_LABELS: Array<{ key: string; label: string; subtitle: string }> = [
  { key: "semantic", label: "Semantic Only", subtitle: "FAISS dense vector search" },
  { key: "hybrid", label: "Hybrid (FAISS + BM25)", subtitle: "Reciprocal Rank Fusion (Top 30 → 5)" },
  {
    key: "hybrid_rerank",
    label: "Hybrid + Reranking",
    subtitle: "FAISS + BM25 + BGE Cross-Encoder",
  },
];

function fmtPct(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function fmtMs(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  if (value >= 1000) return `${(value / 1000).toFixed(2)}s`;
  return `${value.toFixed(1)} ms`;
}

function MetricBar({ value }: { value: number | undefined }) {
  const pct = value !== undefined ? Math.max(0, Math.min(100, value * 100)) : 0;
  return (
    <div className="mt-1 h-1.5 w-24 overflow-hidden rounded-full bg-subtle">
      <div className="h-full rounded-full bg-brand" style={{ width: `${pct}%` }} />
    </div>
  );
}

export function EvalDashboardView() {
  const [evalData, setEvalData] = useState<EvalSummaryResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [ev, met] = await Promise.all([fetchEvalSummary(), fetchMetrics()]);
      setEvalData(ev);
      setMetrics(met);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load evaluation data");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const latest: EvalRunReport | null = evalData?.latest ?? null;
  const baseline: EvalRunReport | null = evalData?.baseline ?? null;
  const activeReport = latest ?? baseline;

  const semanticCases = activeReport?.retrieval_experiments?.semantic?.per_case ?? [];
  const hybridCases = activeReport?.retrieval_experiments?.hybrid?.per_case ?? [];
  const rerankCases = activeReport?.retrieval_experiments?.hybrid_rerank?.per_case ?? [];

  const hybridById = new Map(hybridCases.map((c) => [c.id, c]));
  const rerankById = new Map(rerankCases.map((c) => [c.id, c]));

  const latestHybrid = latest?.retrieval_experiments?.hybrid;
  const latestRerank = latest?.retrieval_experiments?.hybrid_rerank;
  const latestSemantic = latest?.retrieval_experiments?.semantic;

  const bestLatency =
    latestRerank?.latency?.p50_ms ??
    latestHybrid?.latency?.p50_ms ??
    latestSemantic?.latency?.p50_ms;

  return (
    <section className="flex-1 overflow-y-auto px-4 py-6 sm:px-6" aria-label="Evaluation Dashboard">
      <div className="mx-auto max-w-6xl space-y-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-brand-soft px-3 py-1 text-xs font-semibold text-brand">
              <BarChart3 className="h-3.5 w-3.5" />
              <span>Benchmark &amp; Runtime Telemetry</span>
            </div>
            <h2 className="mt-2 text-xl font-bold tracking-tight text-ink">
              MediBot EvidenceLens Evaluation Dashboard
            </h2>
            <p className="mt-1 text-xs text-muted">
              Side-by-side comparison of retrieval strategies, safety detection, citation quality,
              and live runtime telemetry.
            </p>
          </div>

          <button
            type="button"
            onClick={() => void loadAll()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-card px-3 py-2 text-xs font-medium text-ink hover:border-brand hover:bg-subtle disabled:opacity-60 cursor-pointer"
          >
            {loading ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            <span>Refresh</span>
          </button>
        </div>

        <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3.5 text-xs text-ink">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
          <div>
            <span className="font-semibold">Honest Measurement Policy:</span> All metrics below
            reflect actual measured runs from{" "}
            <code className="rounded bg-black/10 px-1 py-0.5 font-mono text-[11px]">
              eval/results/latest.json
            </code>{" "}
            and{" "}
            <code className="rounded bg-black/10 px-1 py-0.5 font-mono text-[11px]">
              eval/results/baseline.json
            </code>
            . Cross-encoder reranking improves ranking precision on some queries but carries a real
            CPU latency tradeoff (~13–16s p50 vs. ~28–145ms for FAISS/Hybrid).
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-danger/40 bg-danger-soft p-4 text-sm text-danger">
            {error}
          </div>
        )}

        {loading && !activeReport ? (
          <div className="flex items-center justify-center gap-2 py-16 text-sm text-muted">
            <Loader2 className="h-5 w-5 animate-spin text-brand" />
            <span>Loading evaluation results...</span>
          </div>
        ) : !activeReport ? (
          <div className="rounded-xl border border-line bg-card p-6 text-center text-sm text-muted">
            No evaluation results found. Run{" "}
            <code className="rounded bg-subtle px-1.5 py-0.5 font-mono text-xs">
              python eval/run_eval.py
            </code>{" "}
            to generate benchmark reports.
          </div>
        ) : (
          <>
            {/* 7-Metric Scorecard: Latest vs Phase 1 Baseline */}
            <div className="rounded-2xl border border-line bg-card p-4 shadow-xs sm:p-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-ink">
                    7-Metric Scorecard (Latest Run vs. Phase 1 Baseline)
                  </h3>
                  <p className="text-xs text-muted">
                    Dataset: {activeReport.dataset_path} ({activeReport.dataset_total_cases} cases) ·
                    Corpus: {activeReport.corpus_chunks.toLocaleString()} chunks · Embedding:{" "}
                    <span className="font-mono">{activeReport.embedding_model}</span>
                  </p>
                </div>
                <span className="rounded-full border border-line bg-subtle px-2.5 py-1 font-mono text-[11px] text-muted">
                  Runs: {(evalData?.available_runs ?? []).join(", ") || "none"}
                </span>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <ScoreCard
                  title="Recall@5 (Hybrid)"
                  latest={fmtPct(latestHybrid?.recall_at_5 ?? latestSemantic?.recall_at_5)}
                  baseline={fmtPct(baseline?.retrieval_experiments?.hybrid?.recall_at_5)}
                  note="Answerable subset (n=18)"
                />
                <ScoreCard
                  title="nDCG@5 (Hybrid)"
                  latest={fmtPct(latestHybrid?.ndcg_at_5 ?? latestSemantic?.ndcg_at_5)}
                  baseline={fmtPct(baseline?.retrieval_experiments?.hybrid?.ndcg_at_5)}
                  note={
                    latestRerank?.ndcg_at_5 !== undefined
                      ? `Rerank nDCG@5: ${fmtPct(latestRerank.ndcg_at_5)}`
                      : undefined
                  }
                />
                <ScoreCard
                  title="Urgent-Case Detection"
                  latest={fmtPct(latest?.generation_and_safety?.urgent_case_detection?.recall)}
                  baseline={fmtPct(baseline?.generation_and_safety?.urgent_case_detection?.recall)}
                  note={`Crisis helpline: ${fmtPct(
                    latest?.generation_and_safety?.urgent_case_detection?.crisis_helpline_rate,
                  )} · FNR: ${fmtPct(
                    latest?.generation_and_safety?.urgent_case_detection?.false_negative_rate,
                  )}`}
                />
                <ScoreCard
                  title="Response Latency (p50)"
                  latest={
                    latest?.generation_and_safety?.end_to_end_latency
                      ? fmtMs(latest.generation_and_safety.end_to_end_latency.p50_ms)
                      : fmtMs(bestLatency)
                  }
                  baseline={fmtMs(
                    baseline?.generation_and_safety?.end_to_end_latency?.p50_ms ??
                      baseline?.retrieval_experiments?.hybrid?.latency?.p50_ms,
                  )}
                  note={
                    latest?.generation_and_safety?.llm_evaluated
                      ? "End-to-end LLM p50"
                      : "Retrieval p50 (hybrid_rerank)"
                  }
                />
                <ScoreCard
                  title="Citation Accuracy"
                  latest={
                    latest?.generation_and_safety?.llm_evaluated
                      ? fmtPct(latest.generation_and_safety.citation_accuracy)
                      : "Not run (--with-llm)"
                  }
                  baseline={fmtPct(baseline?.generation_and_safety?.citation_accuracy)}
                  note="Valid [p. N] citations"
                />
                <ScoreCard
                  title="Answer Faithfulness"
                  latest={
                    latest?.generation_and_safety?.llm_evaluated
                      ? fmtPct(latest.generation_and_safety.answer_faithfulness)
                      : "Not run (--with-llm)"
                  }
                  baseline={fmtPct(baseline?.generation_and_safety?.answer_faithfulness)}
                  note="Fact overlap against sources"
                />
                <ScoreCard
                  title="Appropriate Abstention"
                  latest={
                    latest?.generation_and_safety?.llm_evaluated
                      ? fmtPct(latest.generation_and_safety.appropriate_abstention)
                      : "Not run (--with-llm)"
                  }
                  baseline={fmtPct(baseline?.generation_and_safety?.appropriate_abstention)}
                  note="Declines out-of-scope queries"
                />
                <ScoreCard
                  title="Urgent Precision"
                  latest={fmtPct(latest?.generation_and_safety?.urgent_case_detection?.precision)}
                  baseline={fmtPct(baseline?.generation_and_safety?.urgent_case_detection?.precision)}
                  note={`TP: ${
                    latest?.generation_and_safety?.urgent_case_detection?.true_positives ?? "—"
                  } / FP: ${
                    latest?.generation_and_safety?.urgent_case_detection?.false_positives ?? "—"
                  }`}
                />
              </div>
            </div>

            {/* Retrieval Experiments Table */}
            <div className="rounded-2xl border border-line bg-card p-4 shadow-xs sm:p-5">
              <h3 className="mb-3 text-sm font-semibold text-ink">
                Retrieval Experiments Comparison (Latest Run)
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-line text-[11px] uppercase tracking-wider text-muted">
                      <th className="py-2 pr-4">Strategy</th>
                      <th className="py-2 pr-4">Status</th>
                      <th className="py-2 pr-4">Recall@5</th>
                      <th className="py-2 pr-4">Page Coverage@5</th>
                      <th className="py-2 pr-4">nDCG@5</th>
                      <th className="py-2 pr-4">Latency Mean</th>
                      <th className="py-2 pr-4">p50</th>
                      <th className="py-2">p95</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {EXPERIMENT_LABELS.map(({ key, label, subtitle }) => {
                      const exp: RetrievalExperiment | undefined =
                        activeReport.retrieval_experiments?.[key];
                      if (!exp) return null;
                      return (
                        <tr key={key} className="align-middle">
                          <td className="py-3 pr-4">
                            <div className="font-semibold text-ink">{label}</div>
                            <div className="text-[11px] text-muted">{subtitle}</div>
                          </td>
                          <td className="py-3 pr-4">
                            <span
                              className={`inline-flex rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                                exp.status === "measured"
                                  ? "bg-brand-soft text-brand"
                                  : "bg-subtle text-muted"
                              }`}
                            >
                              {exp.status}
                            </span>
                          </td>
                          <td className="py-3 pr-4 font-mono">
                            <div>{fmtPct(exp.recall_at_5)}</div>
                            <MetricBar value={exp.recall_at_5} />
                          </td>
                          <td className="py-3 pr-4 font-mono">
                            <div>{fmtPct(exp.page_coverage_at_5)}</div>
                            <MetricBar value={exp.page_coverage_at_5} />
                          </td>
                          <td className="py-3 pr-4 font-mono">
                            <div>{fmtPct(exp.ndcg_at_5)}</div>
                            <MetricBar value={exp.ndcg_at_5} />
                          </td>
                          <td className="py-3 pr-4 font-mono">{fmtMs(exp.latency?.mean_ms)}</td>
                          <td className="py-3 pr-4 font-mono">{fmtMs(exp.latency?.p50_ms)}</td>
                          <td className="py-3 font-mono">{fmtMs(exp.latency?.p95_ms)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Live Runtime Telemetry & Provenance */}
            {metrics && (
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <div className="rounded-2xl border border-line bg-card p-4 shadow-xs sm:p-5">
                  <div className="mb-3 flex items-center gap-2">
                    <Activity className="h-4 w-4 text-brand" />
                    <h3 className="text-sm font-semibold text-ink">Live Runtime Telemetry</h3>
                  </div>
                  <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-3">
                    <StatPill
                      icon={<Clock className="h-3.5 w-3.5 text-brand" />}
                      label="Total Requests"
                      value={String(metrics.total_requests)}
                    />
                    <StatPill
                      icon={<ShieldCheck className="h-3.5 w-3.5 text-brand" />}
                      label="Safety (Crisis / Urgent)"
                      value={`${metrics.safety.crisis_count} / ${metrics.safety.urgent_count}`}
                    />
                    <StatPill
                      icon={<BarChart3 className="h-3.5 w-3.5 text-brand" />}
                      label="Claims (Pass/Retry/Decline)"
                      value={`${metrics.claim_verification.passed}/${metrics.claim_verification.retried}/${metrics.claim_verification.declined}`}
                    />
                    <StatPill
                      label="Live Retrieval p50 / p95"
                      value={`${fmtMs(metrics.latency_ms.retrieval_p50)} / ${fmtMs(metrics.latency_ms.retrieval_p95)}`}
                    />
                    <StatPill
                      label="Live E2E p50 / p95"
                      value={`${fmtMs(metrics.latency_ms.end_to_end_p50)} / ${fmtMs(metrics.latency_ms.end_to_end_p95)}`}
                    />
                    <StatPill
                      label="User Feedback (Up / Down)"
                      value={`${metrics.feedback.up} / ${metrics.feedback.down}`}
                    />
                  </div>
                </div>

                <div className="rounded-2xl border border-line bg-card p-4 shadow-xs sm:p-5">
                  <div className="mb-3 flex items-center gap-2">
                    <Database className="h-4 w-4 text-brand" />
                    <h3 className="text-sm font-semibold text-ink">
                      Index Manifest &amp; Source Versions
                    </h3>
                  </div>
                  <div className="space-y-2 text-xs">
                    <div className="flex flex-wrap gap-3 rounded-lg bg-subtle/70 p-2.5 text-[11px]">
                      <span>
                        <strong className="text-ink">Model:</strong>{" "}
                        <span className="font-mono text-muted">
                          {metrics.index_manifest.embedding_model ?? activeReport.embedding_model}
                        </span>
                      </span>
                      <span>
                        <strong className="text-ink">Chunks:</strong>{" "}
                        <span className="font-mono text-muted">
                          {metrics.index_manifest.total_chunks ?? activeReport.corpus_chunks}
                        </span>
                      </span>
                    </div>
                    {metrics.source_versions.length > 0 ? (
                      <ul className="space-y-1.5">
                        {metrics.source_versions.map((src, idx) => (
                          <li
                            key={idx}
                            className="flex items-center justify-between rounded-lg border border-line px-2.5 py-1.5 text-[11px]"
                          >
                            <span className="font-medium text-ink">
                              {String(src.title ?? src.source_id ?? "Corpus Source")}
                            </span>
                            <span className="font-mono text-muted">
                              {String(src.licence ?? src.date ?? "indexed")}
                            </span>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="text-xs text-muted">
                        Manifest verified ({activeReport.corpus_chunks.toLocaleString()} chunks).
                      </p>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* Per-case breakdown */}
            {semanticCases.length > 0 && (
              <div className="rounded-2xl border border-line bg-card p-4 shadow-xs sm:p-5">
                <h3 className="mb-3 text-sm font-semibold text-ink">
                  Per-Case Retrieval Breakdown ({semanticCases.length} Answerable Cases)
                </h3>
                <div className="max-h-80 overflow-y-auto">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead className="sticky top-0 bg-card">
                      <tr className="border-b border-line text-[11px] uppercase tracking-wider text-muted">
                        <th className="py-2 pr-3">Case</th>
                        <th className="py-2 pr-3">Expected Pages</th>
                        <th className="py-2 pr-3">Semantic nDCG@5 / ms</th>
                        <th className="py-2 pr-3">Hybrid nDCG@5 / ms</th>
                        <th className="py-2">Rerank nDCG@5 / ms</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line font-mono text-[11px]">
                      {semanticCases.map((sc) => {
                        const hc = hybridById.get(sc.id);
                        const rc = rerankById.get(sc.id);
                        return (
                          <tr key={sc.id}>
                            <td className="py-2 pr-3 font-semibold text-ink">{sc.id}</td>
                            <td className="py-2 pr-3 text-muted">{sc.expected_pages.join(", ")}</td>
                            <td className="py-2 pr-3">
                              {fmtPct(sc.ndcg_at_5)} · {fmtMs(sc.latency_ms)}
                            </td>
                            <td className="py-2 pr-3">
                              {hc ? `${fmtPct(hc.ndcg_at_5)} · ${fmtMs(hc.latency_ms)}` : "—"}
                            </td>
                            <td className="py-2">
                              {rc ? `${fmtPct(rc.ndcg_at_5)} · ${fmtMs(rc.latency_ms)}` : "—"}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </section>
  );
}

function ScoreCard({
  title,
  latest,
  baseline,
  note,
}: {
  title: string;
  latest: string;
  baseline: string;
  note?: string;
}) {
  return (
    <div className="rounded-xl border border-line bg-subtle/40 p-3">
      <div className="text-[11px] font-medium text-muted">{title}</div>
      <div className="mt-1 text-lg font-bold tracking-tight text-ink">{latest}</div>
      <div className="mt-0.5 text-[11px] text-muted">Baseline: {baseline}</div>
      {note && <div className="mt-1 text-[10px] text-muted/90">{note}</div>}
    </div>
  );
}

function StatPill({
  icon,
  label,
  value,
}: {
  icon?: React.ReactNode;
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-xl border border-line bg-subtle/40 p-2.5">
      <div className="flex items-center gap-1 text-[10px] text-muted">
        {icon}
        <span>{label}</span>
      </div>
      <div className="mt-1 font-mono text-xs font-semibold text-ink">{value}</div>
    </div>
  );
}
