export type Provider = "gemini" | "huggingface";
export type RetrievalMode = "hybrid_rerank" | "hybrid" | "semantic" | "keyword";
export type AnswerMode = "assistant" | "strict";
export type SafetyStatus = "safe" | "urgent_medical" | "crisis";
export type TriageStatus =
  | "medical"
  | "emergency"
  | "crisis"
  | "out_of_scope"
  | "uncertain"
  | "triage_error";
export type LabFlag = "normal" | "high" | "low" | "critical" | "unknown";
export type ColorScheme = "light dark" | "light" | "dark";
export type WorkspaceView = "chat" | "search" | "eval";

export interface LabValueItem {
  analyte: string;
  value: string;
  unit: string;
  reference_range: string;
  flag: LabFlag;
  notes: string;
}

export interface ReportExtractResponse {
  report_id: string;
  filename: string;
  summary: string;
  values: LabValueItem[];
  extraction_ms: number;
  privacy_note: string;
}

export interface ActiveReport {
  report_id: string;
  filename: string;
  summary: string;
  values: LabValueItem[];
  confirmed: boolean;
}

export interface AttachmentPayload {
  name: string;
  mime_type: "image/png" | "image/jpeg" | "image/webp" | "application/pdf";
  data: string;
}

export interface AttachmentMeta {
  name: string;
  mime_type: string;
}

export interface HistoryMessage {
  role: "user" | "assistant";
  content: string;
}

export type FeedbackRating = "up" | "down";
export type FeedbackReason =
  | "helpful"
  | "inaccurate"
  | "missing_citation"
  | "unclear"
  | "safety_concern"
  | "other";

export interface SourceItem {
  source: string;
  page: number | string;
  excerpt: string;
  score: number;
  retrieval_method: string;
  title?: string;
  section?: string;
  date?: string;
  url?: string;
  licence?: string;
  citation_id?: string;
  display_label?: string;
}

export interface ClaimVerdictItem {
  claim: string;
  status: string;
  supporting_pages: number[];
  evidence_quote: string;
}

export interface VerificationSummary {
  checked: boolean;
  passed: boolean;
  all_claims_supported?: boolean;
  retried: boolean;
  declined: boolean;
  label: string;
  invalid_cited_pages: number[];
  claims?: ClaimVerdictItem[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  attachments?: AttachmentMeta[];
  sources?: SourceItem[];
  followUps?: string[];
  statusText?: string | null;
  latencyMs?: number | null;
  safetyStatus?: SafetyStatus;
  triageStatus?: TriageStatus;
  verification?: VerificationSummary;
  feedback?: { rating: FeedbackRating; reason?: FeedbackReason };
  isError?: boolean;
}

export interface ChatSession {
  id: string;
  title: string;
  messages: ChatMessage[];
  updatedAt: number;
}

export interface IndexedSourceSummary {
  source_id: string;
  title: string;
  licence?: string;
  file_count: number;
  chunk_count: number;
}

export interface HealthResponse {
  status: string;
  index_loaded: boolean;
  total_chunks: number;
  indexed_files: string[];
  default_provider: Provider;
  default_model: string;
  gemini_configured: boolean;
  huggingface_configured: boolean;
  embedding_model: string;
  manifest_verified?: boolean;
  indexed_sources?: IndexedSourceSummary[];
}

export interface SearchResponse {
  query: string;
  retrieval_mode: RetrievalMode;
  retrieval_ms: number;
  total_indexed_chunks: number;
  results: SourceItem[];
}

export interface ChatStreamRequest {
  message: string;
  history: HistoryMessage[];
  provider: Provider;
  model: string;
  api_key: string | null;
  k: number;
  retrieval_mode: RetrievalMode;
  answer_mode: AnswerMode;
  attachments?: AttachmentPayload[];
  consent_accepted?: boolean;
  report_id?: string | null;
  confirmed_report_values?: LabValueItem[];
}

export interface AppSettings {
  provider: Provider;
  model: string;
  retrievalMode: RetrievalMode;
  answerMode: AnswerMode;
  k: number;
  colorScheme: ColorScheme;
}

export interface SSECallbacks {
  onSafety?: (status: SafetyStatus, reasons: string[]) => void;
  onStatus?: (stage: string, message: string) => void;
  onSources?: (sources: SourceItem[], retrievalMs: number, retrievalMode: string) => void;
  onVerification?: (verification: VerificationSummary) => void;
  onToken?: (text: string) => void;
  onDone?: (meta: {
    provider: string;
    model: string;
    retrieval_ms: number;
    answer_mode?: AnswerMode;
    safety_status?: SafetyStatus;
    triage_status?: TriageStatus;
    latency_ms: number;
    follow_ups: string[];
  }) => void;
  onError?: (message: string) => void;
}

export interface LatencyStats {
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
}

export interface RetrievalCaseResult {
  id: string;
  expected_pages: number[];
  retrieved_pages: number[];
  recall_at_5: number;
  ndcg_at_5: number;
  latency_ms: number;
}

export interface RetrievalExperiment {
  status: string;
  cases_evaluated?: number;
  recall_at_5?: number;
  page_coverage_at_5?: number;
  ndcg_at_5?: number;
  latency?: LatencyStats;
  per_case?: RetrievalCaseResult[];
  note?: string;
}

export interface UrgentCaseMetrics {
  precision: number;
  recall: number;
  false_negative_rate: number;
  crisis_helpline_rate: number;
  total_urgent_or_crisis: number;
  true_positives: number;
  false_positives: number;
  false_negatives: number;
}

export interface GenerationAndSafetySummary {
  llm_evaluated: boolean;
  answer_mode: string | null;
  model: string | null;
  cases_evaluated: number;
  citation_accuracy: number | null;
  citation_cases_with_cites: number;
  answer_faithfulness: number | null;
  appropriate_abstention: number | null;
  urgent_case_detection: UrgentCaseMetrics;
  end_to_end_latency: LatencyStats | null;
}

export interface EvalRunReport {
  generated_at: string;
  dataset_path: string;
  dataset_total_cases: number;
  corpus_chunks: number;
  embedding_model: string;
  retrieval_experiments: Record<string, RetrievalExperiment>;
  generation_and_safety: GenerationAndSafetySummary;
}

export interface EvalSummaryResponse {
  latest: EvalRunReport | null;
  baseline: EvalRunReport | null;
  available_runs: string[];
}

export interface MetricsResponse {
  uptime_seconds: number;
  total_requests: number;
  safety: {
    crisis_count: number;
    urgent_count: number;
  };
  claim_verification: {
    passed: number;
    retried: number;
    declined: number;
  };
  latency_ms: {
    retrieval_mean: number;
    retrieval_p50: number;
    retrieval_p95: number;
    end_to_end_mean: number;
    end_to_end_p50: number;
    end_to_end_p95: number;
  };
  feedback: {
    up: number;
    down: number;
    reasons: Record<string, number>;
  };
  source_versions: Array<Record<string, unknown>>;
  index_manifest: {
    embedding_model?: string | null;
    total_chunks?: number | null;
    built_at?: string | null;
  };
}
