export type Provider = "gemini" | "huggingface";
export type RetrievalMode = "hybrid" | "semantic" | "keyword";
export type AnswerMode = "assistant" | "strict";
export type ColorScheme = "light dark" | "light" | "dark";
export type WorkspaceView = "chat" | "search";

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

export interface SourceItem {
  source: string;
  page: number | string;
  excerpt: string;
  score: number;
  retrieval_method: string;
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
  isError?: boolean;
}

export interface ChatSession {
  id: string;
  title: string;
  messages: ChatMessage[];
  updatedAt: number;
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
  onStatus?: (stage: string, message: string) => void;
  onSources?: (sources: SourceItem[], retrievalMs: number, retrievalMode: string) => void;
  onToken?: (text: string) => void;
  onDone?: (meta: {
    provider: string;
    model: string;
    retrieval_ms: number;
    answer_mode?: AnswerMode;
    latency_ms: number;
    follow_ups: string[];
  }) => void;
  onError?: (message: string) => void;
}
