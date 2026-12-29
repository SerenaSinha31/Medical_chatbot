import type {
  AttachmentPayload,
  ChatStreamRequest,
  EvalSummaryResponse,
  FeedbackRating,
  FeedbackReason,
  HealthResponse,
  MetricsResponse,
  ReportExtractResponse,
  RetrievalMode,
  SearchResponse,
  SSECallbacks,
} from "../types/api";

export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch("/api/health");
  if (!response.ok) {
    throw new Error(`Health check failed (${response.status})`);
  }
  return (await response.json()) as HealthResponse;
}

export async function searchEncyclopedia(
  query: string,
  k: number,
  retrievalMode: RetrievalMode,
): Promise<SearchResponse> {
  const response = await fetch("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, k, retrieval_mode: retrievalMode }),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(
      typeof data?.detail === "string" ? data.detail : `Search failed (${response.status})`,
    );
  }
  return data as SearchResponse;
}

export async function extractReport(
  attachment: AttachmentPayload,
  consentAccepted: boolean,
  apiKey: string | null,
  model: string,
): Promise<ReportExtractResponse> {
  const response = await fetch("/api/reports/extract", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      attachment,
      consent_accepted: consentAccepted,
      api_key: apiKey,
      model,
    }),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : `Report extraction failed (${response.status})`,
    );
  }
  return data as ReportExtractResponse;
}

export async function deleteReport(reportId: string): Promise<void> {
  const response = await fetch(`/api/reports/${encodeURIComponent(reportId)}`, {
    method: "DELETE",
  });
  if (!response.ok && response.status !== 404) {
    const data = await response.json().catch(() => ({}));
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : `Failed to delete report (${response.status})`,
    );
  }
}

export async function streamChat(
  request: ChatStreamRequest,
  callbacks: SSECallbacks,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });

  if (!response.ok) {
    const errBody = await response.json().catch(() => ({}));
    throw new Error(
      typeof errBody?.detail === "string"
        ? errBody.detail
        : `Chat request failed (${response.status})`,
    );
  }

  if (!response.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatchFrame = (frame: string) => {
    if (!frame.trim()) return;
    let eventType = "message";
    let dataRaw = "";

    for (const line of frame.split("\n")) {
      if (line.startsWith("event:")) {
        eventType = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataRaw += line.slice(5).trim();
      }
    }

    if (!dataRaw) return;
    const payload = JSON.parse(dataRaw);

    switch (eventType) {
      case "safety":
        callbacks.onSafety?.(payload.status ?? "safe", payload.reasons ?? []);
        break;
      case "status":
        callbacks.onStatus?.(payload.stage ?? "", payload.message ?? "Processing...");
        break;
      case "sources":
        callbacks.onSources?.(
          payload.sources ?? [],
          payload.retrieval_ms ?? 0,
          payload.retrieval_mode ?? "hybrid_rerank",
        );
        break;
      case "verification":
        callbacks.onVerification?.(payload);
        break;
      case "token":
        callbacks.onToken?.(payload.text ?? "");
        break;
      case "done":
        callbacks.onDone?.(payload);
        break;
      case "error":
        callbacks.onError?.(payload.message ?? "Streaming error");
        throw new Error(payload.message ?? "Streaming error");
      default:
        break;
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      dispatchFrame(frame);
    }
  }

  if (buffer.trim()) {
    dispatchFrame(buffer);
  }
}

export async function submitFeedback(
  messageId: string,
  rating: FeedbackRating,
  reason?: FeedbackReason,
): Promise<void> {
  const response = await fetch("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message_id: messageId,
      rating,
      reason: reason ?? null,
    }),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : `Feedback submission failed (${response.status})`,
    );
  }
}

export async function fetchEvalSummary(): Promise<EvalSummaryResponse> {
  const response = await fetch("/api/eval/summary");
  if (!response.ok) {
    throw new Error(`Evaluation summary failed (${response.status})`);
  }
  return (await response.json()) as EvalSummaryResponse;
}

export async function fetchMetrics(): Promise<MetricsResponse> {
  const response = await fetch("/api/metrics");
  if (!response.ok) {
    throw new Error(`Metrics fetch failed (${response.status})`);
  }
  return (await response.json()) as MetricsResponse;
}
