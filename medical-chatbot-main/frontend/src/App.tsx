import { useCallback, useEffect, useRef, useState } from "react";
import { ChatView } from "./components/ChatView";
import { ConsentModal } from "./components/ConsentModal";
import { EvalDashboardView } from "./components/EvalDashboardView";
import { EvidencePanel } from "./components/EvidencePanel";
import type { CiteClickTarget } from "./components/MarkdownBody";
import { SearchView } from "./components/SearchView";
import { SettingsDialog } from "./components/SettingsDialog";
import { Sidebar } from "./components/Sidebar";
import { Topbar } from "./components/Topbar";
import { useChatSessions } from "./hooks/useChatSessions";
import { useTheme } from "./hooks/useTheme";
import {
  deleteReport,
  extractReport,
  fetchHealth,
  streamChat,
  submitFeedback,
} from "./services/api";
import type {
  ActiveReport,
  AnswerMode,
  AppSettings,
  AttachmentPayload,
  ChatMessage,
  FeedbackRating,
  FeedbackReason,
  HealthResponse,
  LabValueItem,
  RetrievalMode,
  WorkspaceView,
} from "./types/api";

const STORAGE_SETTINGS_KEY = "medibot_settings_v3";
const SESSION_API_KEY = "medibot_session_api_key";
const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_MIME_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/webp",
  "application/pdf",
]);

function loadSettings(colorScheme: AppSettings["colorScheme"]): AppSettings {
  try {
    const raw = localStorage.getItem(STORAGE_SETTINGS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      return {
        provider: parsed.provider === "huggingface" ? "huggingface" : "gemini",
        model:
          typeof parsed.model === "string" && parsed.model
            ? parsed.model
            : "gemini-3.5-flash-lite",
        retrievalMode:
          parsed.retrievalMode === "semantic" ||
          parsed.retrievalMode === "keyword" ||
          parsed.retrievalMode === "hybrid_rerank"
            ? parsed.retrievalMode
            : "hybrid",
        answerMode: parsed.answerMode === "assistant" ? "assistant" : "strict",
        k: typeof parsed.k === "number" ? parsed.k : 5,
        colorScheme,
      };
    }
  } catch {
    // Ignore storage errors
  }
  return {
    provider: "gemini",
    model: "gemini-3.5-flash-lite",
    retrievalMode: "hybrid",
    answerMode: "strict",
    k: 5,
    colorScheme,
  };
}

function readFileAsBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = typeof reader.result === "string" ? reader.result : "";
      const base64 = result.includes(",") ? result.split(",")[1] : result;
      resolve(base64);
    };
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
    reader.readAsDataURL(file);
  });
}

export default function App() {
  const { colorScheme, setColorScheme } = useTheme();
  const [settings, setSettings] = useState<AppSettings>(() => loadSettings(colorScheme));
  const [sessionApiKey, setSessionApiKey] = useState<string>(() => {
    try {
      return sessionStorage.getItem(SESSION_API_KEY) ?? "";
    } catch {
      return "";
    }
  });

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [activeView, setActiveView] = useState<WorkspaceView>("chat");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [consentOpen, setConsentOpen] = useState(false);
  const [evidenceTarget, setEvidenceTarget] = useState<{
    messageId: string;
    highlightedPage?: number;
    highlightedSourceIndex?: number;
  } | null>(null);
  const [draft, setDraft] = useState("");
  const [activeReport, setActiveReport] = useState<ActiveReport | null>(null);
  const [extractingReport, setExtractingReport] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const filePickerRef = useRef<HTMLInputElement>(null);

  const {
    sessions,
    activeSession,
    activeId,
    setActiveId,
    createSession,
    deleteSession,
    updateSessionMessages,
  } = useChatSessions();

  useEffect(() => {
    setSettings((prev) => ({ ...prev, colorScheme }));
  }, [colorScheme]);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((data) => {
        if (!active) return;
        setHealth(data);
        setHealthError(false);
        try {
          if (!localStorage.getItem(STORAGE_SETTINGS_KEY)) {
            setSettings((prev) => ({
              ...prev,
              provider: data.default_provider,
              model: data.default_model,
            }));
          }
        } catch {
          // Ignore storage errors
        }
      })
      .catch(() => {
        if (active) setHealthError(true);
      });
    return () => {
      active = false;
    };
  }, []);

  const persistSettings = useCallback(
    (next: AppSettings, nextKey: string) => {
      setSettings(next);
      setColorScheme(next.colorScheme);
      setSessionApiKey(nextKey);
      try {
        localStorage.setItem(STORAGE_SETTINGS_KEY, JSON.stringify(next));
        if (nextKey) sessionStorage.setItem(SESSION_API_KEY, nextKey);
        else sessionStorage.removeItem(SESSION_API_KEY);
      } catch {
        // Ignore storage errors
      }
    },
    [setColorScheme],
  );

  const handleRetrievalModeChange = useCallback(
    (mode: RetrievalMode) => {
      persistSettings({ ...settings, retrievalMode: mode }, sessionApiKey);
    },
    [settings, sessionApiKey, persistSettings],
  );

  const handleAnswerModeChange = useCallback(
    (mode: AnswerMode) => {
      persistSettings({ ...settings, answerMode: mode }, sessionApiKey);
    },
    [settings, sessionApiKey, persistSettings],
  );

  const handleReportSelected = useCallback(
    async (file: File) => {
      setReportError(null);
      if (!ALLOWED_MIME_TYPES.has(file.type)) {
        setReportError(`Unsupported file type (${file.name}). Use PNG, JPG, WebP, or PDF.`);
        return;
      }
      if (file.size > MAX_FILE_BYTES) {
        setReportError(`${file.name} exceeds the 10 MB size limit.`);
        return;
      }

      setExtractingReport(true);
      try {
        const data = await readFileAsBase64(file);
        const attachment: AttachmentPayload = {
          name: file.name,
          mime_type: file.type as AttachmentPayload["mime_type"],
          data,
        };
        const extracted = await extractReport(
          attachment,
          true,
          sessionApiKey || null,
          settings.model,
        );
        setActiveReport({
          report_id: extracted.report_id,
          filename: extracted.filename,
          summary: extracted.summary,
          values: extracted.values,
          confirmed: false,
        });
      } catch (err) {
        setReportError(err instanceof Error ? err.message : "Failed to extract report.");
      } finally {
        setExtractingReport(false);
      }
    },
    [sessionApiKey, settings.model],
  );

  const handleDeleteReport = useCallback(async () => {
    if (!activeReport) return;
    const id = activeReport.report_id;
    setActiveReport(null);
    setReportError(null);
    try {
      await deleteReport(id);
    } catch {
      // Ignore if already expired
    }
  }, [activeReport]);

  const sendQuestion = useCallback(
    async (overrideText?: string) => {
      if (isStreaming || !activeSession) return;
      const reportForTurn = !overrideText && activeReport?.confirmed ? activeReport : null;
      const rawText = (overrideText ?? draft).trim();
      if (!rawText && !reportForTurn) return;

      const question =
        rawText || `Please review and explain the confirmed values from ${reportForTurn?.filename}.`;

      const sessionId = activeSession.id;
      const priorHistory = activeSession.messages
        .filter((m) => m.content.trim().length > 0 && !m.isError)
        .map((m) => ({ role: m.role, content: m.content }));

      const nextTitle =
        activeSession.messages.length === 0
          ? question.length > 48
            ? `${question.slice(0, 48)}…`
            : question
          : undefined;

      const userMsg: ChatMessage = {
        id: `u_${Date.now()}`,
        role: "user",
        content: question,
        attachments: reportForTurn
          ? [{ name: `${reportForTurn.filename} (confirmed)`, mime_type: "application/pdf" }]
          : undefined,
      };
      const assistantId = `a_${Date.now()}`;
      const assistantPlaceholder: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        sources: [],
        followUps: [],
        statusText: reportForTurn
          ? "Running safety recheck & searching medical reference…"
          : "Searching medical encyclopedia…",
        latencyMs: null,
      };

      updateSessionMessages(
        sessionId,
        (msgs) => [...msgs, userMsg, assistantPlaceholder],
        nextTitle,
      );

      if (!overrideText) {
        setDraft("");
        setReportError(null);
      }

      const controller = new AbortController();
      abortRef.current = controller;
      setIsStreaming(true);

      try {
        await streamChat(
          {
            message: question,
            history: priorHistory,
            provider: settings.provider,
            model: settings.model,
            api_key: sessionApiKey || null,
            k: settings.k,
            retrieval_mode: settings.retrievalMode,
            answer_mode: settings.answerMode,
            consent_accepted: Boolean(reportForTurn),
            report_id: reportForTurn?.report_id ?? null,
            confirmed_report_values: reportForTurn?.values ?? [],
          },
          {
            onSafety: (status) => {
              updateSessionMessages(sessionId, (msgs) =>
                msgs.map((m) =>
                  m.id === assistantId ? { ...m, safetyStatus: status, statusText: null } : m,
                ),
              );
            },
            onStatus: (_stage, msg) => {
              updateSessionMessages(sessionId, (msgs) =>
                msgs.map((m) => (m.id === assistantId ? { ...m, statusText: msg } : m)),
              );
            },
            onSources: (sources) => {
              updateSessionMessages(sessionId, (msgs) =>
                msgs.map((m) => (m.id === assistantId ? { ...m, sources } : m)),
              );
            },
            onVerification: (verification) => {
              updateSessionMessages(sessionId, (msgs) =>
                msgs.map((m) => (m.id === assistantId ? { ...m, verification } : m)),
              );
            },
            onToken: (text) => {
              updateSessionMessages(sessionId, (msgs) =>
                msgs.map((m) =>
                  m.id === assistantId
                    ? { ...m, statusText: null, content: m.content + text }
                    : m,
                ),
              );
            },
            onDone: (meta) => {
              updateSessionMessages(sessionId, (msgs) =>
                msgs.map((m) =>
                  m.id === assistantId
                    ? {
                        ...m,
                        statusText: null,
                        safetyStatus: meta.safety_status ?? m.safetyStatus,
                        triageStatus: meta.triage_status ?? m.triageStatus,
                        latencyMs: meta.latency_ms,
                        followUps: meta.follow_ups,
                      }
                    : m,
                ),
              );
            },
          },
          controller.signal,
        );
      } catch (err) {
        const isAbort = err instanceof DOMException && err.name === "AbortError";
        updateSessionMessages(sessionId, (msgs) =>
          msgs.map((m) => {
            if (m.id !== assistantId) return m;
            if (isAbort) {
              return {
                ...m,
                statusText: null,
                content: m.content || "*Generation stopped.*",
              };
            }
            return {
              ...m,
              statusText: null,
              isError: true,
              content: `**Error:** ${err instanceof Error ? err.message : "Request failed"}`,
            };
          }),
        );
      } finally {
        abortRef.current = null;
        setIsStreaming(false);
      }
    },
    [
      isStreaming,
      activeSession,
      activeReport,
      draft,
      settings,
      sessionApiKey,
      updateSessionMessages,
    ],
  );

  const handleRegenerate = useCallback(() => {
    if (isStreaming || !activeSession || activeSession.messages.length < 2) return;
    const msgs = [...activeSession.messages];
    if (msgs[msgs.length - 1]?.role === "assistant") msgs.pop();
    const lastUser = msgs.pop();
    if (!lastUser || lastUser.role !== "user") return;
    updateSessionMessages(activeSession.id, () => msgs);
    setTimeout(() => {
      void sendQuestion(lastUser.content);
    }, 0);
  }, [isStreaming, activeSession, updateSessionMessages, sendQuestion]);

  const handleInspectEvidence = useCallback((message: ChatMessage, target?: CiteClickTarget) => {
    setEvidenceTarget({
      messageId: message.id,
      highlightedPage: target?.page,
      highlightedSourceIndex: target?.sourceIndex,
    });
  }, []);

  const handleFeedback = useCallback(
    async (messageId: string, rating: FeedbackRating, reason?: FeedbackReason) => {
      if (!activeSession) return;
      updateSessionMessages(activeSession.id, (msgs) =>
        msgs.map((m) =>
          m.id === messageId ? { ...m, feedback: { rating, reason } } : m,
        ),
      );
      try {
        await submitFeedback(messageId, rating, reason);
      } catch {
        // Non-blocking telemetry failure
      }
    },
    [activeSession, updateSessionMessages],
  );

  const inspectedMessage =
    evidenceTarget && activeSession
      ? activeSession.messages.find((m) => m.id === evidenceTarget.messageId) ?? null
      : null;

  return (
    <div className="grid h-dvh grid-cols-1 overflow-hidden lg:grid-cols-[288px_1fr]">
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        activeView={activeView}
        onSwitchView={setActiveView}
        sessions={sessions}
        activeSessionId={activeId}
        onSelectSession={setActiveId}
        onNewSession={createSession}
        onDeleteSession={deleteSession}
        health={health}
        healthError={healthError}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      <main className="flex h-dvh min-w-0 flex-col">
        <Topbar
          onOpenSidebar={() => setSidebarOpen(true)}
          activeView={activeView}
          chatTitle={activeSession?.title ?? "Clinical Consultation"}
          model={settings.model}
          retrievalMode={settings.retrievalMode}
          answerMode={settings.answerMode}
          health={health}
          onOpenSettings={() => setSettingsOpen(true)}
        />

        {activeView === "chat" ? (
          <div className="flex min-h-0 flex-1 overflow-hidden">
            <ChatView
              messages={activeSession?.messages ?? []}
              draft={draft}
              onDraftChange={setDraft}
              retrievalMode={settings.retrievalMode}
              onRetrievalModeChange={handleRetrievalModeChange}
              answerMode={settings.answerMode}
              onAnswerModeChange={handleAnswerModeChange}
              activeReport={activeReport}
              extractingReport={extractingReport}
              reportError={reportError}
              onRequestUpload={() => setConsentOpen(true)}
              onUpdateReportValues={(values: LabValueItem[]) =>
                setActiveReport((prev) => (prev ? { ...prev, values } : null))
              }
              onToggleReportConfirm={(confirmed: boolean) =>
                setActiveReport((prev) => (prev ? { ...prev, confirmed } : null))
              }
              onDeleteReport={() => void handleDeleteReport()}
              isStreaming={isStreaming}
              health={health}
              onSend={(text) => void sendQuestion(text)}
              onStop={() => abortRef.current?.abort()}
              onRegenerate={handleRegenerate}
              onInspectEvidence={handleInspectEvidence}
              onFeedback={(msgId, rating, reason) => void handleFeedback(msgId, rating, reason)}
            />
            <EvidencePanel
              message={inspectedMessage}
              highlightedPage={evidenceTarget?.highlightedPage}
              highlightedSourceIndex={evidenceTarget?.highlightedSourceIndex}
              onSelectPage={(page) =>
                setEvidenceTarget((prev) =>
                  prev ? { ...prev, highlightedPage: page, highlightedSourceIndex: undefined } : null,
                )
              }
              onClose={() => setEvidenceTarget(null)}
            />
          </div>
        ) : activeView === "search" ? (
          <SearchView
            onAskAboutPassage={(promptText) => {
              setActiveView("chat");
              setDraft(promptText);
            }}
          />
        ) : (
          <EvalDashboardView />
        )}
      </main>

      <input
        ref={filePickerRef}
        type="file"
        accept="image/png,image/jpeg,image/webp,application/pdf"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) {
            void handleReportSelected(file);
            e.target.value = "";
          }
        }}
      />

      <ConsentModal
        open={consentOpen}
        onCancel={() => setConsentOpen(false)}
        onAccept={() => {
          setConsentOpen(false);
          filePickerRef.current?.click();
        }}
      />

      <SettingsDialog
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        settings={settings}
        sessionApiKey={sessionApiKey}
        health={health}
        onSave={persistSettings}
      />
    </div>
  );
}
