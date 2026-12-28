import { useCallback, useEffect, useRef, useState } from "react";
import { ChatView } from "./components/ChatView";
import { SearchView } from "./components/SearchView";
import { SettingsDialog } from "./components/SettingsDialog";
import { Sidebar } from "./components/Sidebar";
import { Topbar } from "./components/Topbar";
import { useChatSessions } from "./hooks/useChatSessions";
import { useTheme } from "./hooks/useTheme";
import { fetchHealth, streamChat } from "./services/api";
import type {
  AnswerMode,
  AppSettings,
  AttachmentPayload,
  ChatMessage,
  HealthResponse,
  RetrievalMode,
  WorkspaceView,
} from "./types/api";

const STORAGE_SETTINGS_KEY = "medibot_settings_v2";
const SESSION_API_KEY = "medibot_session_api_key";
const MAX_ATTACHMENTS = 3;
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
          parsed.retrievalMode === "semantic" || parsed.retrievalMode === "keyword"
            ? parsed.retrievalMode
            : "hybrid",
        answerMode: parsed.answerMode === "strict" ? "strict" : "assistant",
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
    answerMode: "assistant",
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
  const [draft, setDraft] = useState("");
  const [attachments, setAttachments] = useState<AttachmentPayload[]>([]);
  const [attachmentError, setAttachmentError] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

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

  const handleAddAttachments = useCallback(
    async (files: FileList) => {
      setAttachmentError(null);
      const nextItems: AttachmentPayload[] = [];
      const currentCount = attachments.length;

      for (const file of Array.from(files)) {
        if (currentCount + nextItems.length >= MAX_ATTACHMENTS) {
          setAttachmentError(`Maximum ${MAX_ATTACHMENTS} attachments allowed per message.`);
          break;
        }
        if (!ALLOWED_MIME_TYPES.has(file.type)) {
          setAttachmentError(`Unsupported file type (${file.name}). Use PNG, JPG, WebP, or PDF.`);
          continue;
        }
        if (file.size > MAX_FILE_BYTES) {
          setAttachmentError(`${file.name} exceeds the 10 MB size limit.`);
          continue;
        }
        try {
          const data = await readFileAsBase64(file);
          nextItems.push({
            name: file.name,
            mime_type: file.type as AttachmentPayload["mime_type"],
            data,
          });
        } catch (err) {
          setAttachmentError(err instanceof Error ? err.message : "Failed to read file.");
        }
      }

      if (nextItems.length > 0) {
        setAttachments((prev) => [...prev, ...nextItems].slice(0, MAX_ATTACHMENTS));
      }
    },
    [attachments.length],
  );

  const handleRemoveAttachment = useCallback((index: number) => {
    setAttachments((prev) => prev.filter((_, idx) => idx !== index));
    setAttachmentError(null);
  }, []);

  const sendQuestion = useCallback(
    async (overrideText?: string) => {
      if (isStreaming || !activeSession) return;
      const activeAttachments = overrideText ? [] : attachments;
      const rawText = (overrideText ?? draft).trim();
      if (!rawText && activeAttachments.length === 0) return;

      const question =
        rawText || "Please analyze and explain this attached medical document or image.";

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
        attachments: activeAttachments.map((a) => ({ name: a.name, mime_type: a.mime_type })),
      };
      const assistantId = `a_${Date.now()}`;
      const assistantPlaceholder: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        sources: [],
        followUps: [],
        statusText: activeAttachments.length
          ? "Analyzing attached file(s) & searching medical reference…"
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
        setAttachments([]);
        setAttachmentError(null);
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
            attachments: activeAttachments,
          },
          {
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
      attachments,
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
          onOpenSettings={() => setSettingsOpen(true)}
        />

        {activeView === "chat" ? (
          <ChatView
            messages={activeSession?.messages ?? []}
            draft={draft}
            onDraftChange={setDraft}
            retrievalMode={settings.retrievalMode}
            onRetrievalModeChange={handleRetrievalModeChange}
            answerMode={settings.answerMode}
            onAnswerModeChange={handleAnswerModeChange}
            attachments={attachments}
            onAddAttachments={(files) => void handleAddAttachments(files)}
            onRemoveAttachment={handleRemoveAttachment}
            attachmentError={attachmentError}
            isStreaming={isStreaming}
            onSend={(text) => void sendQuestion(text)}
            onStop={() => abortRef.current?.abort()}
            onRegenerate={handleRegenerate}
          />
        ) : (
          <SearchView
            onAskAboutPassage={(promptText) => {
              setActiveView("chat");
              setDraft(promptText);
            }}
          />
        )}
      </main>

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
