import { useCallback, useEffect, useState } from "react";
import type { ChatMessage, ChatSession } from "../types/api";

const STORAGE_CHATS_KEY = "medibot_conversations_v2";

function makeSession(): ChatSession {
  return {
    id: `chat_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    title: "New Consultation",
    messages: [],
    updatedAt: Date.now(),
  };
}

function loadInitialSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(STORAGE_CHATS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed as ChatSession[];
      }
    }
  } catch {
    // Ignore storage errors
  }
  return [makeSession()];
}

export function useChatSessions() {
  const [sessions, setSessions] = useState<ChatSession[]>(() => loadInitialSessions());
  const [activeId, setActiveId] = useState<string>(() => sessions[0]?.id ?? "");

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_CHATS_KEY, JSON.stringify(sessions.slice(0, 30)));
    } catch {
      // Ignore storage quota errors
    }
  }, [sessions]);

  const activeSession = sessions.find((s) => s.id === activeId) ?? sessions[0];

  const createSession = useCallback(() => {
    const next = makeSession();
    setSessions((prev) => [next, ...prev]);
    setActiveId(next.id);
    return next.id;
  }, []);

  const deleteSession = useCallback(
    (id: string) => {
      setSessions((prev) => {
        const filtered = prev.filter((s) => s.id !== id);
        if (filtered.length === 0) {
          const fresh = makeSession();
          setActiveId(fresh.id);
          return [fresh];
        }
        if (activeId === id) {
          setActiveId(filtered[0].id);
        }
        return filtered;
      });
    },
    [activeId],
  );

  const updateSessionMessages = useCallback(
    (sessionId: string, updater: (messages: ChatMessage[]) => ChatMessage[], title?: string) => {
      setSessions((prev) =>
        prev.map((session) => {
          if (session.id !== sessionId) return session;
          const nextMessages = updater(session.messages);
          return {
            ...session,
            title: title ?? session.title,
            messages: nextMessages,
            updatedAt: Date.now(),
          };
        }),
      );
    },
    [],
  );

  return {
    sessions,
    activeSession,
    activeId: activeSession?.id ?? activeId,
    setActiveId,
    createSession,
    deleteSession,
    updateSessionMessages,
  };
}
