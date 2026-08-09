import React, { createContext, useContext, useEffect, useState } from 'react';
import type { ChatMessage } from '../types';
import { deleteSession, listSessions, saveSession } from '../services/api';

export function generateId(): string {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export interface ChatSession {
  id: string;
  title: string;
  messages: ChatMessage[];
  updatedAt: number;
}

const legacySessionsKey = (username: string) => `ragnarok:sessions:${username}`;
const legacyChatKey = (username: string) => `ragnarok:chat:${username}`;
const migratedKey = (username: string) => `ragnarok:sessions-migrated:${username}`;

const deriveTitle = (messages: ChatMessage[]): string => {
  const firstUser = messages.find((m) => m.role === 'user');
  if (!firstUser) return 'New Chat';
  const text = firstUser.content.trim().replace(/\s+/g, ' ');
  return text.length > 40 ? `${text.slice(0, 40)}…` : text || 'New Chat';
};

const blankSession = (): ChatSession => ({
  id: generateId(),
  title: 'New Chat',
  messages: [],
  updatedAt: Date.now(),
});

const reviveMessages = (messages: ChatMessage[]): ChatMessage[] =>
  (messages || []).map((m) => ({ ...m, timestamp: new Date(m.timestamp) }));

// One-time migration of chats that predate server-side persistence.
const readLegacySessions = (username: string): ChatSession[] => {
  if (localStorage.getItem(migratedKey(username))) return [];
  try {
    const stored = localStorage.getItem(legacySessionsKey(username));
    if (stored) {
      const parsed = JSON.parse(stored) as ChatSession[];
      if (Array.isArray(parsed)) {
        return parsed.map((s) => ({ ...s, messages: reviveMessages(s.messages) }));
      }
    }
    const legacy = localStorage.getItem(legacyChatKey(username));
    if (legacy) {
      const msgs = reviveMessages(JSON.parse(legacy) as ChatMessage[]);
      if (msgs.length) {
        return [{ id: generateId(), title: deriveTitle(msgs), messages: msgs, updatedAt: Date.now() }];
      }
    }
  } catch {
    // Ignore corrupt local data; nothing to migrate.
  }
  return [];
};

const clearLegacySessions = (username: string) => {
  localStorage.removeItem(legacySessionsKey(username));
  localStorage.removeItem(legacyChatKey(username));
  localStorage.setItem(migratedKey(username), '1');
};

interface ChatSessionsValue {
  sessions: ChatSession[];
  current: ChatSession | undefined;
  currentId: string;
  messages: ChatMessage[];
  sessionsLoaded: boolean;
  loading: boolean;
  setLoading: (v: boolean) => void;
  selectSession: (id: string) => void;
  newChat: () => void;
  deleteChat: (id: string) => void;
  appendMessage: (sessionId: string, message: ChatMessage) => void;
}

const ChatSessionsContext = createContext<ChatSessionsValue | null>(null);

export const useChatSessions = (): ChatSessionsValue => {
  const ctx = useContext(ChatSessionsContext);
  if (!ctx) throw new Error('useChatSessions must be used within a ChatSessionsProvider');
  return ctx;
};

interface ProviderProps {
  username: string;
  children: React.ReactNode;
}

export const ChatSessionsProvider: React.FC<ProviderProps> = ({ username, children }) => {
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [sessionsLoaded, setSessionsLoaded] = useState(false);
  const [currentId, setCurrentId] = useState<string>('');
  const [loading, setLoading] = useState(false);

  const current = sessions.find((s) => s.id === currentId) ?? sessions[0];
  const messages = current ? current.messages : [];

  // Load sessions from the server on mount, migrating any pre-existing
  // local-only history for this user the first time it runs.
  useEffect(() => {
    let cancelled = false;
    setSessionsLoaded(false);
    (async () => {
      let loaded: ChatSession[];
      try {
        const remote = await listSessions();
        loaded = remote.map((s) => ({ ...s, messages: reviveMessages(s.messages) }));
      } catch (err) {
        console.error('Failed to load chat sessions', err);
        if (!cancelled) {
          const legacy = readLegacySessions(username);
          setSessions(legacy.length ? legacy : [blankSession()]);
          setSessionsLoaded(true);
        }
        return;
      }

      if (loaded.length === 0) {
        const legacy = readLegacySessions(username);
        if (legacy.length) {
          const results = await Promise.all(
            legacy.map((s) =>
              saveSession(s.id, s.title, s.messages)
                .then(() => true)
                .catch((err) => {
                  console.error('Failed to migrate chat session', err);
                  return false;
                })
            )
          );
          loaded = legacy;
          if (results.every(Boolean)) clearLegacySessions(username);
        }
      } else {
        clearLegacySessions(username);
      }

      if (cancelled) return;
      setSessions(loaded.length ? loaded : [blankSession()]);
      setSessionsLoaded(true);
    })();
    return () => {
      cancelled = true;
    };
  }, [username]);

  // Keep a valid session selected.
  useEffect(() => {
    if (!sessions.some((s) => s.id === currentId)) {
      setCurrentId(sessions[0] ? sessions[0].id : '');
    }
  }, [sessions, currentId]);

  const selectSession = (id: string) => setCurrentId(id);

  const newChat = () => {
    if (loading) return;
    const session = blankSession();
    setSessions((prev) => [session, ...prev]);
    setCurrentId(session.id);
  };

  const deleteChat = (id: string) => {
    if (loading) return;
    const remaining = sessions.filter((s) => s.id !== id);
    const next = remaining.length ? remaining : [blankSession()];
    setSessions(next);
    if (id === currentId) setCurrentId(next[0].id);
    deleteSession(id).catch((err) => console.error('Failed to delete chat session', err));
  };

  const appendMessage = (sessionId: string, message: ChatMessage) => {
    setSessions((prev) =>
      prev.map((s) => {
        if (s.id !== sessionId) return s;
        const nextMessages = [...s.messages, message];
        const nextTitle =
          s.messages.length === 0 && message.role === 'user' ? deriveTitle([message]) : s.title;
        saveSession(sessionId, nextTitle, nextMessages).catch((err) =>
          console.error('Failed to save chat session', err)
        );
        return { ...s, messages: nextMessages, title: nextTitle, updatedAt: Date.now() };
      })
    );
  };

  const value: ChatSessionsValue = {
    sessions,
    current,
    currentId,
    messages,
    sessionsLoaded,
    loading,
    setLoading,
    selectSession,
    newChat,
    deleteChat,
    appendMessage,
  };

  return <ChatSessionsContext.Provider value={value}>{children}</ChatSessionsContext.Provider>;
};
