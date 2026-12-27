import type {
  ChatCompleteEventData,
  CompactResponse,
  ConversationListResponse,
  ConversationMessagesResponse,
  FixtureDetailResponse,
  FixtureListResponse,
  HealthResponse,
  IncidentDossier,
  IncidentListResponse,
  IntakeResponse,
  SessionTreeResponse,
  TaskInput,
  TraceDetailResponse,
  TraceListResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) {
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      const txt = await res.text().catch(() => "");
      if (txt) detail = txt.slice(0, 300);
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>("/health"),

  listIncidents: () => requestJson<IncidentListResponse>("/api/incidents"),

  getIncidentDossier: (incidentId: string) =>
    requestJson<IncidentDossier>(`/api/incidents/${encodeURIComponent(incidentId)}`),

  listFixtures: () => requestJson<FixtureListResponse>("/api/fixtures"),

  getFixture: (name: string) =>
    requestJson<FixtureDetailResponse>(`/api/fixtures/${encodeURIComponent(name)}`),

  runIntake: (payload: { task_input: TaskInput; close: boolean; call_label?: string }) =>
    requestJson<IntakeResponse>("/api/intake", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listConversations: () => requestJson<ConversationListResponse>("/api/conversations"),

  getConversationMessages: (conversationId: string, leafId?: string | null) => {
    const qs = leafId ? `?leaf_id=${encodeURIComponent(leafId)}` : "";
    return requestJson<ConversationMessagesResponse>(
      `/api/conversations/${encodeURIComponent(conversationId)}/messages${qs}`,
    );
  },

  getConversationTree: (conversationId: string) =>
    requestJson<SessionTreeResponse>(
      `/api/conversations/${encodeURIComponent(conversationId)}/tree`,
    ),

  compactConversation: (
    conversationId: string,
    body: { leaf_id?: string | null; custom_instructions?: string; force?: boolean },
  ) =>
    requestJson<CompactResponse>(
      `/api/conversations/${encodeURIComponent(conversationId)}/compact`,
      {
        method: "POST",
        body: JSON.stringify(body),
      },
    ),

  switchBranch: (conversationId: string, leafId: string | null) =>
    requestJson<{ active_leaf_id: string | null; active_path_length: number }>(
      `/api/conversations/${encodeURIComponent(conversationId)}/branch`,
      {
        method: "POST",
        body: JSON.stringify({ leaf_id: leafId }),
      },
    ),

  deleteConversation: (conversationId: string) =>
    requestJson<{ deleted: boolean }>(
      `/api/conversations/${encodeURIComponent(conversationId)}`,
      { method: "DELETE" },
    ),

  listTraces: (incidentId?: string | null, limit = 80) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (incidentId) params.set("incident_id", incidentId);
    return requestJson<TraceListResponse>(`/api/traces?${params.toString()}`);
  },

  getTraceDetail: (traceId: string) =>
    requestJson<TraceDetailResponse>(`/api/traces/${encodeURIComponent(traceId)}`),
};

export interface ChatStreamCallbacks {
  onThinking?: (data: { text: string; delta?: boolean; progress?: number }) => void;
  onProgress?: (data: { step?: string; progress?: number; [key: string]: unknown }) => void;
  onAnswer?: (data: { text: string; delta?: boolean; progress?: number }) => void;
  onComplete?: (data: ChatCompleteEventData) => void;
  onError?: (message: string) => void;
}

/**
 * Stream POST `/api/chat/stream` using Fetch ReadableStream (native EventSource only supports GET).
 */
export async function streamCommandChat(
  req: {
    query: string;
    incident_id?: string | null;
    conversation_id?: string | null;
    user_id?: string;
    leaf_id?: string | null;
  },
  callbacks: ChatStreamCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/chat/stream", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({
      query: req.query,
      incident_id: req.incident_id || null,
      conversation_id: req.conversation_id || null,
      user_id: req.user_id || "commander",
      leaf_id: req.leaf_id || null,
    }),
    signal,
  });

  if (!response.ok || !response.body) {
    const errText = await response.text().catch(() => `HTTP ${response.status}`);
    throw new Error(errText || `HTTP ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchFrame = (rawFrame: string) => {
    let eventName = "message";
    const dataLines: string[] = [];
    for (const rawLine of rawFrame.split(/\r?\n/)) {
      if (!rawLine || rawLine.startsWith(":")) continue;
      if (rawLine.startsWith("event:")) {
        eventName = rawLine.slice("event:".length).trim();
      } else if (rawLine.startsWith("data:")) {
        dataLines.push(rawLine.slice("data:".length).trim());
      }
    }
    if (dataLines.length === 0) return;
    let payload: Record<string, unknown>;
    try {
      payload = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }

    if (eventName === "thinking") {
      callbacks.onThinking?.(payload as { text: string; delta?: boolean; progress?: number });
    } else if (eventName === "progress") {
      callbacks.onProgress?.(payload as { step?: string; progress?: number });
    } else if (eventName === "answer") {
      callbacks.onAnswer?.(payload as { text: string; delta?: boolean; progress?: number });
    } else if (eventName === "complete") {
      callbacks.onComplete?.(payload as unknown as ChatCompleteEventData);
    } else if (eventName === "error") {
      const msg = String(payload.message || payload.error || "流式查询发生未知错误");
      callbacks.onError?.(msg);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      if (frame.trim()) dispatchFrame(frame);
    }
  }
  buffer += decoder.decode();
  if (buffer.trim()) dispatchFrame(buffer);
}
