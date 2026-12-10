"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  AssistantRuntimeProvider,
  ComposerPrimitive,
  MessagePrimitive,
  ThreadPrimitive,
  useAuiState,
  useExternalStoreRuntime,
  type AppendMessage,
  type ThreadMessageLike,
} from "@assistant-ui/react";
import { History, Paperclip, Plus, SendHorizontal, Sparkles, Trash2 } from "lucide-react";
import {
  DatasetProfile,
  HardwareBracket,
  ThreadSummary,
  ToolRunRecord,
  buildSampleChurnTabularFile,
  buildSampleRetailForecastFile,
  createSamplePdfUpload,
  deleteThread,
  fetchThreadDetail,
  fetchThreads,
  streamChatTurn,
  uploadDataset,
} from "@/lib/api";
import { DatasetBadgeCard, SpecialistRunCard } from "@/components/tool-ui/RunCards";

interface RampageMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  createdAt: Date;
  attachedProfile?: DatasetProfile | null;
  attachedFilename?: string;
  toolRuns?: ToolRunRecord[];
}

interface ThreadMetaContextValue {
  byId: Record<string, RampageMessage>;
  onOpenCanvas: (canvasUri: string, outputUri?: string | null) => void;
}

const STORAGE_KEY = "rampage_active_thread_id";

const WELCOME_MESSAGE: RampageMessage = {
  id: "welcome-0",
  role: "assistant",
  createdAt: new Date(),
  text:
    "Hi! I am the Model Rampage Concierge.\n\n" +
    "Drop a CSV or Parquet dataset below—or load a 1-click sample—and I will route your task to dedicated zero-shot foundation microservices (Chronos-3 for forecasting, TabICLv2 for tabular risk & regression) with automatic leakage and backtest verification.",
};

const ThreadMetaContext = createContext<ThreadMetaContextValue>({
  byId: {},
  onOpenCanvas: () => {},
});

const convertMessage = (m: RampageMessage): ThreadMessageLike => ({
  id: m.id,
  role: m.role,
  createdAt: m.createdAt,
  content: [{ type: "text", text: m.text }],
});

function syncBrowserThreadId(tid: string | null) {
  if (typeof window === "undefined") return;
  const url = new URL(window.location.href);
  if (tid) {
    window.localStorage.setItem(STORAGE_KEY, tid);
    url.searchParams.set("thread", tid);
  } else {
    window.localStorage.removeItem(STORAGE_KEY);
    url.searchParams.delete("thread");
  }
  window.history.replaceState({}, "", url.toString());
}

function UserMessageBubble() {
  const id = useAuiState((s) => s.message.id);
  const { byId } = useContext(ThreadMetaContext);
  const meta = byId[id];

  return (
    <MessagePrimitive.Root className="mb-4 flex flex-col items-end">
      <div className="max-w-[85%] rounded-2xl bg-emerald-600 px-4 py-2.5 text-sm text-white shadow">
        <MessagePrimitive.Parts />
      </div>
      {meta?.attachedProfile && (
        <div className="max-w-[85%]">
          <DatasetBadgeCard profile={meta.attachedProfile} filename={meta.attachedFilename} />
        </div>
      )}
    </MessagePrimitive.Root>
  );
}

function AssistantMessageBubble() {
  const id = useAuiState((s) => s.message.id);
  const { byId, onOpenCanvas } = useContext(ThreadMetaContext);
  const meta = byId[id];

  return (
    <MessagePrimitive.Root className="mb-5 flex flex-col items-start">
      <div className="max-w-[92%] rounded-2xl border border-slate-800 bg-slate-900/80 px-4 py-3 text-sm leading-relaxed text-slate-100">
        <div className="whitespace-pre-wrap">
          <MessagePrimitive.Parts />
        </div>
        {meta?.toolRuns?.map((run) => (
          <SpecialistRunCard key={run.request_id} run={run} onOpenCanvas={onOpenCanvas} />
        ))}
      </div>
    </MessagePrimitive.Root>
  );
}

export function ConciergeThread({
  hardwareBracket,
  onCanvasReady,
  onResetCanvas,
}: {
  hardwareBracket: HardwareBracket;
  onCanvasReady: (canvasUri: string, outputUri?: string | null) => void;
  onResetCanvas: () => void;
}) {
  const [messages, setMessages] = useState<RampageMessage[]>([WELCOME_MESSAGE]);
  const [savedThreads, setSavedThreads] = useState<ThreadSummary[]>([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [stagedUpload, setStagedUpload] = useState<{
    uri: string;
    filename: string;
    profile: DatasetProfile | null;
  } | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const refreshThreadList = useCallback(async () => {
    const list = await fetchThreads();
    setSavedThreads(list);
  }, []);

  const loadExistingThread = useCallback(
    async (tid: string) => {
      setStatusNote("Restoring thread from PostgreSQL 17...");
      try {
        const detail = await fetchThreadDetail(tid);
        if (!detail) {
          syncBrowserThreadId(null);
          return;
        }
        setThreadId(detail.thread_id);
        syncBrowserThreadId(detail.thread_id);
        const restored: RampageMessage[] = detail.messages.map((m) => ({
          id: m.id,
          role: m.role,
          text: m.text,
          createdAt: new Date(m.createdAt),
          attachedFilename: m.attachedFilename || undefined,
          attachedProfile: m.attachedProfile || null,
          toolRuns: m.toolRuns || [],
        }));
        setMessages([WELCOME_MESSAGE, ...restored]);
        if (detail.active_canvas_uri) {
          onCanvasReady(detail.active_canvas_uri, detail.active_output_uri);
        } else {
          onResetCanvas();
        }
      } catch (err) {
        console.error("Failed to restore thread:", err);
      } finally {
        setStatusNote(null);
        setHistoryOpen(false);
      }
    },
    [onCanvasReady, onResetCanvas],
  );

  useEffect(() => {
    refreshThreadList();
    if (typeof window === "undefined") return;
    const urlTid = new URLSearchParams(window.location.search).get("thread");
    const savedTid = urlTid || window.localStorage.getItem(STORAGE_KEY);
    if (savedTid) {
      loadExistingThread(savedTid);
    }
  }, [loadExistingThread, refreshThreadList]);

  const handleNewChat = () => {
    setThreadId(null);
    setStagedUpload(null);
    setMessages([WELCOME_MESSAGE]);
    setHistoryOpen(false);
    syncBrowserThreadId(null);
    onResetCanvas();
  };

  const handleDeleteThread = async (e: React.MouseEvent, tid: string) => {
    e.stopPropagation();
    await deleteThread(tid);
    await refreshThreadList();
    if (threadId === tid) {
      handleNewChat();
    }
  };

  const handleSamplePdf = async () => {
    setStatusNote("Generating 2-page Q4 Invoice & 42-day SKU Demand PDF...");
    try {
      const res = await createSamplePdfUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample PDF");
    } finally {
      setStatusNote(null);
    }
  };

  const handleFileUpload = async (file: File) => {
    setStatusNote(`Profiling ${file.name} with Polars...`);
    try {
      const res = await uploadDataset(file);
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Upload failed");
    } finally {
      setStatusNote(null);
    }
  };

  const onNew = useCallback(
    async (msg: AppendMessage) => {
      const textPart = msg.content.find((p) => p.type === "text");
      const rawText = textPart && "text" in textPart ? textPart.text.trim() : "";
      if (!rawText) return;

      const currentUpload = stagedUpload;
      setStagedUpload(null);

      const userMsg: RampageMessage = {
        id: `usr_${Date.now()}`,
        role: "user",
        text: rawText,
        createdAt: new Date(),
        attachedProfile: currentUpload?.profile,
        attachedFilename: currentUpload?.filename,
      };
      setMessages((prev) => [...prev, userMsg]);
      setIsRunning(true);
      setStatusNote("Concierge inspecting request...");

      try {
        const resp = await streamChatTurn(
          {
            thread_id: threadId,
            message: rawText,
            artifact_uri: currentUpload?.uri || null,
            attached_filename: currentUpload?.filename || null,
            attached_profile: currentUpload?.profile || null,
            hardware_bracket: hardwareBracket,
          },
          (status) => setStatusNote(status),
          (run) =>
            setStatusNote(
              `Completed ${run.service_id} in ${(run.execution_time_ms / 1000).toFixed(1)}s`,
            ),
        );

        setThreadId(resp.thread_id);
        syncBrowserThreadId(resp.thread_id);
        refreshThreadList();

        const asstMsg: RampageMessage = {
          id: `asst_${Date.now()}`,
          role: "assistant",
          text: resp.reply,
          createdAt: new Date(),
          toolRuns: resp.tool_runs,
        };
        setMessages((prev) => [...prev, asstMsg]);

        if (resp.active_canvas_uri) {
          onCanvasReady(resp.active_canvas_uri, resp.active_output_uri);
        }
      } catch (err: any) {
        setMessages((prev) => [
          ...prev,
          {
            id: `err_${Date.now()}`,
            role: "assistant",
            createdAt: new Date(),
            text:
              `Connection issue talking to Gateway / Concierge LLM: ${err?.message || err}.\n\n` +
              `Make sure gateway-api (port 8080) and your Concierge LLM (vLLM on GPU 0 or OpenAI-compatible endpoint) are running.`,
          },
        ]);
      } finally {
        setIsRunning(false);
        setStatusNote(null);
      }
    },
    [hardwareBracket, onCanvasReady, refreshThreadList, stagedUpload, threadId],
  );

  const runtime = useExternalStoreRuntime({
    messages,
    isRunning,
    convertMessage,
    onNew,
  });

  const metaValue = useMemo<ThreadMetaContextValue>(() => {
    const byId: Record<string, RampageMessage> = {};
    for (const m of messages) byId[m.id] = m;
    return { byId, onOpenCanvas: onCanvasReady };
  }, [messages, onCanvasReady]);

  return (
    <ThreadMetaContext.Provider value={metaValue}>
      <AssistantRuntimeProvider runtime={runtime}>
        <ThreadPrimitive.Root className="relative flex h-full flex-col bg-slate-950">
          {/* PostgreSQL Thread Bar + Quick Samples */}
          <div className="flex flex-col gap-2 border-b border-slate-800/80 bg-slate-900/40 px-4 py-2.5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setHistoryOpen((v) => !v)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:border-slate-500"
                >
                  <History className="h-3.5 w-3.5 text-emerald-400" />
                  Saved Chats ({savedThreads.length})
                </button>
                {threadId && (
                  <span className="font-mono text-[10px] text-slate-500">{threadId}</span>
                )}
              </div>

              <button
                type="button"
                onClick={handleNewChat}
                className="inline-flex items-center gap-1 rounded-lg bg-emerald-600/90 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-emerald-500"
              >
                <Plus className="h-3.5 w-3.5" />
                New Chat
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="flex items-center gap-1 text-slate-400">
                <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
                Samples:
              </span>
              <button
                type="button"
                onClick={() => handleFileUpload(buildSampleRetailForecastFile())}
                className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-emerald-300 hover:border-emerald-500"
              >
                + Retail Demand CSV (Chronos-3)
              </button>
              <button
                type="button"
                onClick={() => handleFileUpload(buildSampleChurnTabularFile())}
                className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-sky-300 hover:border-sky-500"
              >
                + SaaS Churn CSV (TabICLv2)
              </button>
              <button
                type="button"
                onClick={handleSamplePdf}
                className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-amber-300 hover:border-amber-500"
              >
                + Invoice & Demand PDF (Docling)
              </button>
            </div>
          </div>

          {/* Saved PostgreSQL Threads Dropdown */}
          {historyOpen && (
            <div className="absolute left-4 right-4 top-12 z-20 max-h-72 overflow-y-auto rounded-xl border border-slate-700 bg-slate-900 p-2 shadow-2xl">
              {savedThreads.length === 0 ? (
                <div className="p-3 text-center text-xs text-slate-400">
                  No saved PostgreSQL threads yet. Send a message to persist your first session!
                </div>
              ) : (
                savedThreads.map((t) => (
                  <div
                    key={t.thread_id}
                    onClick={() => loadExistingThread(t.thread_id)}
                    className={`flex cursor-pointer items-center justify-between gap-2 rounded-lg px-3 py-2 text-xs hover:bg-slate-800 ${
                      t.thread_id === threadId ? "bg-slate-800/90 text-emerald-300" : "text-slate-200"
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-medium">{t.title}</div>
                      <div className="text-[10px] text-slate-400">
                        {new Date(t.updated_at).toLocaleString()}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => handleDeleteThread(e, t.thread_id)}
                      title="Delete thread"
                      className="rounded p-1 text-slate-400 hover:bg-red-950/60 hover:text-red-400"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          )}

          <ThreadPrimitive.Viewport className="flex-1 overflow-y-auto px-4 py-5">
            <ThreadPrimitive.Messages
              components={{
                UserMessage: UserMessageBubble,
                AssistantMessage: AssistantMessageBubble,
              }}
            />
            {statusNote && (
              <div className="mt-2 animate-pulse text-xs text-emerald-400">{statusNote}</div>
            )}
          </ThreadPrimitive.Viewport>

          <div className="border-t border-slate-800 bg-slate-900/60 p-3">
            {stagedUpload && (
              <div className="mb-2 flex items-center justify-between rounded-lg border border-emerald-500/40 bg-emerald-950/30 px-3 py-1.5 text-xs text-emerald-200">
                <span>
                  Ready: <strong>{stagedUpload.filename}</strong> (
                  {stagedUpload.profile?.row_count.toLocaleString() ?? "?"} rows)
                </span>
                <button
                  type="button"
                  onClick={() => setStagedUpload(null)}
                  className="text-slate-400 hover:text-white"
                >
                  ✕
                </button>
              </div>
            )}

            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,.parquet,.pdf,.docx,.pptx,.png,.jpg,.jpeg"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleFileUpload(f);
                e.target.value = "";
              }}
            />

            <ComposerPrimitive.Root className="flex items-end gap-2 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 focus-within:border-emerald-500">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                title="Upload CSV, Parquet, PDF, DOCX, or Invoice Image"
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
              >
                <Paperclip className="h-4 w-4" />
              </button>
              <ComposerPrimitive.Input
                placeholder="Ask to forecast demand, score churn risk, or explain capabilities..."
                rows={1}
                className="max-h-32 flex-1 resize-none bg-transparent py-1 text-sm text-slate-100 placeholder-slate-500 focus:outline-none"
              />
              <ComposerPrimitive.Send className="rounded-lg bg-emerald-600 p-2 text-white hover:bg-emerald-500 disabled:opacity-40">
                <SendHorizontal className="h-4 w-4" />
              </ComposerPrimitive.Send>
            </ComposerPrimitive.Root>
          </div>
        </ThreadPrimitive.Root>
      </AssistantRuntimeProvider>
    </ThreadMetaContext.Provider>
  );
}
