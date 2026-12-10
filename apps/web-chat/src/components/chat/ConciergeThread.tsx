"use client";

import React, { createContext, useCallback, useContext, useMemo, useRef, useState } from "react";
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
import { Paperclip, SendHorizontal, Sparkles } from "lucide-react";
import {
  DatasetProfile,
  HardwareBracket,
  ToolRunRecord,
  buildSampleChurnTabularFile,
  buildSampleRetailForecastFile,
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
}: {
  hardwareBracket: HardwareBracket;
  onCanvasReady: (canvasUri: string, outputUri?: string | null) => void;
}) {
  const [messages, setMessages] = useState<RampageMessage[]>([
    {
      id: "welcome-0",
      role: "assistant",
      createdAt: new Date(),
      text:
        "Hi! I am the Model Rampage Concierge.\n\n" +
        "Drop a CSV or Parquet dataset below—or load a 1-click sample—and I will route your task to dedicated zero-shot foundation microservices (Chronos-3 for forecasting, TabICLv2 for tabular risk & regression) with automatic leakage and backtest verification.",
    },
  ]);
  const [isRunning, setIsRunning] = useState(false);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [stagedUpload, setStagedUpload] = useState<{
    uri: string;
    filename: string;
    profile: DatasetProfile | null;
  } | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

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
            hardware_bracket: hardwareBracket,
          },
          (status) => setStatusNote(status),
          (run) => setStatusNote(`Completed ${run.service_id} in ${(run.execution_time_ms / 1000).toFixed(1)}s`),
        );

        setThreadId(resp.thread_id);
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
    [hardwareBracket, onCanvasReady, stagedUpload, threadId],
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
        <ThreadPrimitive.Root className="flex h-full flex-col bg-slate-950">
          <div className="flex flex-wrap items-center gap-2 border-b border-slate-800/80 bg-slate-900/40 px-4 py-2 text-xs">
            <span className="flex items-center gap-1 text-slate-400">
              <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
              Quick Samples:
            </span>
            <button
              type="button"
              onClick={() => handleFileUpload(buildSampleRetailForecastFile())}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-emerald-300 hover:border-emerald-500"
            >
              + Load Retail Demand CSV (Chronos-3)
            </button>
            <button
              type="button"
              onClick={() => handleFileUpload(buildSampleChurnTabularFile())}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-sky-300 hover:border-sky-500"
            >
              + Load SaaS Churn CSV (TabICLv2)
            </button>
          </div>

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
              accept=".csv,.parquet"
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
                title="Upload CSV or Parquet"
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
