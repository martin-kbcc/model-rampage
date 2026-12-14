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
  createSampleGeometryUpload,
  CatalogDataset,
  createSampleAudioUpload,
  createSampleCausalUpload,
  createSampleCoderUpload,
  createSampleRagUpload,
  createSampleOptimizationUpload,
  createSampleVideoUpload,
  createSampleEoUpload,
  fetchCatalogDatasets,
  createSampleRelationalUpload,
  createSampleTelemetryUpload,
  createSampleSegmentUpload,
  createSampleVisionUpload,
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
    "Attach a spreadsheet (.csv), PDF/invoice, photo, or .zip folder below—or pick a saved file from My Data—and tell me in plain words what you want to predict, forecast, extract, count, inspect, or measure.",
};

const ThreadMetaContext = createContext<ThreadMetaContextValue>({
  byId: {},
  onOpenCanvas: () => {},
});

const convertMessage = (m: RampageMessage): ThreadMessageLike => ({
  id: m.id,
  role: m.role,
  createdAt: m.createdAt,
  content: [{ type: "text", text: m.text || "" }],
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
  const id = useAuiState((s) => s.message?.id ?? "");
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
  const id = useAuiState((s) => s.message?.id ?? "");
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

function KeyedRuntimeBody({
  messages,
  isRunning,
  onNew,
  statusNote,
  stagedUpload,
  onClearUpload,
  onTriggerFilePicker,
}: {
  messages: RampageMessage[];
  isRunning: boolean;
  onNew: (msg: AppendMessage) => Promise<void>;
  statusNote: string | null;
  stagedUpload: { uri: string; filename: string; profile: DatasetProfile | null } | null;
  onClearUpload: () => void;
  onTriggerFilePicker: () => void;
}) {
  const runtime = useExternalStoreRuntime({
    messages,
    isRunning,
    convertMessage,
    onNew,
  });

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ThreadPrimitive.Root className="flex min-h-0 flex-1 flex-col bg-slate-950">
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
                onClick={onClearUpload}
                className="text-slate-400 hover:text-white"
              >
                ✕
              </button>
            </div>
          )}

          <ComposerPrimitive.Root className="flex items-end gap-2 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 focus-within:border-emerald-500">
            <button
              type="button"
              onClick={onTriggerFilePicker}
              title="Upload CSV, Parquet, PDF, DOCX, or Inspection Image"
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            >
              <Paperclip className="h-4 w-4" />
            </button>
            <ComposerPrimitive.Input
              placeholder="Ask to forecast demand, score churn, extract PDF tables, or inspect defects..."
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
  const [runtimeSessionKey, setRuntimeSessionKey] = useState<number>(0);
  const [savedThreads, setSavedThreads] = useState<ThreadSummary[]>([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [catalogList, setCatalogList] = useState<CatalogDataset[]>([]);
  const [showCatalogMenu, setShowCatalogMenu] = useState<boolean>(false);
  const [activeSemanticNote, setActiveSemanticNote] = useState<string | null>(null);

  useEffect(() => {
    fetchCatalogDatasets().then(setCatalogList).catch(() => {});
    try {
            const savedPrompt = sessionStorage.getItem("rampage_advisor_prefill_prompt");
      if (savedPrompt) {
        sessionStorage.removeItem("rampage_advisor_prefill_prompt");
        
        setActiveSemanticNote(`Starter request loaded: "${savedPrompt}"`);
      }
      const raw = sessionStorage.getItem("rampage_selected_catalog_dataset");
      if (raw) {
        sessionStorage.removeItem("rampage_selected_catalog_dataset");
        const parsed = JSON.parse(raw);
        if (parsed?.uri) {
          setStagedUpload({
            uri: parsed.uri,
            filename: `@${parsed.slug} (${parsed.filename})`,
            profile: parsed.profile || null,
          });
          setActiveSemanticNote(
            parsed.business_rules || parsed.description || `Linked Data Hub @${parsed.slug}`,
          );
        }
      }
    } catch {}
  }, []);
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

  const handleNewChat = useCallback(() => {
    setThreadId(null);
    setStagedUpload(null);
    setMessages([WELCOME_MESSAGE]);
    setRuntimeSessionKey((k) => k + 1);
    setHistoryOpen(false);
    syncBrowserThreadId(null);
    onResetCanvas();
  }, [onResetCanvas]);

  const loadExistingThread = useCallback(
    async (tid: string) => {
      setStatusNote("Restoring thread from PostgreSQL 17...");
      try {
        const detail = await fetchThreadDetail(tid);
        if (!detail) {
          syncBrowserThreadId(null);
          onResetCanvas();
          return;
        }
        const restored: RampageMessage[] = (detail.messages || []).map((m) => ({
          id: m.id,
          role: m.role,
          text: m.text || "",
          createdAt: new Date(m.createdAt),
          attachedFilename: m.attachedFilename || undefined,
          attachedProfile: m.attachedProfile || null,
          toolRuns: Array.isArray(m.toolRuns) ? m.toolRuns : [],
        }));
        setThreadId(detail.thread_id);
        syncBrowserThreadId(detail.thread_id);
        setMessages([WELCOME_MESSAGE, ...restored]);
        setRuntimeSessionKey((k) => k + 1);

        if (detail.active_canvas_uri) {
          onCanvasReady(detail.active_canvas_uri, detail.active_output_uri);
        } else {
          onResetCanvas();
        }
      } catch (err) {
        console.error("Failed to restore thread:", err);
        syncBrowserThreadId(null);
        onResetCanvas();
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

  const handleDeleteThread = async (e: React.MouseEvent, tid: string) => {
    e.preventDefault();
    e.stopPropagation();
    await deleteThread(tid);
    await refreshThreadList();
    if (threadId === tid) {
      handleNewChat();
      setHistoryOpen(true);
    }
  };

  const handleSampleCoder = async () => {
    setStatusNote("Packaging 5-File Buggy B2B Invoice Reconciliation Python Repo (.zip with failing pytest suite)...");
    try {
      const res = await createSampleCoderUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample code repository");
    } finally {
      setStatusNote(null);
    }
  };

  const handleSampleRag = async () => {
    setStatusNote("Packaging 5-File Enterprise MSA, Cold-Chain SOP & Incident Call Transcript Knowledge Pack...");
    try {
      const res = await createSampleRagUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample knowledge pack");
    } finally {
      setStatusNote(null);
    }
  };

  const handleSampleCausal = async () => {
    setStatusNote("Generating 440-Account Confounded Promo & Discount Uplift CSV...");
    try {
      const res = await createSampleCausalUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample causal uplift CSV");
    } finally {
      setStatusNote(null);
    }
  };

  const handleSampleOptimization = async () => {
    setStatusNote("Generating 18-SKU Replenishment & Budget/Space Optimization CSV...");
    try {
      const res = await createSampleOptimizationUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample optimization CSV");
    } finally {
      setStatusNote(null);
    }
  };

  const handleSampleVideo = async () => {
    setStatusNote("Generating 36-frame conveyor tracking MP4 (4 crossings + 1 jammed fruit)...");
    try {
      const res = await createSampleVideoUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample video MP4");
    } finally {
      setStatusNote(null);
    }
  };

  const handleSampleAudio = async () => {
    setStatusNote("Generating 2-speaker incident call + equipment alarm WAV...");
    try {
      const res = await createSampleAudioUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample incident call WAV");
    } finally {
      setStatusNote(null);
    }
  };

  const handleSampleEo = async () => {
    setStatusNote("Generating 16-bit 6-band x 4-pass HLS satellite GeoTIFF cube...");
    try {
      const res = await createSampleEoUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample 16-bit HLS GeoTIFF");
    } finally {
      setStatusNote(null);
    }
  };

  const handleSampleRelational = async () => {
    setStatusNote("Building 4-table B2B FinTech snowflake relational .zip bundle...");
    try {
      const res = await createSampleRelationalUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample relational ZIP");
    } finally {
      setStatusNote(null);
    }
  };

  const handleSampleTelemetry = async () => {
    setStatusNote("Generating 320-min x 10-sensor microservice cascade CSV...");
    try {
      const res = await createSampleTelemetryUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample telemetry CSV");
    } finally {
      setStatusNote(null);
    }
  };

  const handleSampleGeometry = async () => {
    setStatusNote("Ray-tracing 640x480 metric 3D room scene for MoGe-2...");
    try {
      const res = await createSampleGeometryUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample 3D scene");
    } finally {
      setStatusNote(null);
    }
  };

  const handleSampleSegment = async () => {
    setStatusNote("Generating 640x640 dense 30-item optical sorting conveyor frame...");
    try {
      const res = await createSampleSegmentUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample segmentation image");
    } finally {
      setStatusNote(null);
    }
  };

  const handleSampleVision = async () => {
    setStatusNote("Generating 512x512 photorealistic brushed-metal crack frame...");
    try {
      const res = await createSampleVisionUpload();
      setStagedUpload({
        uri: res.artifact_uri,
        filename: res.filename,
        profile: res.profile,
      });
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample vision image");
    } finally {
      setStatusNote(null);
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
          text: resp.reply || "",
          createdAt: new Date(),
          toolRuns: Array.isArray(resp.tool_runs) ? resp.tool_runs : [],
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

  const metaValue = useMemo<ThreadMetaContextValue>(() => {
    const byId: Record<string, RampageMessage> = {};
    for (const m of messages) byId[m.id] = m;
    return { byId, onOpenCanvas: onCanvasReady };
  }, [messages, onCanvasReady]);

  return (
    <ThreadMetaContext.Provider value={metaValue}>
      <div className="relative flex h-full flex-col bg-slate-950">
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
            <button
              type="button"
              onClick={handleSampleVision}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-rose-300 hover:border-rose-500"
            >
              + Brushed Metal Crack (Anomalib)
            </button>
            <button
              type="button"
              onClick={handleSampleSegment}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-violet-300 hover:border-violet-500"
            >
              + 30-Item Conveyor Count (SAM 2.1)
            </button>
            <button
              type="button"
              onClick={handleSampleGeometry}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-cyan-300 hover:border-cyan-500"
            >
              + 3D Metric Room (MoGe-2)
            </button>
            <button
              type="button"
              onClick={handleSampleTelemetry}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-orange-300 hover:border-orange-500"
            >
              + 10-Sensor Cascade CSV (Datadog Toto)
            </button>
            <button
              type="button"
              onClick={handleSampleRelational}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-pink-300 hover:border-pink-500"
            >
              + 4-Table FinTech DB ZIP (RelICL)
            </button>
            <div className="relative inline-block">
              <button
                type="button"
                onClick={() => {
                  fetchCatalogDatasets().then(setCatalogList).catch(() => {});
                  setShowCatalogMenu((v) => !v);
                }}
                className="rounded-md border border-emerald-500/60 bg-emerald-950/40 px-2.5 py-1 font-mono text-[11px] font-semibold text-emerald-300 hover:bg-emerald-900/50"
              >
                @ Attach from Data Hub ({catalogList.length})
              </button>
              {showCatalogMenu && (
                <div className="absolute left-0 top-8 z-40 w-80 rounded-xl border border-slate-700 bg-slate-900 p-2 shadow-2xl">
                  <div className="mb-1.5 px-2 text-[10px] font-semibold uppercase text-slate-400">
                    Select Data Hub Dataset (Injects Semantic Rules)
                  </div>
                  {catalogList.length === 0 ? (
                    <div className="px-2 py-2 text-xs text-slate-400">
                      No catalog datasets yet — open <strong>Data Hub</strong> in the left rail to upload or seed samples.
                    </div>
                  ) : (
                    <div className="max-h-52 space-y-1 overflow-y-auto">
                      {catalogList.map((cd) => (
                        <button
                          key={cd.dataset_id}
                          type="button"
                          onClick={() => {
                            setStagedUpload({
                              uri: cd.active_uri,
                              filename: `@${cd.slug} (v${cd.active_version} · ${cd.filename})`,
                              profile: cd.profile,
                            });
                            setActiveSemanticNote(cd.business_rules || cd.description || null);
                            setShowCatalogMenu(false);
                          }}
                          className="flex w-full flex-col rounded-lg px-2.5 py-1.5 text-left hover:bg-slate-800"
                        >
                          <div className="flex items-center justify-between text-xs font-medium text-white">
                            <span className="truncate">{cd.display_name}</span>
                            <span className="font-mono text-[10px] text-emerald-400">
                              @{cd.slug} · v{cd.active_version}
                            </span>
                          </div>
                          {cd.description && (
                            <span className="truncate text-[10px] text-slate-400">
                              {cd.description}
                            </span>
                          )}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
            <button
              type="button"
              onClick={handleSampleEo}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-lime-300 hover:border-lime-500"
            >
              + 16-Bit 6-Band Satellite TIFF (Prithvi-EO-2.0)
            </button>
            <button
              type="button"
              onClick={handleSampleAudio}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-cyan-300 hover:border-cyan-500"
            >
              + Incident Call &amp; Sound WAV
            </button>
            <button
              type="button"
              onClick={handleSampleVideo}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-amber-300 hover:border-amber-500"
            >
              + Conveyor Throughput &amp; Jam Video MP4
            </button>
            <button
              type="button"
              onClick={handleSampleOptimization}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-emerald-300 hover:border-emerald-500"
            >
              + 18-SKU Budget &amp; Space Optimizer CSV
            </button>
            <button
              type="button"
              onClick={handleSampleCausal}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-fuchsia-300 hover:border-fuchsia-500"
            >
              + Promo &amp; Discount Uplift CSV (Persuadables vs Sure Things)
            </button>
            <button
              type="button"
              onClick={handleSampleRag}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-emerald-300 hover:border-emerald-500"
            >
              + Private Contracts, SOP &amp; Call Knowledge Pack (.zip)
            </button>
            <button
              type="button"
              onClick={handleSampleCoder}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-indigo-300 hover:border-indigo-500"
            >
              + Buggy Finance Repo (.zip · 3 Failing Pytests)
            </button>
          </div>
        </div>

        {/* Saved PostgreSQL Threads Dropdown (Sibling Load vs Delete Buttons) */}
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
                  className={`flex items-center justify-between gap-2 rounded-lg px-2 py-1 text-xs hover:bg-slate-800 ${
                    t.thread_id === threadId ? "bg-slate-800/90 text-emerald-300" : "text-slate-200"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => loadExistingThread(t.thread_id)}
                    className="min-w-0 flex-1 py-1 text-left"
                  >
                    <div className="truncate font-medium">{t.title}</div>
                    <div className="text-[10px] text-slate-400">
                      {new Date(t.updated_at).toLocaleString()}
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={(e) => handleDeleteThread(e, t.thread_id)}
                    title="Delete thread"
                    className="shrink-0 rounded-md p-2 text-slate-400 hover:bg-red-950/70 hover:text-red-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))
            )}
          </div>
        )}

        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,.parquet,.pdf,.docx,.pptx,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,.npz,.npy,.zip,.sqlite,.db,.wav,.mp3,.flac,.ogg,.m4a,.mp4,.mov,.avi,.mkv,.webm,.md,.markdown,.txt,.rst,.py,.sql,.ts,.tsx,.js,.jsx,.rs,.go,.yaml,.yml,.toml,.sh"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) handleFileUpload(f);
            e.target.value = "";
          }}
        />

        <KeyedRuntimeBody
          key={runtimeSessionKey}
          messages={messages}
          isRunning={isRunning}
          onNew={onNew}
          statusNote={statusNote}
          stagedUpload={stagedUpload}
          onClearUpload={() => setStagedUpload(null)}
          onTriggerFilePicker={() => fileInputRef.current?.click()}
        />
      </div>
    </ThreadMetaContext.Provider>
  );
}
