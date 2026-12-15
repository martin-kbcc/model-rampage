"use client";

import React, { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  ArrowUpRight,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  Layers,
  Lock,
  Play,
  Plus,
  PowerOff,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Thermometer,
  Trash2,
  Upload,
  Zap,
} from "lucide-react";
import {
  CatalogDataset,
  ClusterVramSnapshot,
  FinetunedModelRecord,
  SavedPredictorRecord,
  createSavedPredictor,
  deleteSavedPredictorApi,
  fetchAllPredictors,
  fetchCatalogDatasets,
  fetchClusterVram,
  getCsvDownloadUrl,
  offloadServiceVram,
  reclaimAllIdleVram,
  resetAllWorkspacesApi,
  scoreDatasetUriWithPredictor,
  scoreSampleUnlabeledFintechBatch,
  scoreUploadWithPredictor,
  seedDemoPredictors,
} from "@/lib/api";

const ENGINE_OPTIONS = [
  { id: "svc-tabular", label: "TabICLv2 (Single-Table Frozen In-Context Rows)" },
  { id: "svc-relational", label: "RelICL + TabICLv2 (Multi-Table Graph Frozen In-Context)" },
  { id: "svc-forecasting", label: "Chronos-3 (Time-Series Frozen Context)" },
  { id: "svc-vision-segment", label: "Grounded SAM 2.1 (Zero-Shot Object Counting Profile)" },
  { id: "svc-vision-anomaly", label: "Anomalib WinCLIP (Zero-Shot Defect Profile)" },
  { id: "svc-eo-spectral", label: "NASA/IBM Prithvi-EO-2.0 (16-Bit Satellite Profile)" },
  { id: "svc-audio", label: "Whisper-v3-Turbo + CLAP (Call & Sound Fault Profile)" },
  { id: "svc-video-track", label: "SAM 2.1 + ByteTrack (Video Throughput & Dwell Profile)" },
  { id: "svc-optimizer", label: "HiGHS MILP Solver (Budget & Inventory Optimization Profile)" },
  { id: "svc-causal", label: "CausalPFN (Promo & Discount Uplift Profile)" },
  { id: "svc-rag", label: "Qwen3 Hybrid Citation RAG (Private Knowledge Base Profile)" },
  { id: "svc-coder", label: "Qwen3-Coder-30B-A3B 4-bit (Private Code & ETL Engineering Profile)" },
];

export default function ModelsWorkspacePage() {
  const router = useRouter();
  const [snap, setSnap] = useState<ClusterVramSnapshot | null>(null);
  const [predictors, setPredictors] = useState<SavedPredictorRecord[]>([]);
  const [finetuned, setFinetuned] = useState<FinetunedModelRecord[]>([]);
  const [datasets, setDatasets] = useState<CatalogDataset[]>([]);

  const [activeTab, setActiveTab] = useState<"in_context" | "finetuned">("in_context");
  const [showEnginesDrawer, setShowEnginesDrawer] = useState<boolean>(true);
  const [busy, setBusy] = useState<string | null>(null);

  const [showCreateModal, setShowCreateModal] = useState<boolean>(false);
  const [newName, setNewName] = useState<string>("");
  const [newSvc, setNewSvc] = useState<string>("svc-tabular");
  const [newSourceUri, setNewSourceUri] = useState<string>("");
  const [newTargetTable, setNewTargetTable] = useState<string>("");
  const [newTargetCol, setNewTargetCol] = useState<string>("");
  const [newPrompts, setNewPrompts] = useState<string>("orange, green apple");
  const [newDesc, setNewDesc] = useState<string>("");

  const [scoringPred, setScoringPred] = useState<SavedPredictorRecord | null>(null);
  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [batchCatalogUri, setBatchCatalogUri] = useState<string>("");
  const [lastScoreResult, setLastScoreResult] = useState<any | null>(null);

  const reloadAll = async () => {
    try {
      const [v, p, d] = await Promise.all([
        fetchClusterVram(),
        fetchAllPredictors(),
        fetchCatalogDatasets(),
      ]);
      setSnap(v);
      setPredictors(p.predictors || []);
      setFinetuned(p.finetuned_models || []);
      setDatasets(d);
    } catch {}
  };

  useEffect(() => {
    reloadAll();
    const t = setInterval(() => {
      fetchClusterVram().then(setSnap).catch(() => {});
    }, 5000);
    return () => clearInterval(t);
  }, []);

  const handleOffloadOne = async (serviceId: string) => {
    setBusy(`Offloading ${serviceId} weights from GPU-1...`);
    try {
      await offloadServiceVram(serviceId);
      await reloadAll();
    } finally {
      setBusy(null);
    }
  };

  const handleReclaimAll = async () => {
    setBusy("Paging out all idle GPU-1 specialists...");
    try {
      await reclaimAllIdleVram();
      await reloadAll();
    } finally {
      setBusy(null);
    }
  };

  const handleResetWorkspace = async () => {
    if (
      !confirm(
        "Reset entire workspace (Chats, Data Hub, Batch Jobs, NVMe Cache, User Predictors & Pipelines)?\n\nProtected: All 9 Foundation Engines (:3001–:3009) and HuggingFace caches stay 100% intact.",
      )
    ) {
      return;
    }
    setBusy("Wiping user workspaces & reclaiming GPU-1 VRAM...");
    try {
      await resetAllWorkspacesApi();
      await reloadAll();
    } catch (err: any) {
      alert(err?.message || "Reset failed");
    } finally {
      setBusy(null);
    }
  };

  const handleSeedDemos = async () => {
    setBusy("Freezing 320-account 4-table RelICL context & SAM 2.1 Optical Sorter predictors...");
    try {
      await seedDemoPredictors();
      await reloadAll();
    } catch (err: any) {
      alert(err?.message || "Failed to seed demo predictors");
    } finally {
      setBusy(null);
    }
  };

  const handleCreatePredictor = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy("Freezing labeled reference rows (0 gradient steps)...");
    try {
      const params: Record<string, any> = {};
      if (newSvc === "svc-vision-segment" && newPrompts.trim()) {
        params.prompts = newPrompts
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
      }
      await createSavedPredictor({
        display_name: newName || `${newSvc} predictor`,
        service_id: newSvc,
        source_dataset_uri: newSourceUri || undefined,
        target_table: newTargetTable.trim() || undefined,
        target_column: newTargetCol.trim() || undefined,
        parameters: params,
        description: newDesc,
      });
      setShowCreateModal(false);
      setNewName("");
      setNewTargetTable("");
      setNewTargetCol("");
      setNewDesc("");
      await reloadAll();
    } catch (err: any) {
      alert(err?.message || "Failed to create predictor");
    } finally {
      setBusy(null);
    }
  };

  const handleRunNewBatchScore = async () => {
    if (!scoringPred) return;
    setBusy(`Running frozen forward pass via @${scoringPred.slug}...`);
    try {
      let res: any;
      if (batchFile) {
        res = await scoreUploadWithPredictor(scoringPred.predictor_id, batchFile);
      } else if (batchCatalogUri) {
        res = await scoreDatasetUriWithPredictor(scoringPred.predictor_id, batchCatalogUri);
      } else {
        alert("Choose an unlabeled file or Data Hub dataset, or click the 1-click Sample button below.");
        return;
      }
      setLastScoreResult(res);
      await reloadAll();
    } catch (err: any) {
      alert(err?.message || "Batch scoring failed");
    } finally {
      setBusy(null);
    }
  };

  const handleRunSample15Unlabeled = async (pred: SavedPredictorRecord) => {
    setBusy("Generating 15 brand-new unlabeled FinTech accounts (no target column) & scoring via RelICL...");
    try {
      const res = await scoreSampleUnlabeledFintechBatch(pred.predictor_id);
      setLastScoreResult(res);
      await reloadAll();
    } catch (err: any) {
      alert(err?.message || "Sample unlabeled scoring failed");
    } finally {
      setBusy(null);
    }
  };

  const handleOpenScoredInWorkbench = (pred: SavedPredictorRecord, respObj?: any) => {
    const outUri = respObj?.output_artifact_uri || pred.last_scored_output_uri;
    const cvUri = respObj?.canvas_payload_uri || pred.last_scored_canvas_uri;
    if (!outUri) return;
    sessionStorage.setItem(
      "rampage_selected_catalog_dataset",
      JSON.stringify({
        dataset_id: pred.predictor_id,
        slug: `${pred.slug}_scored`,
        display_name: `${pred.display_name} (Scored Batch)`,
        uri: outUri,
        filename: "scored_new_batch.parquet",
        profile: null,
        description: `Scored unlabeled batch output from frozen predictor @${pred.slug}.`,
        business_rules: "Query this scored predictions table directly using query_dataset_sql.",
        canvas_payload_uri: cvUri,
      }),
    );
    router.push(`/workbench?predictor=${encodeURIComponent(pred.slug)}`);
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto bg-slate-950 p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-cyan-400">
            <Cpu className="h-4 w-4" />
            Model Registry, Frozen In-Context Predictors &amp; GPU VRAM Lifecycle
          </div>
          <h1 className="mt-1 text-xl font-bold text-white">
            Inference Predictors vs. Fine-Tuned Checkpoints
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {busy && (
            <span className="animate-pulse rounded-lg bg-cyan-500/15 px-3 py-1.5 text-xs text-cyan-300">
              {busy}
            </span>
          )}
          <button
            type="button"
            onClick={reloadAll}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200 hover:border-cyan-500"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
          <button
            type="button"
            onClick={handleReclaimAll}
            className="inline-flex items-center gap-1.5 rounded-xl border border-amber-500/50 bg-amber-950/30 px-3 py-2 text-xs font-semibold text-amber-200 hover:bg-amber-900/50"
          >
            <PowerOff className="h-3.5 w-3.5" />
            Reclaim Idle GPU-1 VRAM
          </button>
          <button
            type="button"
            onClick={handleResetWorkspace}
            className="inline-flex items-center gap-1.5 rounded-xl border border-rose-800/70 bg-rose-950/30 px-3 py-2 text-xs font-semibold text-rose-300 hover:bg-rose-900/50"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset Clean Env
          </button>
        </div>
      </div>

      {/* Protected Hardware & 9 Foundation Engines Drawer */}
      <div className="mt-4 rounded-2xl border border-slate-800 bg-slate-900/50 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <Lock className="h-4 w-4 text-emerald-400" />
            <span className="text-xs font-bold uppercase tracking-wider text-slate-200">
              Protected Platform Infrastructure: Dual RTX 4090 GPUs &amp; 15 Foundation Microservices (:3001–:3015)
            </span>
            <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
              {snap?.services.filter((s) => s.online).length ?? 15}/15 ONLINE ·{" "}
              {snap?.resident_specialists_count ?? 0} WARM IN VRAM
            </span>
          </div>

          <button
            type="button"
            onClick={() => setShowEnginesDrawer((v) => !v)}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-300 hover:text-white"
          >
            {showEnginesDrawer ? "Collapse Engines" : "Inspect GPU & 9 Engines"}
            {showEnginesDrawer ? (
              <ChevronUp className="h-3.5 w-3.5" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" />
            )}
          </button>
        </div>

        {showEnginesDrawer && snap && (
          <div className="mt-4 space-y-4">
            {snap.gpus.length > 0 && (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {snap.gpus.map((g) => (
                  <div
                    key={g.gpu_index}
                    className="rounded-xl border border-slate-800 bg-slate-950/80 p-3.5"
                  >
                    <div className="flex items-center justify-between">
                      <div>
                        <div className="text-[11px] font-semibold text-cyan-300">{g.role}</div>
                        <div className="text-sm font-bold text-white">{g.name}</div>
                      </div>
                      <div className="flex items-center gap-3 font-mono text-xs text-slate-300">
                        <span className="inline-flex items-center gap-1">
                          <Zap className="h-3.5 w-3.5 text-amber-400" />
                          {g.utilization_pct}%
                        </span>
                        <span className="inline-flex items-center gap-1">
                          <Thermometer className="h-3.5 w-3.5 text-rose-400" />
                          {g.temperature_c}°C
                        </span>
                      </div>
                    </div>
                    <div className="mt-2">
                      <div className="flex justify-between font-mono text-[11px] text-slate-400">
                        <span>
                          Used {(Number(g.used_mb ?? 0) / 1024).toFixed(2)} / {(Number(g.total_mb ?? 0) / 1024).toFixed(1)} GB (
                          {g.used_pct}%)
                        </span>
                        <span className="text-emerald-400">
                          Free {(Number(g.free_mb ?? 0) / 1024).toFixed(2)} GB
                        </span>
                      </div>
                      <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                        <div
                          style={{ width: `${Math.min(100, g.used_pct)}%` }}
                          className={`h-full ${g.gpu_index === 0 ? "bg-violet-500" : "bg-cyan-400"}`}
                        />
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 xl:grid-cols-3">
              {snap.services.map((s) => {
                const isResident =
                  s.residency_state === "gpu_resident" || s.residency_state === "busy_gpu";
                return (
                  <div
                    key={s.service_id}
                    className="flex items-center justify-between rounded-xl border border-slate-800/90 bg-slate-950/70 px-3 py-2.5 text-xs"
                  >
                    <div className="min-w-0 pr-2">
                      <div className="flex items-center gap-2">
                        <span className="font-mono font-bold text-slate-100">{s.service_id}</span>
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[9px] font-bold uppercase ${
                            isResident
                              ? "bg-emerald-500/20 text-emerald-300"
                              : s.online
                                ? "bg-cyan-500/15 text-cyan-300"
                                : "bg-rose-950 text-rose-300"
                          }`}
                        >
                          {s.online ? (isResident ? "WARM GPU" : "ONLINE · COLD") : "OFFLINE"}
                        </span>
                      </div>
                      <div className="truncate text-[11px] text-slate-400">{s.display_name}</div>
                    </div>

                    <div className="flex shrink-0 items-center gap-2 font-mono text-[10px]">
                      <span className="text-cyan-300">{Number(s.torch_reserved_mb ?? 0).toFixed(0)}MB</span>
                      {isResident && (
                        <button
                          type="button"
                          onClick={() => handleOffloadOne(s.service_id)}
                          className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-amber-300 hover:bg-amber-500/25"
                        >
                          Offload
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Two-Tab Switcher */}
      <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setActiveTab("in_context")}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-bold transition ${
              activeTab === "in_context"
                ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/60"
                : "bg-slate-900 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Layers className="h-4 w-4 text-emerald-400" />
            1. In-Context &amp; Zero-Shot Predictors (No Gradient Descent · {predictors.length})
          </button>

          <button
            type="button"
            onClick={() => setActiveTab("finetuned")}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-bold transition ${
              activeTab === "finetuned"
                ? "bg-violet-500/20 text-violet-200 ring-1 ring-violet-500/60"
                : "bg-slate-900 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Sparkles className="h-4 w-4 text-violet-400" />
            2. Fine-Tuned Models (Gradient Descent · {finetuned.length})
          </button>
        </div>

        {activeTab === "in_context" && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleSeedDemos}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-emerald-500"
            >
              <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
              + Seed 2 Demo Predictors
            </button>
            <button
              type="button"
              onClick={() => {
                if (!newSourceUri && datasets[0]) setNewSourceUri(datasets[0].active_uri);
                setShowCreateModal(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
            >
              <Plus className="h-3.5 w-3.5" />
              Save New In-Context Predictor
            </button>
          </div>
        )}
      </div>

      {/* TAB 1: SAVED IN-CONTEXT & ZERO-SHOT PREDICTORS */}
      {activeTab === "in_context" && (
        <div className="mt-5 space-y-4">
          <div className="rounded-xl border border-emerald-500/25 bg-emerald-950/15 p-3.5 text-xs text-slate-300">
            <strong className="text-emerald-300">How Saved In-Context Predictors Work (0 Gradient Steps):</strong>{" "}
            Saving a predictor freezes your clean labeled reference rows{" "}
            <code className="text-emerald-300">(X_context, y_context)</code> or calibrated zero-shot prompts. Whenever a brand-new{" "}
            <strong>100% unlabeled batch</strong> arrives later, the foundation Transformer attends directly over this frozen snapshot in a single forward pass.
          </div>

          {predictors.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-800 p-10 text-center">
              <div className="text-sm font-semibold text-slate-200">
                No Saved In-Context Predictors yet
              </div>
              <p className="mx-auto mt-1 max-w-lg text-xs text-slate-500">
                Click <strong>+ Seed 2 Demo Predictors</strong> above to freeze our 320-account 4-table FinTech RelICL graph predictor and score brand-new unlabeled applicant batches in one click!
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {predictors.map((pred) => (
                <div
                  key={pred.predictor_id}
                  className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/60 p-4"
                >
                  <div>
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div>
                        <div className="text-base font-bold text-white">{pred.display_name}</div>
                        <div className="mt-1 flex flex-wrap items-center gap-2 font-mono text-[11px]">
                          <span className="text-emerald-400">@{pred.slug}</span>
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-cyan-300">
                            v{pred.active_version}
                          </span>
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-amber-300">
                            {pred.service_id}
                          </span>
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={async () => {
                          if (confirm(`Delete saved predictor @${pred.slug}?`)) {
                            await deleteSavedPredictorApi(pred.predictor_id);
                            await reloadAll();
                          }
                        }}
                        className="rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:border-rose-800 hover:text-rose-300"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    {pred.description && (
                      <p className="mt-2.5 text-xs text-slate-400">{pred.description}</p>
                    )}

                    <div className="mt-3 grid grid-cols-3 gap-2 rounded-xl border border-slate-800/80 bg-slate-950/70 p-2.5 font-mono text-[11px]">
                      <div>
                        <div className="text-[10px] text-slate-500">Frozen Context</div>
                        <div className="font-bold text-cyan-300">
                          {pred.context_row_count > 0
                            ? `${pred.context_row_count} rows`
                            : "Zero-Shot Task"}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-slate-500">
                          {pred.validation_metric_name || "Target"}
                        </div>
                        <div className="truncate font-bold text-emerald-300">
                          {pred.validation_metric_value !== null &&
                          pred.validation_metric_value !== undefined
                            ? pred.validation_metric_value
                            : pred.target_column || "configured"}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-slate-500">Batches Scored</div>
                        <div className="font-bold text-white">{pred.total_batches_scored}</div>
                      </div>
                    </div>
                  </div>

                  <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          setScoringPred(pred);
                          setBatchFile(null);
                          setBatchCatalogUri("");
                          setLastScoreResult(null);
                        }}
                        className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                      >
                        <Play className="h-3.5 w-3.5 fill-current" />
                        Score New Unlabeled Batch
                      </button>

                      {pred.predictor_kind === "in_context_relational" && (
                        <button
                          type="button"
                          onClick={() => {
                            setScoringPred(pred);
                            handleRunSample15Unlabeled(pred);
                          }}
                          className="inline-flex items-center gap-1 rounded-xl border border-pink-500/40 bg-pink-950/30 px-3 py-1.5 text-xs font-medium text-pink-200 hover:bg-pink-900/40"
                        >
                          <Sparkles className="h-3.5 w-3.5 text-pink-400" />
                          Test 15 Unlabeled Accounts
                        </button>
                      )}
                    </div>

                    {pred.last_scored_output_uri && (
                      <div className="flex items-center gap-1.5">
                        <a
                          href={getCsvDownloadUrl(pred.last_scored_output_uri)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] text-slate-200 hover:border-emerald-500"
                        >
                          <Download className="h-3 w-3" />
                          CSV
                        </a>
                        <button
                          type="button"
                          onClick={() => handleOpenScoredInWorkbench(pred)}
                          className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-950/30 px-2.5 py-1 text-[11px] font-medium text-emerald-300 hover:bg-emerald-900/50"
                        >
                          Inspect
                          <ArrowUpRight className="h-3 w-3" />
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* TAB 2: FINE-TUNED MODELS (GRADIENT DESCENT — CAPSTONE PHASE 11) */}
      {activeTab === "finetuned" && (
        <div className="mt-5 space-y-4">
          <div className="rounded-xl border border-violet-500/30 bg-violet-950/15 p-4 text-xs text-slate-300">
            <div className="font-semibold text-violet-300">
              When Gradient-Descent Fine-Tuning Beats In-Context / Zero-Shot (Phase 11 Capstone — svc-finetune :3013)
            </div>
            <p className="mt-1 text-slate-400">
              Most organizations start in Tab 1 because they lack large labeled training sets. Once you accumulate verified domain labels, gradient-descent fine-tuning produces compact sub-7ms weights: <strong>Apache-2.0 RF-DETR</strong> (object detection/segmentation), <strong>DINOv2-LoRA</strong> (visual grading), <strong>ModernBERT</strong> (text classification), and <strong>Whisper-LoRA</strong> (domain speech ASR).
            </p>
          </div>

          {finetuned.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-800 p-10 text-center text-xs text-slate-500">
              0 gradient-descent checkpoints registered. Scheduled for Phase 11 Capstone after our Audio/Video/Optimizer specialists and Pipelines/REST APIs are live.
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              {finetuned.map((m) => (
                <div key={m.model_id} className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                  <div className="font-bold text-white">{m.display_name}</div>
                  <div className="font-mono text-xs text-violet-300">
                    @{m.slug} · {m.base_architecture} ({m.epochs} epochs)
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* MODAL 1: SAVE NEW IN-CONTEXT PREDICTOR */}
      {showCreateModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <form
            onSubmit={handleCreatePredictor}
            className="w-full max-w-lg space-y-3.5 rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-white">
                Freeze &amp; Save In-Context / Zero-Shot Predictor
              </h3>
              <button
                type="button"
                onClick={() => setShowCreateModal(false)}
                className="text-xs text-slate-400 hover:text-white"
              >
                Close
              </button>
            </div>

            <div>
              <label className="block text-[11px] text-slate-400">Predictor Display Name</label>
              <input
                type="text"
                required
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="e.g. Merchant Q4 Churn In-Context Predictor"
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white"
              />
            </div>

            <div>
              <label className="block text-[11px] text-slate-400">Foundation Specialist Engine</label>
              <select
                value={newSvc}
                onChange={(e) => setNewSvc(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
              >
                {ENGINE_OPTIONS.map((o) => (
                  <option key={o.id} value={o.id}>
                    {o.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-[11px] text-slate-400">
                Labeled Reference Dataset from Data Hub (Frozen as In-Context Support)
              </label>
              <select
                value={newSourceUri}
                onChange={(e) => setNewSourceUri(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
              >
                <option value="">-- None (Pure Zero-Shot Task Profile) --</option>
                {datasets.map((d) => (
                  <option key={d.dataset_id} value={d.active_uri}>
                    @{d.slug} · {d.display_name} ({d.modality})
                  </option>
                ))}
              </select>
            </div>

            {(newSvc === "svc-tabular" || newSvc === "svc-relational") && (
              <div className="grid grid-cols-2 gap-3">
                {newSvc === "svc-relational" && (
                  <div>
                    <label className="block text-[11px] text-slate-400">
                      Root Target Table (optional)
                    </label>
                    <input
                      type="text"
                      value={newTargetTable}
                      onChange={(e) => setNewTargetTable(e.target.value)}
                      placeholder="e.g. accounts"
                      className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-pink-300"
                    />
                  </div>
                )}
                <div>
                  <label className="block text-[11px] text-slate-400">
                    Target Column (auto-detected if blank)
                  </label>
                  <input
                    type="text"
                    value={newTargetCol}
                    onChange={(e) => setNewTargetCol(e.target.value)}
                    placeholder="e.g. account_default"
                    className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-amber-300"
                  />
                </div>
              </div>
            )}

            {newSvc === "svc-vision-segment" && (
              <div>
                <label className="block text-[11px] text-slate-400">
                  Frozen Object Prompts (comma-separated)
                </label>
                <input
                  type="text"
                  value={newPrompts}
                  onChange={(e) => setNewPrompts(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-amber-300"
                />
              </div>
            )}

            <div>
              <label className="block text-[11px] text-slate-400">Notes / Description</label>
              <textarea
                rows={2}
                value={newDesc}
                onChange={(e) => setNewDesc(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-xs text-white"
              />
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setShowCreateModal(false)}
                className="rounded-xl border border-slate-700 px-4 py-2 text-xs text-slate-300"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                Freeze Context &amp; Save v1
              </button>
            </div>
          </form>
        </div>
      )}

      {/* MODAL 2: SCORE BRAND-NEW UNLABELED BATCH */}
      {scoringPred && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <div className="w-full max-w-lg space-y-4 rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl">
            <div className="flex items-center justify-between">
              <div>
                <div className="font-mono text-xs text-emerald-400">@{scoringPred.slug}</div>
                <h3 className="text-base font-bold text-white">
                  Score New Unlabeled Batch ({scoringPred.context_row_count} Frozen Support Rows)
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setScoringPred(null)}
                className="text-xs text-slate-400 hover:text-white"
              >
                Close
              </button>
            </div>

            <div className="space-y-3">
              <div>
                <label className="block text-[11px] text-slate-400">
                  Option A: Upload Unlabeled Batch File (.csv, .parquet, .zip) — Target Column NOT Required
                </label>
                <input
                  type="file"
                  onChange={(e) => setBatchFile(e.target.files?.[0] || null)}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-xs text-slate-200"
                />
              </div>

              <div>
                <label className="block text-[11px] text-slate-400">
                  Option B: Or Pick an Unlabeled Batch Archive from Data Hub
                </label>
                <select
                  value={batchCatalogUri}
                  onChange={(e) => setBatchCatalogUri(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                >
                  <option value="">-- Select Data Hub Dataset --</option>
                  {datasets.map((d) => (
                    <option key={d.dataset_id} value={d.active_uri}>
                      @{d.slug} · {d.display_name}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              {scoringPred.predictor_kind === "in_context_relational" ? (
                <button
                  type="button"
                  onClick={() => handleRunSample15Unlabeled(scoringPred)}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-pink-500/50 bg-pink-950/30 px-3 py-2 text-xs font-semibold text-pink-200 hover:bg-pink-900/50"
                >
                  <Sparkles className="h-3.5 w-3.5 text-pink-400" />
                  1-Click: Score 15 Unlabeled Accounts (.zip)
                </button>
              ) : (
                <span />
              )}

              <button
                type="button"
                onClick={handleRunNewBatchScore}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                <Upload className="h-3.5 w-3.5" />
                Run Frozen Forward Pass
              </button>
            </div>

            {lastScoreResult?.response && (
              <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/20 p-3.5 text-xs">
                <div className="font-semibold text-emerald-300">
                  Status: {lastScoreResult.response.status.toUpperCase()} (
                  {lastScoreResult.response.execution_time_ms} ms)
                </div>
                {lastScoreResult.response.error_message && (
                  <div className="mt-1 font-mono text-rose-400">
                    {lastScoreResult.response.error_message}
                  </div>
                )}
                {lastScoreResult.response.output_artifact_uri && (
                  <div className="mt-2.5 flex items-center gap-2">
                    <a
                      href={getCsvDownloadUrl(lastScoreResult.response.output_artifact_uri)}
                      className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 font-semibold text-white hover:bg-emerald-500"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Download Scored Batch CSV
                    </a>
                    <button
                      type="button"
                      onClick={() =>
                        handleOpenScoredInWorkbench(scoringPred, lastScoreResult.response)
                      }
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-200 hover:border-emerald-400"
                    >
                      Open in Workbench Canvas &amp; SQL
                      <ArrowUpRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
