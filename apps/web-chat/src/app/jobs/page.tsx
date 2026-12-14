"use client";

import React, { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { ArrowUpRight, Download, HardDrive, Layers, Play, Sparkles, Zap } from "lucide-react";
import {
  BatchJobRecord,
  CatalogDataset,
  createSampleConveyorBatchDataset,
  fetchBatchJobs,
  fetchCatalogDatasets,
  getCsvDownloadUrl,
  launchBatchJob,
} from "@/lib/api";

const BATCH_SPECIALISTS = [
  { id: "svc-vision-segment", label: "Grounded SAM 2.1 (Batch Object Counting & Masks)" },
  { id: "svc-vision-anomaly", label: "Anomalib WinCLIP (Batch Surface Defect Triage)" },
  { id: "svc-geometry-3d", label: "Microsoft MoGe-2 (Batch 3D Metric Depth)" },
  { id: "svc-documents", label: "IBM Docling (Batch PDF-to-Parquet Extraction)" },
  { id: "svc-eo-spectral", label: "NASA/IBM Prithvi-EO-2.0 (Batch 16-Bit Satellite Tiles)" },
  { id: "svc-audio", label: "Call Transcription & Sound Fault Inspector (Batch WAV/MP3)" },
  { id: "svc-video-track", label: "Video Object Tracker, Throughput & Dwell (Batch MP4/MOV)" },
];

export default function BatchJobsWorkspacePage() {
  const router = useRouter();
  const [jobs, setJobs] = useState<BatchJobRecord[]>([]);
  const [datasets, setDatasets] = useState<CatalogDataset[]>([]);
  const [selectedUri, setSelectedUri] = useState<string>("");
  const [serviceId, setServiceId] = useState<string>("svc-vision-segment");
  const [promptsText, setPromptsText] = useState<string>("orange, green apple");
  const [stagingMode, setStagingMode] = useState<string>("auto");
  const [busyNote, setBusyNote] = useState<string | null>(null);

  const refresh = async () => {
    const [jList, dList] = await Promise.all([fetchBatchJobs(), fetchCatalogDatasets()]);
    setJobs(jList);
    setDatasets(dList);
    if (!selectedUri && dList.length > 0) {
      const batchPref = dList.find((d) => d.modality === "batch") || dList[0];
      setSelectedUri(batchPref.active_uri);
    }
  };

  useEffect(() => {
    refresh().catch(() => {});
    const timer = setInterval(() => {
      fetchBatchJobs().then(setJobs).catch(() => {});
    }, 1500);
    return () => clearInterval(timer);
  }, []);

  const handleSeed24FrameZip = async () => {
    setBusyNote("Generating 24-frame optical sorting conveyor .zip archive in Data Hub...");
    try {
      const ds = await createSampleConveyorBatchDataset();
      await refresh();
      setSelectedUri(ds.active_uri);
      setServiceId("svc-vision-segment");
      setPromptsText("orange, green apple");
    } catch (err: any) {
      alert(err?.message || "Failed to generate sample batch ZIP");
    } finally {
      setBusyNote(null);
    }
  };

  const handleLaunch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedUri) {
      alert("Select or seed a batch archive first.");
      return;
    }
    setBusyNote("Acquiring GPU-1 VRAM lease & staging archive onto local NVMe...");
    try {
      const params: Record<string, any> = {};
      if (serviceId === "svc-vision-segment" && promptsText.trim()) {
        params.prompts = promptsText
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
      }
      await launchBatchJob({
        input_uri: selectedUri,
        service_id: serviceId,
        staging_mode: stagingMode,
        parameters: params,
        max_concurrency: 4,
        prefer_ray: true,
      });
      await refresh();
    } catch (err: any) {
      alert(err?.message || "Failed to launch batch job");
    } finally {
      setBusyNote(null);
    }
  };

  const handleOpenBatchInWorkbench = (job: BatchJobRecord) => {
    if (!job.output_parquet_uri) return;
    sessionStorage.setItem(
      "rampage_selected_catalog_dataset",
      JSON.stringify({
        dataset_id: job.job_id,
        slug: job.job_id,
        display_name: job.job_name,
        uri: job.output_parquet_uri,
        filename: "batch_predictions.parquet",
        profile: null,
        description: `Batch output Parquet from ${job.service_id} (${job.completed_items} items).`,
        business_rules: "Query this batch_predictions.parquet table directly with query_dataset_sql.",
        canvas_payload_uri: job.canvas_payload_uri,
      }),
    );
    router.push(`/workbench?batch_job=${encodeURIComponent(job.job_id)}`);
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto bg-slate-950 p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-400">
            <Layers className="h-4 w-4" />
            Two-Tier NVMe Pre-Stager (s5cmd) &amp; Ray Data GPU Batch Engine
          </div>
          <h1 className="mt-1 text-xl font-bold text-white">
            Distributed Multi-Item Batch Inference Queue
          </h1>
        </div>

        <div className="flex items-center gap-2.5">
          {busyNote && (
            <span className="animate-pulse rounded-lg bg-amber-500/15 px-3 py-1.5 text-xs text-amber-300">
              {busyNote}
            </span>
          )}
          <button
            type="button"
            onClick={handleSeed24FrameZip}
            className="inline-flex items-center gap-1.5 rounded-xl border border-violet-500/50 bg-violet-950/30 px-3.5 py-2 text-xs font-semibold text-violet-200 hover:bg-violet-900/50"
          >
            <Sparkles className="h-3.5 w-3.5 text-violet-400" />
            + Seed 24-Image Conveyor Batch ZIP
          </button>
        </div>
      </div>

      <form
        onSubmit={handleLaunch}
        className="mt-5 grid grid-cols-1 gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 lg:grid-cols-12"
      >
        <div className="lg:col-span-4">
          <label className="block text-[11px] font-medium text-slate-400">
            Source Archive / Dataset (Data Hub)
          </label>
          <select
            value={selectedUri}
            onChange={(e) => setSelectedUri(e.target.value)}
            className="mt-1 w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-white"
          >
            <option value="">-- Select Data Hub Dataset --</option>
            {datasets.map((d) => (
              <option key={d.dataset_id} value={d.active_uri}>
                @{d.slug} · {d.display_name} ({d.modality})
              </option>
            ))}
          </select>
        </div>

        <div className="lg:col-span-3">
          <label className="block text-[11px] font-medium text-slate-400">
            GPU-1 Foundation Specialist
          </label>
          <select
            value={serviceId}
            onChange={(e) => setServiceId(e.target.value)}
            className="mt-1 w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-white"
          >
            {BATCH_SPECIALISTS.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>
        </div>

        <div className="lg:col-span-2">
          <label className="block text-[11px] font-medium text-slate-400">
            Prompts / Target Classes
          </label>
          <input
            type="text"
            value={promptsText}
            onChange={(e) => setPromptsText(e.target.value)}
            placeholder="orange, green apple"
            className="mt-1 w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 font-mono text-xs text-amber-300"
          />
        </div>

        <div className="lg:col-span-2">
          <label className="block text-[11px] font-medium text-slate-400">
            Storage Ingestion Tier
          </label>
          <select
            value={stagingMode}
            onChange={(e) => setStagingMode(e.target.value)}
            className="mt-1 w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-cyan-300"
          >
            <option value="auto">Auto (&lt;50GB Local NVMe s5cmd)</option>
            <option value="stream">Force Windowed Stream (&gt;50GB)</option>
          </select>
        </div>

        <div className="flex items-end lg:col-span-1">
          <button
            type="submit"
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-2 text-xs font-bold text-white shadow-lg hover:bg-emerald-500"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            Run
          </button>
        </div>
      </form>

      <div className="mt-6 space-y-3">
        {jobs.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-slate-800 p-10 text-center text-xs text-slate-500">
            No batch jobs yet. Click <strong>+ Seed 24-Image Conveyor Batch ZIP</strong> above and hit <strong>Run</strong> to watch s5cmd local NVMe pre-staging and parallel GPU-1 scoring live!
          </div>
        ) : (
          jobs.map((job) => {
            const pct =
              job.total_items > 0
                ? Math.min(100, Math.round(((job.completed_items + job.failed_items) / job.total_items) * 100))
                : job.status === "completed"
                  ? 100
                  : 8;

            return (
              <div key={job.job_id} className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-semibold text-white">{job.job_name}</span>
                      <span className="font-mono text-xs text-slate-400">({job.job_id})</span>
                      <span
                        className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase ${
                          job.status === "completed"
                            ? "bg-emerald-500/20 text-emerald-300"
                            : job.status === "failed"
                              ? "bg-rose-500/20 text-rose-300"
                              : "animate-pulse bg-amber-500/20 text-amber-300"
                        }`}
                      >
                        {job.status}
                      </span>
                    </div>

                    <div className="mt-1.5 flex flex-wrap items-center gap-3 font-mono text-[11px] text-slate-400">
                      <span className="inline-flex items-center gap-1 text-cyan-300">
                        <HardDrive className="h-3.5 w-3.5" />
                        {job.nvme_cache_hit ? "NVMe CACHE HIT" : job.staging_mode} ({job.nvme_staging_ms} ms)
                      </span>
                      <span className="inline-flex items-center gap-1 text-emerald-300">
                        <Zap className="h-3.5 w-3.5" />
                        {job.throughput_items_per_sec} items/s ({job.execution_engine})
                      </span>
                      {job.vram_evicted_services?.length > 0 && (
                        <span className="text-amber-300">
                          Paged LRU: {job.vram_evicted_services.join(", ")}
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="flex items-center gap-2">
                    {job.output_parquet_uri && (
                      <>
                        <a
                          href={getCsvDownloadUrl(job.output_parquet_uri)}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-200 hover:border-amber-400"
                        >
                          <Download className="h-3.5 w-3.5" />
                          Batch CSV
                        </a>
                        <button
                          type="button"
                          onClick={() => handleOpenBatchInWorkbench(job)}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                        >
                          Query &amp; Inspect in Workbench
                          <ArrowUpRight className="h-3.5 w-3.5" />
                        </button>
                      </>
                    )}
                  </div>
                </div>

                <div className="mt-3">
                  <div className="flex justify-between font-mono text-[11px] text-slate-400">
                    <span>
                      Progress: {job.completed_items} completed / {job.total_items} items
                      {job.failed_items > 0 ? ` (${job.failed_items} failed)` : ""}
                    </span>
                    <span>{pct}%</span>
                  </div>
                  <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      style={{ width: `${pct}%` }}
                      className={`h-full transition-all duration-300 ${
                        job.status === "failed" ? "bg-rose-500" : "bg-emerald-500"
                      }`}
                    />
                  </div>
                </div>

                {job.error_message && (
                  <div className="mt-2 font-mono text-xs text-rose-400">{job.error_message}</div>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
