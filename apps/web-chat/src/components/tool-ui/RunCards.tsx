"use client";

import React from "react";
import { ArrowUpRight, CheckCircle2, Database, AlertTriangle } from "lucide-react";
import { DatasetProfile, ToolRunRecord } from "@/lib/api";

export function DatasetBadgeCard({ profile, filename }: { profile: DatasetProfile; filename?: string }) {
  return (
    <div className="mt-2 rounded-xl border border-slate-700/80 bg-slate-900/90 p-3 text-xs">
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-1.5 font-medium text-slate-200">
          <Database className="h-3.5 w-3.5 text-emerald-400" />
          {filename || "Attached Dataset"}
        </span>
        <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[10px] uppercase text-slate-300">
          {profile.suggested_domain}
        </span>
      </div>
      <div className="mt-1.5 text-[11px] text-slate-400">
        {profile.row_count.toLocaleString()} rows · {profile.column_count} columns (
        {profile.columns.slice(0, 4).map((c) => c.name).join(", ")}
        {profile.columns.length > 4 ? "…" : ""})
      </div>
    </div>
  );
}

export function SpecialistRunCard({
  run,
  onOpenCanvas,
}: {
  run: ToolRunRecord;
  onOpenCanvas: (canvasUri: string, outputUri?: string | null) => void;
}) {
  const isOk = run.status === "completed";
  const summary = run.summary || {};
  const metric = summary.backtest || summary.validation_metric;

  return (
    <div className="mt-3 rounded-xl border border-slate-700/80 bg-slate-900/90 p-3.5 text-xs">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-semibold text-slate-100">
          {isOk ? (
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          ) : (
            <AlertTriangle className="h-4 w-4 text-amber-400" />
          )}
          {run.service_id} · {summary.model_used || run.status}
        </div>
        <span className="font-mono text-[11px] text-slate-400">
          {(run.execution_time_ms / 1000).toFixed(2)}s
        </span>
      </div>

      {summary.domain === "coding" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Files Patched: <strong className="text-indigo-300">{summary.files_changed_count} (+{summary.total_lines_added} / -{summary.total_lines_removed})</strong>
          </span>
          <span>
            Sandbox: <strong className="text-emerald-400">{summary.verification_status === "tests_passed" ? `pytest ${summary.sandbox_tests_passed}/${summary.sandbox_tests_passed + summary.sandbox_tests_failed} PASSED` : "AST Verified"}</strong>
          </span>
          <span>
            Speed: <strong className="text-cyan-300">{summary.generation_tok_per_s} tok/s</strong>
          </span>
        </div>
      )}

      {summary.domain === "rag" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Corpus: <strong className="text-cyan-300">{summary.documents_indexed} doc(s) · {summary.total_chunks_indexed} passages</strong>
          </span>
          <span>
            Top Evidence Match: <strong className="text-emerald-400">{(summary.top_rerank_score * 100).toFixed(1)}%</strong>
          </span>
          <span>
            Claim Faithfulness: <strong className="text-yellow-300">{(summary.groundedness_score * 100).toFixed(1)}%</strong>
          </span>
        </div>
      )}

      {summary.domain === "causal" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            True Causal Lift (ATE): <strong className="text-emerald-400">{summary.outcome_kind === "binary" ? `${(summary.ate_estimate * 100).toFixed(1)}%` : summary.ate_estimate}</strong>
          </span>
          <span>
            Persuadables: <strong className="text-fuchsia-300">{summary.persuadables_count}</strong> · Sure Things: <strong className="text-sky-300">{summary.sure_things_count}</strong>
          </span>
          <span>
            Promo Budget Saved: <strong className="text-yellow-300">{summary.budget_saved_pct}% (+${summary.savings_vs_treat_all.toLocaleString()})</strong>
          </span>
        </div>
      )}

      {summary.domain === "optimization" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Optimal Net Value: <strong className="text-emerald-400">${summary.optimal_objective_value.toLocaleString()}</strong>
          </span>
          <span>
            Lift vs. Rule-of-Thumb: <strong className="text-yellow-300">+${summary.net_gain_vs_baseline.toLocaleString()} (+{summary.improvement_vs_baseline_pct}%)</strong>
          </span>
          <span>
            Funded: <strong className="text-cyan-300">{summary.funded_items_count}/{summary.num_decision_items} items</strong>
          </span>
        </div>
      )}

      {summary.domain === "video" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Unique Objects: <strong className="text-emerald-400">{summary.unique_tracks_total} IDs</strong>
          </span>
          <span>
            Gate Crossings: <strong className="text-yellow-300">{summary.line_crossings_total}</strong>
          </span>
          <span>
            Stalled / Dwell Alerts: <strong className="text-rose-400">{summary.high_dwell_track_count} (max {summary.max_zone_dwell_s}s)</strong>
          </span>
        </div>
      )}

      {summary.domain === "audio" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Dialogue: <strong className="text-cyan-300">{summary.num_speakers} speaker(s) · {summary.utterance_count} turns ({summary.detected_language.toUpperCase()})</strong>
          </span>
          <span>
            Peak Sound Alert: <strong className="text-rose-400">{(summary.peak_anomaly_prob * 100).toFixed(1)}% ({summary.dominant_acoustic_anomaly})</strong>
          </span>
        </div>
      )}

      {summary.domain === "batch" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Batch Scored: <strong className="text-amber-300">{summary.completed_items}/{summary.total_items} items</strong>
          </span>
          <span>
            Throughput: <strong className="text-emerald-400">{summary.throughput_items_per_sec} items/s</strong>
          </span>
          <span>
            Stager: <strong className="text-cyan-300">{summary.nvme_cache_hit ? "NVMe Cache Hit" : summary.staging_mode}</strong>
          </span>
        </div>
      )}

      {summary.domain === "eo_spectral" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Disturbed Area: <strong className="text-rose-400">{summary.changed_area_ha} ha ({summary.changed_area_pct}%)</strong>
          </span>
          <span>
            Dominant Band: <strong className="text-amber-300">{summary.dominant_divergent_band}</strong>
          </span>
        </div>
      )}

      {summary.domain === "relational" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Tables: <strong className="text-pink-300">{summary.tables_count} ({summary.max_hop_depth}-hop)</strong>
          </span>
          <span>
            {summary.metric_name}: <strong className="text-emerald-400">{summary.relicl_score}</strong>{" "}
            <span className="text-slate-400">(vs {summary.single_table_score} single-table, +{summary.relative_lift_pct}%)</span>
          </span>
        </div>
      )}

      {summary.domain === "telemetry" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Root Cause: <strong className="text-orange-300">{summary.primary_root_cause_sensor || "Nominal"}</strong>
          </span>
          <span>
            Breached: <strong className="text-rose-400">{summary.anomalous_sensors_count}/{summary.num_sensors} sensors</strong>
          </span>
        </div>
      )}

      {summary.domain === "geometry_3d" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            FoV: <strong className="text-cyan-300">{summary.fov_x_deg}° × {summary.fov_y_deg}°</strong>
          </span>
          <span>
            Metric Depth: <strong className="text-emerald-400">{summary.depth_min_m}m – {summary.depth_max_m}m</strong>
          </span>
        </div>
      )}

      {summary.domain === "segmentation" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Counted: <strong className="text-violet-300">{summary.total_instances} instances</strong>
          </span>
          <span>
            Coverage: <strong className="text-emerald-400">{summary.total_coverage_pct}%</strong>
          </span>
        </div>
      )}

      {summary.domain === "vision" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Anomaly Score: <strong className="text-rose-400">{summary.anomaly_score}</strong>
          </span>
          <span>
            Hotspots: <strong className="text-slate-100">{summary.defect_regions_count}</strong>
          </span>
          <span
            className={`rounded px-1.5 py-0.5 font-medium ${
              summary.is_anomalous ? "bg-rose-500/20 text-rose-300" : "bg-emerald-500/20 text-emerald-300"
            }`}
          >
            {summary.is_anomalous ? "ANOMALY DETECTED" : "PASS · NOMINAL"}
          </span>
        </div>
      )}

      {summary.domain === "documents" && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            Pages: <strong className="text-amber-400">{summary.page_count}</strong>
          </span>
          <span>
            Parquet Tables: <strong className="text-emerald-400">{summary.tables_extracted}</strong>
          </span>
          {summary.primary_table_rows > 0 && (
            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 font-medium text-amber-300">
              Active Table: {summary.primary_table_rows} rows
            </span>
          )}
        </div>
      )}

      {metric && (
        <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span>
            {metric.metric_name}: <strong className="text-emerald-400">{metric.specialist_score}</strong>
          </span>
          <span className="text-slate-500">vs {metric.baseline_name} ({metric.baseline_score})</span>
          <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-medium text-emerald-300">
            {metric.relative_improvement_pct >= 0 ? "+" : ""}
            {metric.relative_improvement_pct}% uplift
          </span>
        </div>
      )}

      {run.canvas_payload_uri && (
        <button
          type="button"
          onClick={() => onOpenCanvas(run.canvas_payload_uri!, run.output_artifact_uri)}
          className="mt-2.5 inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-emerald-300 hover:bg-slate-700"
        >
          Open Interactive Canvas
          <ArrowUpRight className="h-3.5 w-3.5" />
        </button>
      )}
    </div>
  );
}
