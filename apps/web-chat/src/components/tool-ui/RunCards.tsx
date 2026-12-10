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
