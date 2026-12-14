"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import { Download, Filter, HardDrive, Layers, Search, Zap } from "lucide-react";
import {
  BatchContactSheetCanvasPayload,
  BatchContactTileItem,
  getCsvDownloadUrl,
  getRawArtifactUrl,
} from "@/lib/api";

export function BatchContactSheetViewer({
  payload,
  outputUri,
}: {
  payload: BatchContactSheetCanvasPayload;
  outputUri?: string | null;
}) {
  const [search, setSearch] = useState<string>("");
  const [onlyFlagged, setOnlyFlagged] = useState<boolean>(false);
  const [minScore, setMinScore] = useState<number>(0);
  const [selectedTile, setSelectedTile] = useState<BatchContactTileItem | null>(null);
  const histChartRef = useRef<HTMLDivElement | null>(null);

  const maxScore = useMemo(() => {
    const vals = payload.items.map((i) => Number(i.primary_score ?? 0));
    return vals.length ? Math.max(...vals, 1) : 10;
  }, [payload.items]);

  useEffect(() => {
    setMinScore(0);
    setOnlyFlagged(false);
    setSelectedTile(null);
  }, [payload.job_id]);

  const filteredItems = useMemo(() => {
    const q = search.trim().toLowerCase();
    return payload.items.filter((it) => {
      if (onlyFlagged && !it.flagged) return false;
      if (Number(it.primary_score ?? 0) < minScore) return false;
      if (q && !it.filename.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [payload.items, search, onlyFlagged, minScore]);

  useEffect(() => {
    if (!histChartRef.current || !payload.items.length) return;
    const chart = echarts.init(histChartRef.current);

    chart.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
      },
      grid: { left: 42, right: 14, top: 12, bottom: 24 },
      xAxis: {
        type: "category",
        data: payload.items.map((i) => `#${i.item_idx}`),
        axisLabel: { color: "#94a3b8", fontSize: 9 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          type: "bar",
          data: payload.items.map((i) => ({
            value: Number(i.primary_score ?? 0),
            itemStyle: {
              color: i.flagged ? "#f43f5e" : "#10b981",
              borderRadius: [3, 3, 0, 0],
            },
          })),
        },
      ],
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(histChartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [payload.items]);

  const csvUri = outputUri || payload.batch_parquet_uri;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-400">
            <Layers className="h-4 w-4" />
            Batch Inference Contact Sheet · {payload.target_service_id}
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <h2 className="text-lg font-semibold text-white">{payload.model_used}</h2>
            <span className="inline-flex items-center gap-1 rounded-full bg-cyan-500/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-cyan-300 ring-1 ring-cyan-500/40">
              <HardDrive className="h-3 w-3" />
              {payload.nvme_cache_hit ? "NVMe CACHE HIT" : payload.staging_mode} ({payload.nvme_staging_ms}ms)
            </span>
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-emerald-300 ring-1 ring-emerald-500/40">
              <Zap className="h-3 w-3" />
              {payload.throughput_items_per_sec} items/s
            </span>
          </div>
        </div>

        {csvUri && (
          <a
            href={getCsvDownloadUrl(csvUri)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-500"
          >
            <Download className="h-3.5 w-3.5" />
            Batch Ledger CSV
          </a>
        )}
      </div>

      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Scored Archive Items</div>
          <div className="mt-1 font-mono text-lg font-bold text-emerald-400">
            {payload.completed_items} / {payload.total_items}
          </div>
          <div className="text-[11px] text-slate-500">Engine: {payload.execution_engine}</div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Batch Distribution Range</div>
          <div className="mt-1 font-mono text-lg font-bold text-slate-100">
            {payload.aggregate_metrics?.min_primary_score ?? 0} –{" "}
            {payload.aggregate_metrics?.max_primary_score ?? 0}
          </div>
          <div className="text-[11px] text-slate-500">
            Mean: {payload.aggregate_metrics?.mean_primary_score ?? 0}
            {payload.aggregate_metrics?.total_objects_across_batch !== undefined
              ? ` · Total: ${payload.aggregate_metrics.total_objects_across_batch}`
              : ""}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">VRAM Lease &amp; NVMe Staging</div>
          <div className="mt-1 font-mono text-sm font-bold text-cyan-300">
            {payload.vram_evicted_services?.length
              ? `Paged ${payload.vram_evicted_services.length} idle model(s)`
              : "Direct GPU-1 Lease"}
          </div>
          <div className="truncate text-[11px] text-slate-500">
            {payload.vram_evicted_services?.join(", ") || "Zero S3 network I/O during GPU loop"}
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
        <div className="mb-1 text-xs font-medium text-slate-300">
          Per-Frame Primary Metric Profile Across Batch (#1 → #{payload.total_items})
        </div>
        <div ref={histChartRef} className="h-28 w-full" />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/80 px-4 py-2.5 text-xs">
        <div className="relative min-w-[180px] flex-1">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter filename..."
            className="w-full rounded-lg border border-slate-800 bg-slate-950 py-1.5 pl-8 pr-2 text-xs text-slate-100"
          />
        </div>

        <div className="flex items-center gap-2">
          <Filter className="h-3.5 w-3.5 text-amber-400" />
          <span className="text-slate-300">Min Score:</span>
          <input
            type="range"
            min={0}
            max={maxScore}
            step={maxScore > 5 ? 1 : 0.05}
            value={minScore}
            onChange={(e) => setMinScore(Number(e.target.value))}
            className="h-1.5 w-24 cursor-pointer accent-amber-400"
          />
          <span className="w-8 font-mono text-amber-300">{minScore}</span>
        </div>

        <button
          type="button"
          onClick={() => setOnlyFlagged((v) => !v)}
          className={`rounded-lg px-2.5 py-1 text-[11px] font-medium ${
            onlyFlagged
              ? "bg-rose-500/25 text-rose-200 ring-1 ring-rose-400"
              : "bg-slate-950 text-slate-400 hover:text-slate-200"
          }`}
        >
          Flagged Only
        </button>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-4">
        {filteredItems.map((tile) => (
          <div
            key={tile.item_idx}
            onClick={() => setSelectedTile(tile)}
            className={`group cursor-pointer overflow-hidden rounded-xl border bg-slate-900/70 transition ${
              tile.flagged
                ? "border-rose-500/60 hover:border-rose-400"
                : "border-slate-800 hover:border-amber-400/70"
            }`}
          >
            {tile.thumbnail_uri ? (
              <div className="relative aspect-square w-full overflow-hidden bg-slate-950">
                <img
                  src={getRawArtifactUrl(tile.thumbnail_uri)}
                  alt={tile.filename}
                  loading="lazy"
                  className="h-full w-full object-cover transition group-hover:scale-105"
                />
                <span className="absolute left-1.5 top-1.5 rounded bg-slate-950/85 px-1.5 py-0.5 font-mono text-[10px] font-bold text-slate-200">
                  #{tile.item_idx}
                </span>
              </div>
            ) : (
              <div className="flex aspect-video items-center justify-center bg-slate-950 font-mono text-xs text-slate-500">
                #{tile.item_idx} · {tile.status}
              </div>
            )}

            <div className="p-2.5">
              <div className="truncate font-mono text-[11px] font-medium text-slate-200">
                {tile.filename}
              </div>
              <div className="mt-1 flex items-center justify-between font-mono text-[10px]">
                <span className="font-bold text-emerald-400">{tile.primary_metric_label}</span>
                <span className="text-slate-400">{tile.secondary_metric_label}</span>
              </div>
            </div>
          </div>
        ))}
      </div>

      {selectedTile && (
        <div
          onClick={() => setSelectedTile(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-6"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="max-w-xl space-y-3 rounded-2xl border border-slate-700 bg-slate-900 p-5 shadow-2xl"
          >
            <div className="flex items-center justify-between gap-4">
              <div>
                <div className="font-mono text-sm font-bold text-white">
                  #{selectedTile.item_idx} · {selectedTile.filename}
                </div>
                <div className="font-mono text-xs text-emerald-400">
                  {selectedTile.primary_metric_label} · {selectedTile.secondary_metric_label} (
                  {selectedTile.execution_time_ms} ms)
                </div>
              </div>
              <button
                type="button"
                onClick={() => setSelectedTile(null)}
                className="rounded-lg border border-slate-700 px-2.5 py-1 text-xs text-slate-300 hover:text-white"
              >
                Close
              </button>
            </div>
            {selectedTile.thumbnail_uri && (
              <img
                src={getRawArtifactUrl(selectedTile.thumbnail_uri)}
                alt={selectedTile.filename}
                className="max-h-[420px] w-full rounded-xl border border-slate-800 object-contain"
              />
            )}
            {selectedTile.badge_map && (
              <div className="flex flex-wrap gap-2 font-mono text-xs">
                {Object.entries(selectedTile.badge_map).map(([cls, cnt]) => (
                  <span key={cls} className="rounded-lg bg-slate-800 px-2.5 py-1 text-violet-300">
                    {cls}: {cnt}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
