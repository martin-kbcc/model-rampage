"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import {
  AlertTriangle,
  ArrowLeftRight,
  Clock,
  Download,
  Play,
  SlidersHorizontal,
  Video,
} from "lucide-react";
import {
  VideoTrackingCanvasPayload,
  getCsvDownloadUrl,
  getRawArtifactUrl,
} from "@/lib/api";

export function VideoTrackingViewer({
  payload,
  outputUri,
}: {
  payload: VideoTrackingCanvasPayload;
  outputUri?: string | null;
}) {
  const [liveDwellCutoff, setLiveDwellCutoff] = useState<number>(payload.dwell_alert_s ?? 2.2);
  const [onlyAlertsOrCrossed, setOnlyAlertsOrCrossed] = useState<"ALL" | "CROSSED" | "STALLED">("ALL");
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const chartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setLiveDwellCutoff(payload.dwell_alert_s ?? 2.2);
    setOnlyAlertsOrCrossed("ALL");
  }, [payload.annotated_video_uri, payload.dwell_alert_s]);

  const seekVideoTo = (timeS: number) => {
    const el = videoRef.current;
    if (!el) return;
    el.currentTime = Math.max(0, timeS);
    el.play().catch(() => {});
  };

  const liveStalledTracks = useMemo(
    () => (payload.tracks || []).filter((t) => t.zone_dwell_s >= liveDwellCutoff),
    [payload.tracks, liveDwellCutoff],
  );

  const visibleTracks = useMemo(() => {
    return (payload.tracks || []).filter((t) => {
      if (onlyAlertsOrCrossed === "CROSSED") return t.crossed_line;
      if (onlyAlertsOrCrossed === "STALLED") return t.zone_dwell_s >= liveDwellCutoff;
      return true;
    });
  }, [payload.tracks, onlyAlertsOrCrossed, liveDwellCutoff]);

  useEffect(() => {
    if (!chartRef.current || !payload.occupancy_timeline?.length) return;
    const chart = echarts.init(chartRef.current);

    chart.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
      },
      legend: {
        top: 0,
        textStyle: { color: "#cbd5e1", fontSize: 10 },
        data: ["Cumulative Gate Crossings", "Dwell Zone Occupancy", "Active Objects in Frame"],
      },
      grid: { left: 38, right: 16, top: 28, bottom: 24 },
      xAxis: {
        type: "category",
        data: payload.occupancy_timeline.map((p) => `${p.time_s.toFixed(1)}s`),
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        minInterval: 1,
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          name: "Cumulative Gate Crossings",
          type: "line",
          smooth: 0.2,
          lineStyle: { width: 2.5, color: "#facc15" },
          itemStyle: { color: "#facc15" },
          areaStyle: { color: "rgba(250, 204, 21, 0.14)" },
          data: payload.occupancy_timeline.map((p) => p.cumulative_crossings),
        },
        {
          name: "Dwell Zone Occupancy",
          type: "bar",
          barMaxWidth: 14,
          itemStyle: { color: "rgba(56, 189, 248, 0.55)", borderRadius: [3, 3, 0, 0] },
          data: payload.occupancy_timeline.map((p) => p.zone_occupancy),
        },
        {
          name: "Active Objects in Frame",
          type: "line",
          lineStyle: { width: 1.5, type: "dashed", color: "#10b981" },
          itemStyle: { color: "#10b981" },
          data: payload.occupancy_timeline.map((p) => p.active_objects),
        },
      ],
    });

    chart.on("click", (params: any) => {
      const pt = payload.occupancy_timeline[params?.dataIndex ?? 0];
      if (pt) seekVideoTo(pt.time_s);
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(chartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [payload.occupancy_timeline]);

  const videoUrl = getRawArtifactUrl(payload.annotated_video_uri);
  const csvUri = outputUri || payload.tracks_parquet_uri;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-400">
            <Video className="h-4 w-4" />
            Multi-Frame Object Tracking, Throughput &amp; Dwell ({payload.frame_width}×
            {payload.frame_height} · {payload.duration_s}s @ {payload.fps} FPS)
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-white">{payload.model_used}</h2>
            <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/40">
              {payload.unique_tracks_total} UNIQUE IDs · {payload.line_crossings_total} GATE CROSSINGS
            </span>
          </div>
        </div>

        {csvUri && (
          <a
            href={getCsvDownloadUrl(csvUri)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-500"
          >
            <Download className="h-3.5 w-3.5" />
            Track Ledger CSV
          </a>
        )}
      </div>

      {/* Annotated HTML5 MP4 Player */}
      <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-950 p-2">
        <video
          ref={videoRef}
          controls
          loop
          playsInline
          src={videoUrl}
          poster={payload.keyframe_png_uri ? getRawArtifactUrl(payload.keyframe_png_uri) : undefined}
          className="max-h-[340px] w-full rounded-xl bg-black object-contain"
        />
      </div>

      {/* 3 KPI Summary Cards */}
      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Unique Tracked Objects (No Double-Count)</div>
          <div className="mt-1 font-mono text-lg font-bold text-emerald-400">
            {payload.unique_tracks_total} Unique IDs
          </div>
          <div className="truncate text-[11px] text-slate-400">
            {Object.entries(payload.class_track_counts || {})
              .map(([k, v]) => `${k}: ${v}`)
              .join(" · ") || "0 detected"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <ArrowLeftRight className="h-3.5 w-3.5 text-yellow-400" />
            Virtual Gate Line Throughput
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-yellow-300">
            {payload.line_crossings_total} Crossed
          </div>
          <div className="truncate text-[11px] text-slate-400">
            {Object.entries(payload.line_crossings_by_direction || {})
              .map(([k, v]) => `${k.replaceAll("_", "→")}: ${v}`)
              .join(" · ") || "0 crossings"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <AlertTriangle className="h-3.5 w-3.5 text-rose-400" />
            Zone Dwell / Bottleneck Alerts
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-rose-400">
            {liveStalledTracks.length} Alert(s) (Max {payload.max_zone_dwell_s}s)
          </div>
          <div className="text-[11px] text-slate-500">
            Cutoff ≥ {liveDwellCutoff.toFixed(1)}s inside dwell zone
          </div>
        </div>
      </div>

      {/* Throughput & Occupancy Timeline EChart */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/45 p-3.5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-semibold text-slate-200">
            Cumulative Throughput &amp; Dwell-Zone Queue Over Time (Click Chart to Seek Video)
          </span>
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-3.5 w-3.5 text-rose-400" />
            <span className="text-slate-400">Dwell Alert (s):</span>
            <input
              type="range"
              min={0.5}
              max={Math.max(5.0, payload.duration_s)}
              step={0.1}
              value={liveDwellCutoff}
              onChange={(e) => setLiveDwellCutoff(Number(e.target.value))}
              className="h-1.5 w-28 cursor-pointer accent-rose-400"
            />
            <span className="w-10 font-mono font-semibold text-rose-300">
              {liveDwellCutoff.toFixed(1)}s
            </span>
          </div>
        </div>
        <div ref={chartRef} className="h-40 w-full" />
      </div>

      {/* Interactive Unique Track Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-slate-200">
            Unique Object Trajectories (Click Any Track to Jump Video)
          </span>
          <div className="flex gap-1.5 text-[11px]">
            {[
              { id: "ALL", label: `All (${payload.tracks?.length || 0})` },
              { id: "CROSSED", label: `Gate Crossed (${payload.line_crossings_total})` },
              { id: "STALLED", label: `High Dwell (${liveStalledTracks.length})` },
            ].map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setOnlyAlertsOrCrossed(f.id as any)}
                className={`rounded-lg px-2.5 py-1 font-medium ${
                  onlyAlertsOrCrossed === f.id
                    ? "bg-amber-500/20 text-amber-200 ring-1 ring-amber-500/50"
                    : "bg-slate-950 text-slate-400 hover:text-slate-200"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs text-slate-300">
            <thead className="border-b border-slate-800 text-[10px] uppercase text-slate-500">
              <tr>
                <th className="py-2 pr-3">Track</th>
                <th className="py-2 pr-3">Class</th>
                <th className="py-2 pr-3">Window</th>
                <th className="py-2 pr-3">Gate Crossing</th>
                <th className="py-2 pr-3 text-right">Zone Dwell</th>
                <th className="py-2 text-right">Avg Speed</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {visibleTracks.map((tr) => {
                const stalled = tr.zone_dwell_s >= liveDwellCutoff;
                return (
                  <tr
                    key={tr.track_id}
                    onClick={() => seekVideoTo(tr.crossing_time_s ?? tr.first_seen_s)}
                    className="cursor-pointer hover:bg-slate-800/60"
                  >
                    <td className="py-2 pr-3 font-bold text-white">
                      <span className="inline-flex items-center gap-1">
                        <Play className="h-3 w-3 text-amber-400" />#{tr.track_id}
                      </span>
                    </td>
                    <td className="py-2 pr-3 text-emerald-300">{tr.label}</td>
                    <td className="py-2 pr-3 text-slate-400">
                      {tr.first_seen_s.toFixed(1)}s–{tr.last_seen_s.toFixed(1)}s
                    </td>
                    <td className="py-2 pr-3">
                      {tr.crossed_line ? (
                        <span className="rounded bg-yellow-500/15 px-2 py-0.5 text-[10px] font-semibold text-yellow-300">
                          {tr.crossing_direction.replaceAll("_", "→")} @{" "}
                          {tr.crossing_time_s?.toFixed(2)}s
                        </span>
                      ) : (
                        <span className="text-slate-500">Not crossed</span>
                      )}
                    </td>
                    <td className="py-2 pr-3 text-right">
                      <span
                        className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-semibold ${
                          stalled
                            ? "bg-rose-500/20 text-rose-300"
                            : "text-cyan-300"
                        }`}
                      >
                        <Clock className="h-3 w-3" />
                        {tr.zone_dwell_s.toFixed(2)}s
                      </span>
                    </td>
                    <td className="py-2 text-right text-slate-300">
                      {tr.avg_speed_px_s.toFixed(1)} px/s
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
