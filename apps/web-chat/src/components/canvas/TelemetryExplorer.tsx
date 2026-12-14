"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import { Activity, AlertTriangle, CheckCircle2, Clock, Download, Radio, SlidersHorizontal } from "lucide-react";
import { TelemetryCanvasPayload, getCsvDownloadUrl } from "@/lib/api";

export function TelemetryExplorer({
  payload,
  outputUri,
}: {
  payload: TelemetryCanvasPayload;
  outputUri?: string | null;
}) {
  const defaultSensor =
    payload.primary_root_cause_sensor ||
    payload.sensor_tracks[0]?.sensor ||
    "";
  const [selectedSensor, setSelectedSensor] = useState<string>(defaultSensor);
  const [liveProbCutoff, setLiveProbCutoff] = useState<number>(payload.prob_threshold ?? 0.999);

  const waveChartRef = useRef<HTMLDivElement | null>(null);
  const probChartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setSelectedSensor(
      payload.primary_root_cause_sensor || payload.sensor_tracks[0]?.sensor || "",
    );
    setLiveProbCutoff(payload.prob_threshold ?? 0.999);
  }, [payload.anomalies_parquet_uri, payload.primary_root_cause_sensor, payload.prob_threshold]);

  const activeTrack = useMemo(
    () =>
      payload.sensor_tracks.find((t) => t.sensor === selectedSensor) ||
      payload.sensor_tracks[0] ||
      null,
    [payload.sensor_tracks, selectedSensor],
  );

  // Dynamically recompute root-cause onset ranking whenever user adjusts liveProbCutoff!
  const liveRanking = useMemo(() => {
    const items: {
      sensor: string;
      onsetStep: number;
      onsetTs: string;
      peakProb: number;
      peakSurprise: number;
      obsAtPeak: number;
      expAtPeak: number;
    }[] = [];

    for (const tr of payload.sensor_tracks) {
      let firstIdx = -1;
      let peakIdx = 0;
      let peakSurp = -Infinity;
      for (let i = 0; i < tr.anomaly_prob.length; i++) {
        const p = tr.anomaly_prob[i];
        const s = tr.surprise_log10[i] ?? 0;
        if (firstIdx === -1 && p >= liveProbCutoff) firstIdx = i;
        if (s > peakSurp) {
          peakSurp = s;
          peakIdx = i;
        }
      }
      if (firstIdx !== -1) {
        items.push({
          sensor: tr.sensor,
          onsetStep: payload.step_indices[firstIdx] ?? firstIdx,
          onsetTs: payload.timestamps[firstIdx] ?? `step_${firstIdx}`,
          peakProb: tr.anomaly_prob[peakIdx] ?? tr.peak_anomaly_prob,
          peakSurprise: peakSurp,
          obsAtPeak: tr.observed[peakIdx] ?? 0,
          expAtPeak: tr.toto_p50[peakIdx] ?? 0,
        });
      }
    }

    items.sort((a, b) => a.onsetStep - b.onsetStep || b.peakSurprise - a.peakSurprise);
    const maxOnset = items.reduce((m, it) => Math.max(m, it.onsetStep), 0);
    return items.map((it, i) => ({
      ...it,
      rank: i + 1,
      leadSteps: maxOnset - it.onsetStep,
    }));
  }, [payload.sensor_tracks, payload.step_indices, payload.timestamps, liveProbCutoff]);

  useEffect(() => {
    if (!waveChartRef.current || !probChartRef.current || !activeTrack) return;
    const waveChart = echarts.init(waveChartRef.current);
    const probChart = echarts.init(probChartRef.current);

    const histLen = payload.timestamps.length;
    const futLen = payload.future_timestamps.length;
    const allLabels = [...payload.timestamps, ...payload.future_timestamps].map((ts) =>
      ts.includes("T") ? ts.split("T")[1].slice(0, 5) : ts,
    );

    const padNulls = new Array(futLen).fill(null);
    const histNulls = new Array(Math.max(0, histLen - 1)).fill(null);

    const obsSeries = [...activeTrack.observed, ...padNulls];
    const totoP50Series = [...activeTrack.toto_p50, ...activeTrack.future_p50];
    const totoLowSeries = [...activeTrack.toto_p05, ...activeTrack.future_p05];
    const totoBandSpan = [
      ...activeTrack.toto_p95.map((hi, i) => Math.max(0, Number((hi - activeTrack.toto_p05[i]).toFixed(4)))),
      ...activeTrack.future_p95.map((hi, i) => Math.max(0, Number((hi - activeTrack.future_p05[i]).toFixed(4)))),
    ];
    const futHighlight =
      futLen > 0 && histLen > 0
        ? [...histNulls, activeTrack.observed[histLen - 1], ...activeTrack.future_p50]
        : [];

    waveChart.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
      },
      legend: {
        top: 0,
        textStyle: { color: "#cbd5e1", fontSize: 11 },
        data: ["Observed", "Datadog Toto P50", "Toto Future Forecast"],
      },
      grid: { left: 54, right: 18, top: 30, bottom: 24 },
      xAxis: {
        type: "category",
        data: allLabels,
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        scale: true,
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          name: "Toto P05 Base",
          type: "line",
          stack: "toto_band",
          symbol: "none",
          lineStyle: { opacity: 0 },
          tooltip: { show: false },
          data: totoLowSeries,
        },
        {
          name: "Toto P05-P95 Credible Band",
          type: "line",
          stack: "toto_band",
          symbol: "none",
          lineStyle: { opacity: 0 },
          areaStyle: { color: "rgba(56, 189, 248, 0.18)" },
          tooltip: { show: false },
          data: totoBandSpan,
        },
        {
          name: "Datadog Toto P50",
          type: "line",
          symbol: "none",
          lineStyle: { width: 1.6, color: "#38bdf8", type: "dashed" },
          data: totoP50Series,
        },
        {
          name: "Observed",
          type: "line",
          symbol: "none",
          lineStyle: { width: 2.2, color: "#f8fafc" },
          data: obsSeries,
        },
        ...(futHighlight.length
          ? [
              {
                name: "Toto Future Forecast",
                type: "line",
                symbol: "none",
                lineStyle: { width: 2.4, color: "#10b981" },
                data: futHighlight,
              },
            ]
          : []),
      ],
    });

    const cutoffPct = Number((liveProbCutoff * 100).toFixed(2));
    probChart.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
        formatter: (params: any) => {
          const item = Array.isArray(params) ? params[0] : params;
          const idx = item.dataIndex;
          const p = (activeTrack.anomaly_prob[idx] ?? 0) * 100;
          const s = activeTrack.surprise_log10[idx] ?? 0;
          return `${item.name}<br/>Anomaly Prob: <b>${p.toFixed(4)}%</b><br/>Tail Rarity (-log10 p): <b>${s.toFixed(2)}</b>`;
        },
      },
      grid: { left: 54, right: 18, top: 12, bottom: 24 },
      xAxis: {
        type: "category",
        data: allLabels.slice(0, histLen),
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 100,
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value}%" },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          name: "Anomaly Probability (%)",
          type: "bar",
          data: activeTrack.anomaly_prob.map((p) => ({
            value: Number((p * 100).toFixed(4)),
            itemStyle: {
              color: p >= liveProbCutoff ? "#f43f5e" : "#334155",
            },
          })),
          markLine: {
            silent: true,
            symbol: "none",
            lineStyle: { color: "#fbbf24", type: "dashed", width: 1.4 },
            data: [{ yAxis: cutoffPct }],
          },
        },
      ],
    });

    const obs = new ResizeObserver(() => {
      waveChart.resize();
      probChart.resize();
    });
    obs.observe(waveChartRef.current);
    return () => {
      obs.disconnect();
      waveChart.dispose();
      probChart.dispose();
    };
  }, [activeTrack, payload.timestamps, payload.future_timestamps, liveProbCutoff]);

  const csvUri = outputUri || payload.anomalies_parquet_uri;
  const rootSensor = liveRanking[0] || null;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-orange-400">
            <Radio className="h-4 w-4" />
            Pure Datadog Toto Multivariate Space-Time Telemetry &amp; Anomaly Probability
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-slate-100">{payload.model_used}</h2>
            {liveRanking.length > 0 ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/20 px-2.5 py-0.5 text-xs font-semibold text-rose-300 ring-1 ring-rose-500/50">
                <AlertTriangle className="h-3.5 w-3.5" />
                {liveRanking.length} / {payload.num_sensors} SENSORS BREACHED
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/20 px-2.5 py-0.5 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/50">
                <CheckCircle2 className="h-3.5 w-3.5" />
                ALL {payload.num_sensors} SENSORS NOMINAL
              </span>
            )}
          </div>
        </div>

        {csvUri && (
          <a
            href={getCsvDownloadUrl(csvUri)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-orange-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-orange-500"
          >
            <Download className="h-3.5 w-3.5" />
            Export Probabilities CSV
          </a>
        )}
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Upstream Root-Cause Sensor (#1 Onset)</div>
          <div className="mt-1 truncate font-mono text-base font-bold text-orange-300">
            {rootSensor ? rootSensor.sensor : "None at cutoff"}
          </div>
          <div className="text-[11px] text-slate-500">
            {rootSensor
              ? `Breached step ${rootSensor.onsetStep} (leads cascade by +${rootSensor.leadSteps} steps)`
              : "Lower probability cutoff to inspect minor deviations"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Matrix Footprint &amp; Horizon</div>
          <div className="mt-1 font-mono text-lg font-bold text-slate-100">
            {payload.num_sensors} × {payload.num_timesteps}
          </div>
          <div className="text-[11px] text-slate-500">
            +{payload.horizon} multi-sensor Student-T forecast steps
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Peak Pointwise Anomaly Probability</div>
          <div className="mt-1 font-mono text-lg font-bold text-rose-400">
            {(payload.peak_anomaly_prob * 100).toFixed(4)}%
          </div>
          <div className="text-[11px] text-slate-500">
            Tail rarity (-log10 p): {payload.peak_surprise_score.toFixed(2)}
          </div>
        </div>
      </div>

      {/* Live Anomaly Probability Cutoff Slider + Sensor Pills */}
      <div className="flex flex-col gap-2.5 rounded-xl border border-slate-800 bg-slate-900/80 px-4 py-3 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex min-w-[260px] flex-1 items-center gap-3">
            <SlidersHorizontal className="h-4 w-4 shrink-0 text-amber-400" />
            <span className="whitespace-nowrap font-medium text-slate-200">
              Anomaly Probability Cutoff:
            </span>
            <input
              type="range"
              min={0.90}
              max={0.9999}
              step={0.0005}
              value={liveProbCutoff}
              onChange={(e) => setLiveProbCutoff(Number(e.target.value))}
              className="h-1.5 w-full max-w-[200px] cursor-pointer accent-amber-400"
            />
            <span className="w-16 font-mono font-semibold text-amber-300">
              {(liveProbCutoff * 100).toFixed(2)}%
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            {[
              { label: "95.0%", val: 0.95 },
              { label: "99.0%", val: 0.99 },
              { label: "99.9% (Default)", val: 0.999 },
            ].map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => setLiveProbCutoff(p.val)}
                className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[10px] text-slate-300 hover:border-amber-400"
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 border-t border-slate-800/80 pt-2.5">
          {payload.sensor_tracks.map((tr) => {
            const breached = tr.peak_anomaly_prob >= liveProbCutoff;
            const active = tr.sensor === activeTrack?.sensor;
            return (
              <button
                key={tr.sensor}
                type="button"
                onClick={() => setSelectedSensor(tr.sensor)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-mono text-[11px] transition ${
                  active
                    ? "bg-orange-500/25 text-white ring-1 ring-orange-400"
                    : breached
                      ? "bg-rose-950/60 text-rose-200 ring-1 ring-rose-500/40 hover:bg-rose-900/50"
                      : "bg-slate-950 text-slate-400 hover:text-slate-200"
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    breached ? "bg-rose-400" : "bg-emerald-400"
                  }`}
                />
                {tr.sensor} ({(tr.peak_anomaly_prob * 100).toFixed(2)}%)
              </button>
            );
          })}
        </div>
      </div>

      {/* Synchronized Waveform + Pointwise Anomaly Probability Timeline */}
      <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
        <div className="mb-1 flex items-center justify-between px-1 text-xs">
          <span className="flex items-center gap-1.5 font-medium text-slate-200">
            <Activity className="h-3.5 w-3.5 text-sky-400" />
            Channel: <code className="text-orange-300">{activeTrack?.sensor}</code> — Observed vs. Datadog Toto Cross-Variate P05–P95
          </span>
          {activeTrack && (
            <span className="font-mono text-[11px] text-slate-400">
              Peak P(anomaly): {(activeTrack.peak_anomaly_prob * 100).toFixed(4)}% · Rarity: {activeTrack.peak_surprise.toFixed(2)}
            </span>
          )}
        </div>
        <div ref={waveChartRef} className="h-48 w-full" />
        <div className="mt-1 border-t border-slate-800/80 pt-1.5">
          <div className="px-1 text-[11px] text-slate-400">
            Pointwise Student-T Anomaly Probability Timeline (Rose &ge; {(liveProbCutoff * 100).toFixed(2)}%)
          </div>
          <div ref={probChartRef} className="h-24 w-full" />
        </div>
      </div>

      {/* Chronological Root-Cause Cascade Ledger */}
      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/40">
        <div className="flex items-center gap-1.5 border-b border-slate-800 px-3 py-2 text-xs font-medium text-slate-200">
          <Clock className="h-3.5 w-3.5 text-orange-400" />
          Chronological Root-Cause Onset Ledger (Ordered Earliest Breach → Downstream Symptoms)
        </div>
        <div className="max-h-44 overflow-auto">
          {liveRanking.length === 0 ? (
            <div className="p-4 text-xs text-slate-400">
              No sensors exceeded {(liveProbCutoff * 100).toFixed(2)}% anomaly probability.
            </div>
          ) : (
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="sticky top-0 bg-slate-900 text-[10px] uppercase text-slate-400">
                <tr>
                  <th className="px-3 py-1.5">Onset Rank</th>
                  <th className="px-3 py-1.5">Sensor</th>
                  <th className="px-3 py-1.5">First Breach</th>
                  <th className="px-3 py-1.5">Lead Time</th>
                  <th className="px-3 py-1.5">Obs vs Toto P50 (Peak)</th>
                  <th className="px-3 py-1.5">Peak P(Anomaly)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {liveRanking.map((r) => (
                  <tr
                    key={r.sensor}
                    onClick={() => setSelectedSensor(r.sensor)}
                    className={`cursor-pointer ${
                      r.sensor === activeTrack?.sensor ? "bg-orange-500/15" : "hover:bg-slate-800/50"
                    }`}
                  >
                    <td className="px-3 py-1.5 font-mono font-semibold text-orange-300">
                      #{r.rank} {r.rank === 1 ? "· ROOT CAUSE" : ""}
                    </td>
                    <td className="px-3 py-1.5 font-mono text-slate-100">{r.sensor}</td>
                    <td className="px-3 py-1.5 font-mono text-[11px]">
                      step {r.onsetStep} ({r.onsetTs.includes("T") ? r.onsetTs.split("T")[1].slice(0, 5) : r.onsetTs})
                    </td>
                    <td className="px-3 py-1.5 font-mono text-[11px] text-emerald-400">
                      +{r.leadSteps} steps
                    </td>
                    <td className="px-3 py-1.5 font-mono text-[11px]">
                      {r.obsAtPeak} vs {r.expAtPeak}
                    </td>
                    <td className="px-3 py-1.5 font-mono font-semibold text-rose-400">
                      {(r.peakProb * 100).toFixed(4)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}
