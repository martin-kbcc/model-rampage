"use client";

import React, { useEffect, useRef, useState } from "react";
import * as echarts from "echarts";
import { Download, TrendingUp } from "lucide-react";
import { ForecastCanvasPayload, getCsvDownloadUrl } from "@/lib/api";

export function ForecastFanChart({
  payload,
  outputUri,
}: {
  payload: ForecastCanvasPayload;
  outputUri?: string | null;
}) {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const chartRef = useRef<HTMLDivElement | null>(null);
  const activeSeries = payload.series[selectedIdx] || payload.series[0];

  useEffect(() => {
    if (!chartRef.current || !activeSeries) return;
    const instance = echarts.init(chartRef.current);

    const histDates = activeSeries.history.map((h) => h.timestamp.slice(0, 10));
    const fcDates = activeSeries.forecast.map((f) => f.timestamp.slice(0, 10));
    const allDates = [...histDates, ...fcDates];

    const histVals: (number | null)[] = [
      ...activeSeries.history.map((h) => Number(h.value.toFixed(2))),
      ...fcDates.map(() => null),
    ];

    const lastHist = activeSeries.history[activeSeries.history.length - 1];
    const padNulls = histDates.slice(0, -1).map(() => null);

    const p10Base: (number | null)[] = [
      ...padNulls,
      lastHist ? Number(lastHist.value.toFixed(2)) : null,
      ...activeSeries.forecast.map((f) => Number(f.p10.toFixed(2))),
    ];
    const bandSpan: (number | null)[] = [
      ...padNulls,
      0,
      ...activeSeries.forecast.map((f) => Number(Math.max(0, f.p90 - f.p10).toFixed(2))),
    ];
    const p50Vals: (number | null)[] = [
      ...padNulls,
      lastHist ? Number(lastHist.value.toFixed(2)) : null,
      ...activeSeries.forecast.map((f) => Number(f.p50.toFixed(2))),
    ];

    instance.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 12 },
      },
      legend: {
        data: ["Historical Actuals", "Chronos-3 Median (P50)", "P10–P90 Confidence Band"],
        textStyle: { color: "#94a3b8" },
        top: 4,
      },
      grid: { left: 48, right: 24, top: 44, bottom: 56 },
      dataZoom: [{ type: "inside" }, { type: "slider", height: 18, bottom: 12 }],
      xAxis: {
        type: "category",
        data: allDates,
        axisLabel: { color: "#94a3b8", fontSize: 11 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 11 },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          name: "Historical Actuals",
          type: "line",
          data: histVals,
          showSymbol: false,
          lineStyle: { color: "#cbd5e1", width: 2 },
        },
        {
          name: "P10_floor",
          type: "line",
          data: p10Base,
          stack: "confidence",
          symbol: "none",
          lineStyle: { opacity: 0 },
          tooltip: { show: false },
        },
        {
          name: "P10–P90 Confidence Band",
          type: "line",
          data: bandSpan,
          stack: "confidence",
          symbol: "none",
          lineStyle: { opacity: 0 },
          areaStyle: { color: "rgba(16, 185, 129, 0.22)" },
        },
        {
          name: "Chronos-3 Median (P50)",
          type: "line",
          data: p50Vals,
          showSymbol: false,
          lineStyle: { color: "#10b981", width: 2.5 },
        },
      ],
    });

    const obs = new ResizeObserver(() => instance.resize());
    obs.observe(chartRef.current);
    return () => {
      obs.disconnect();
      instance.dispose();
    };
  }, [activeSeries]);

  const bt = payload.backtest;

  return (
    <div className="flex h-full flex-col gap-4 p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-emerald-400">
            <TrendingUp className="h-4 w-4" />
            Zero-Shot Probabilistic Forecast
          </div>
          <h2 className="mt-1 text-lg font-semibold text-slate-100">{payload.model_used}</h2>
        </div>

        <div className="flex items-center gap-2">
          {payload.series.length > 1 && (
            <select
              value={selectedIdx}
              onChange={(e) => setSelectedIdx(Number(e.target.value))}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
            >
              {payload.series.map((s, idx) => (
                <option key={s.series_id} value={idx}>
                  Series: {s.series_id}
                </option>
              ))}
            </select>
          )}
          {outputUri && (
            <a
              href={getCsvDownloadUrl(outputUri)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500"
            >
              <Download className="h-3.5 w-3.5" />
              Export CSV
            </a>
          )}
        </div>
      </div>

      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Rolling Backtest ({bt.metric_name})</div>
          <div className="mt-1 text-lg font-bold text-emerald-400">{bt.specialist_score}</div>
          <div className="text-[11px] text-slate-500">
            vs {bt.baseline_name}: {bt.baseline_score}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Error Reduction vs Baseline</div>
          <div className="mt-1 text-lg font-bold text-slate-100">
            {bt.relative_improvement_pct >= 0 ? "+" : ""}
            {bt.relative_improvement_pct}%
          </div>
          <div className="text-[11px] text-slate-500">Leak-free historical cutoff</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Horizon & Grid</div>
          <div className="mt-1 text-lg font-bold text-slate-100">
            {payload.horizon} steps ({payload.frequency})
          </div>
          <div className="text-[11px] text-slate-500">{payload.series.length} series scored</div>
        </div>
      </div>

      <div className="min-h-[360px] flex-1 rounded-xl border border-slate-800 bg-slate-900/40 p-3">
        <div ref={chartRef} className="h-full w-full min-h-[340px]" />
      </div>
    </div>
  );
}
