"use client";

import React, { useEffect, useRef } from "react";
import * as echarts from "echarts";
import { Download, ShieldCheck, Table2 } from "lucide-react";
import { TabularCanvasPayload, getCsvDownloadUrl } from "@/lib/api";

export function TabularExplorer({
  payload,
  outputUri,
}: {
  payload: TabularCanvasPayload;
  outputUri?: string | null;
}) {
  const driverChartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!driverChartRef.current || payload.top_drivers.length === 0) return;
    const instance = echarts.init(driverChartRef.current);
    const drivers = [...payload.top_drivers].reverse();

    instance.setOption({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      grid: { left: 135, right: 24, top: 12, bottom: 24 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 11 },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      yAxis: {
        type: "category",
        data: drivers.map((d) => d.feature),
        axisLabel: { color: "#e2e8f0", fontSize: 11 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      series: [
        {
          type: "bar",
          data: drivers.map((d) => Number((d.importance * 100).toFixed(1))),
          barMaxWidth: 18,
          itemStyle: { color: "#38bdf8", borderRadius: [0, 4, 4, 0] },
        },
      ],
    });

    const obs = new ResizeObserver(() => instance.resize());
    obs.observe(driverChartRef.current);
    return () => {
      obs.disconnect();
      instance.dispose();
    };
  }, [payload.top_drivers]);

  const vm = payload.validation_metric;
  const cols = payload.preview_rows.length > 0 ? Object.keys(payload.preview_rows[0]) : [];

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-sky-400">
            <Table2 className="h-4 w-4" />
            Zero-Shot In-Context Tabular Prediction ({payload.problem_type})
          </div>
          <h2 className="mt-1 text-lg font-semibold text-slate-100">
            {payload.model_used} · Target: <span className="text-sky-400">{payload.target_column}</span>
          </h2>
        </div>

        {outputUri && (
          <a
            href={getCsvDownloadUrl(outputUri)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-500"
          >
            <Download className="h-3.5 w-3.5" />
            Export Full Scored CSV
          </a>
        )}
      </div>

      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Holdout {vm.metric_name}</div>
          <div className="mt-1 text-lg font-bold text-sky-400">{vm.specialist_score}</div>
          <div className="text-[11px] text-slate-500">
            vs {vm.baseline_name}: {vm.baseline_score}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Specialist Uplift</div>
          <div className="mt-1 text-lg font-bold text-slate-100">
            {vm.relative_improvement_pct >= 0 ? "+" : ""}
            {vm.relative_improvement_pct}%
          </div>
          <div className="text-[11px] text-slate-500">Zero training loops required</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1 text-[11px] text-amber-400">
            <ShieldCheck className="h-3.5 w-3.5" />
            Hygiene Guard Blocked
          </div>
          <div className="mt-1 text-lg font-bold text-slate-100">
            {payload.leakage_columns_dropped.length} cols
          </div>
          <div className="truncate text-[11px] text-slate-400" title={payload.leakage_columns_dropped.join(", ")}>
            {payload.leakage_columns_dropped.join(", ") || "Clean schema"}
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
        <div className="mb-1 text-xs font-medium text-slate-300">Permutation Feature Drivers (%)</div>
        <div ref={driverChartRef} className="h-44 w-full" />
      </div>

      <div className="flex-1 overflow-hidden rounded-xl border border-slate-800 bg-slate-900/40">
        <div className="border-b border-slate-800 px-3 py-2 text-xs font-medium text-slate-300">
          Top Priority Scored Rows (Preview)
        </div>
        <div className="max-h-64 overflow-auto">
          <table className="w-full text-left text-xs text-slate-300">
            <thead className="sticky top-0 bg-slate-900 text-[11px] uppercase text-slate-400">
              <tr>
                {cols.map((c) => (
                  <th key={c} className="px-3 py-2 font-medium">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {payload.preview_rows.slice(0, 25).map((row, idx) => (
                <tr key={idx} className="hover:bg-slate-800/40">
                  {cols.map((c) => (
                    <td key={c} className="whitespace-nowrap px-3 py-1.5 font-mono text-[11px]">
                      {row[c] === null || row[c] === undefined ? "—" : String(row[c])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
