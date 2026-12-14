"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import {
  Award,
  CheckCircle2,
  Download,
  Gauge,
  Scale,
  TrendingUp,
} from "lucide-react";
import {
  PrescriptiveOptimizationCanvasPayload,
  getCsvDownloadUrl,
} from "@/lib/api";

function fmtMoney(v: number): string {
  return `$${Number(v || 0).toLocaleString(undefined, {
    minimumFractionDigits: 0,
    maximumFractionDigits: 0,
  })}`;
}

export function OptimizerCanvas({
  payload,
  outputUri,
}: {
  payload: PrescriptiveOptimizationCanvasPayload;
  outputUri?: string | null;
}) {
  const [statusFilter, setStatusFilter] = useState<string>("ALL");
  const frontierChartRef = useRef<HTMLDivElement | null>(null);
  const allocChartRef = useRef<HTMLDivElement | null>(null);

  const visibleDecisions = useMemo(() => {
    return (payload.decisions || []).filter((d) => {
      if (statusFilter === "ALL") return true;
      return d.allocation_status === statusFilter;
    });
  }, [payload.decisions, statusFilter]);

  // Chart 1: 8-Point Budget What-If Pareto Frontier
  useEffect(() => {
    if (!frontierChartRef.current || !payload.sensitivity_curve?.length) return;
    const chart = echarts.init(frontierChartRef.current);

    chart.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
      },
      grid: { left: 54, right: 16, top: 18, bottom: 26 },
      xAxis: {
        type: "category",
        data: payload.sensitivity_curve.map(
          (p) => `${p.budget_multiplier_pct}% ($${Math.round(p.budget_limit / 1000)}k)`,
        ),
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        axisLabel: {
          color: "#94a3b8",
          fontSize: 10,
          formatter: (val: number) => `$${Math.round(val / 1000)}k`,
        },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          name: "Optimal Net Profit",
          type: "line",
          smooth: 0.25,
          symbolSize: 8,
          lineStyle: { width: 3, color: "#10b981" },
          itemStyle: {
            color: (params: any) =>
              payload.sensitivity_curve[params.dataIndex]?.budget_multiplier_pct === 100
                ? "#facc15"
                : "#10b981",
          },
          areaStyle: { color: "rgba(16, 185, 129, 0.16)" },
          data: payload.sensitivity_curve.map((p) => p.optimal_objective),
        },
      ],
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(frontierChartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [payload.sensitivity_curve]);

  // Chart 2: Top 10 Funded Items (Allocated Spend vs Expected Net Profit)
  useEffect(() => {
    if (!allocChartRef.current || !payload.decisions?.length) return;
    const top10 = payload.decisions.slice(0, 10);
    const chart = echarts.init(allocChartRef.current);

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
        data: ["Expected Net Profit ($)", "Allocated Spend ($)"],
      },
      grid: { left: 52, right: 14, top: 26, bottom: 26 },
      xAxis: {
        type: "category",
        data: top10.map((d) => d.item_id),
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        axisLabel: {
          color: "#94a3b8",
          fontSize: 10,
          formatter: (v: number) => `$${(v / 1000).toFixed(1)}k`,
        },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          name: "Expected Net Profit ($)",
          type: "bar",
          itemStyle: { color: "#10b981", borderRadius: [3, 3, 0, 0] },
          data: top10.map((d) => d.expected_net_benefit),
        },
        {
          name: "Allocated Spend ($)",
          type: "bar",
          itemStyle: { color: "#38bdf8", borderRadius: [3, 3, 0, 0] },
          data: top10.map((d) => d.allocated_cost),
        },
      ],
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(allocChartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [payload.decisions]);

  const csvUri = outputUri || payload.plan_parquet_uri;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-400">
            <Scale className="h-4 w-4" />
            Prescriptive Operations Research &amp; Optimal Allocation Plan
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-white">{payload.model_used}</h2>
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/40">
              <CheckCircle2 className="h-3.5 w-3.5" />
              GLOBAL OPTIMUM · {payload.optimality_gap_pct.toFixed(2)}% GAP
            </span>
          </div>
        </div>

        {csvUri && (
          <a
            href={getCsvDownloadUrl(csvUri)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
          >
            <Download className="h-3.5 w-3.5" />
            Optimal Action Plan CSV
          </a>
        )}
      </div>

      {/* 3 KPI Summary Cards */}
      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Award className="h-3.5 w-3.5 text-emerald-400" />
            Optimal Total Net Profit
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-emerald-400">
            {fmtMoney(payload.optimal_objective_value)}
          </div>
          <div className="text-[11px] text-slate-400">
            vs. Rule-of-Thumb: {fmtMoney(payload.baseline_objective_value)}
          </div>
        </div>

        <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-emerald-300">
            <TrendingUp className="h-3.5 w-3.5 text-emerald-400" />
            Optimization Profit Lift
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-white">
            +{fmtMoney(payload.net_gain_vs_baseline)} (+
            {payload.improvement_vs_baseline_pct.toFixed(1)}%)
          </div>
          <div className="text-[11px] text-emerald-300/80">
            Same budget, zero extra capital required
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Gauge className="h-3.5 w-3.5 text-cyan-400" />
            Capital &amp; SKU Coverage
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-cyan-300">
            {fmtMoney(payload.total_budget_used)} / {fmtMoney(payload.total_budget_limit)}
          </div>
          <div className="text-[11px] text-slate-400">
            {payload.funded_items_count}/{payload.num_decision_items} funded (
            {payload.full_demand_items_count} at max demand)
          </div>
        </div>
      </div>

      {/* Hard Constraint Utilization & Marginal Shadow Value Bars */}
      {payload.constraints?.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3.5">
          <div className="mb-2.5 text-xs font-semibold text-slate-200">
            Hard Business Limits &amp; Marginal ROI of Relaxing Bottlenecks
          </div>
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {payload.constraints.map((c, idx) => (
              <div key={idx} className="rounded-lg border border-slate-800/90 bg-slate-950/75 p-2.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="truncate font-medium text-slate-200">{c.name}</span>
                  <span
                    className={`font-mono font-bold ${
                      c.is_binding ? "text-amber-300" : "text-slate-400"
                    }`}
                  >
                    {c.utilization_pct.toFixed(1)}% {c.is_binding ? "(BINDING)" : ""}
                  </span>
                </div>
                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    style={{ width: `${Math.min(100, c.utilization_pct)}%` }}
                    className={`h-full ${c.is_binding ? "bg-amber-400" : "bg-cyan-400"}`}
                  />
                </div>
                <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-400">
                  <span>
                    Used {c.used.toLocaleString()} / {c.limit.toLocaleString()}
                  </span>
                  {c.marginal_shadow_value > 0 && (
                    <span className="text-emerald-400">
                      +${c.marginal_shadow_value.toFixed(2)} profit / +1 unit
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Dual Charts: Budget Pareto Sensitivity Frontier + Top 10 Allocations */}
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/45 p-3.5">
          <div className="mb-1 text-xs font-semibold text-slate-200">
            What-If Budget Frontier (55% → 145% Budget vs. Optimal Profit)
          </div>
          <div ref={frontierChartRef} className="h-40 w-full" />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/45 p-3.5">
          <div className="mb-1 text-xs font-semibold text-slate-200">
            Top 10 Recommended Allocations (Profit vs. Spend)
          </div>
          <div ref={allocChartRef} className="h-40 w-full" />
        </div>
      </div>

      {/* Actionable Recommended Order / Allocation Schedule */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-slate-200">
            Recommended Exact Action Schedule ({visibleDecisions.length} items)
          </span>
          <div className="flex flex-wrap gap-1.5 text-[11px]">
            {[
              { id: "ALL", label: "All Items" },
              { id: "full_demand", label: "Full Demand" },
              { id: "partial_optimal", label: "Partial / Capped" },
              { id: "safety_floor_only", label: "Safety Floor Only" },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setStatusFilter(tab.id)}
                className={`rounded-lg px-2.5 py-1 font-medium ${
                  statusFilter === tab.id
                    ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/50"
                    : "bg-slate-950 text-slate-400 hover:text-slate-200"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs text-slate-300">
            <thead className="border-b border-slate-800 text-[10px] uppercase text-slate-500">
              <tr>
                <th className="py-2 pr-3">Item</th>
                <th className="py-2 pr-3">Category</th>
                <th className="py-2 pr-3 text-right">Bounds</th>
                <th className="py-2 pr-3 text-right">Recommended</th>
                <th className="py-2 pr-3 text-right">Spend</th>
                <th className="py-2 text-right">Net Profit</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {visibleDecisions.map((d) => (
                <tr key={d.item_id} className="hover:bg-slate-800/50">
                  <td className="py-2 pr-3">
                    <div className="font-bold text-white">{d.item_id}</div>
                    <div className="max-w-[170px] truncate font-sans text-[11px] text-slate-400">
                      {d.label}
                    </div>
                  </td>
                  <td className="py-2 pr-3 text-cyan-300">{d.category}</td>
                  <td className="py-2 pr-3 text-right text-slate-400">
                    {d.min_bound}..{d.max_bound}
                  </td>
                  <td className="py-2 pr-3 text-right font-bold text-emerald-300">
                    {d.recommended_units} ({d.fulfillment_pct.toFixed(0)}%)
                  </td>
                  <td className="py-2 pr-3 text-right text-slate-200">
                    {fmtMoney(d.allocated_cost)}
                  </td>
                  <td className="py-2 text-right font-bold text-emerald-400">
                    {fmtMoney(d.expected_net_benefit)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
