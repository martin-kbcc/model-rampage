"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import {
  AlertTriangle,
  Download,
  GitCompareArrows,
  PiggyBank,
  SlidersHorizontal,
  Sparkles,
  Target,
} from "lucide-react";
import {
  CausalUpliftCanvasPayload,
  getCsvDownloadUrl,
} from "@/lib/api";

function fmtUsd(v: number): string {
  const sign = v < 0 ? "-" : "";
  return `${sign}$${Math.abs(Number(v || 0)).toLocaleString(undefined, {
    minimumFractionDigits: 0,
    maximumFractionDigits: 0,
  })}`;
}

export function CausalUpliftCanvas({
  payload,
  outputUri,
}: {
  payload: CausalUpliftCanvasPayload;
  outputUri?: string | null;
}) {
  const [liveOfferCost, setLiveOfferCost] = useState<number>(
    payload.treatment_cost_per_unit ?? 25,
  );
  const [segmentFilter, setSegmentFilter] = useState<string>("ALL");

  const qiniChartRef = useRef<HTMLDivElement | null>(null);
  const segChartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setLiveOfferCost(payload.treatment_cost_per_unit ?? 25);
    setSegmentFilter("ALL");
  }, [payload.uplift_parquet_uri, payload.treatment_cost_per_unit]);

  const y0Cutoff = payload.y0_high_cutoff ?? 0.55;
  const backfireCutoff =
    payload.backfire_thresh ?? (payload.outcome_kind === "binary" ? -0.03 : -0.05);

  const liveCustomers = useMemo(() => {
    const valUnit = payload.value_per_outcome_unit || 250;
    return (payload.customers || []).map((c) => {
      const net = c.cate_uplift * valUnit - liveOfferCost;
      let seg = c.uplift_segment;
      let act = c.recommended_action;
      if (net > 0) {
        seg = "Persuadables (Target Now)";
        act = "Send Offer / Intervene";
      } else if (c.cate_uplift <= backfireCutoff) {
        seg = "Do-Not-Disturb (Backfire Risk)";
        act = "Do Not Contact (Negative Effect)";
      } else if (c.baseline_control_outcome >= y0Cutoff) {
        seg = "Sure Things (Save Budget)";
        act = "Hold Offer (Wins Naturally)";
      } else {
        seg = "Lost Causes (Skip Offer)";
        act = "Skip (Below Cost Break-Even)";
      }
      return { ...c, live_net_profit: Number(net.toFixed(2)), live_segment: seg, live_action: act };
    });
  }, [payload.customers, payload.value_per_outcome_unit, liveOfferCost, y0Cutoff, backfireCutoff]);

  const liveCounts = useMemo(() => {
    // At the exact initial offer cost, return the exact backend counts & profit figures (zero rounding drift!)
    if (Math.abs(liveOfferCost - (payload.treatment_cost_per_unit ?? 25)) < 1e-6) {
      return {
        persuadables: payload.persuadables_count,
        sureThings: payload.sure_things_count,
        lostCauses: payload.lost_causes_count,
        dnd: payload.do_not_disturb_count,
        optimalProfit: Math.round(payload.optimal_policy_net_gain),
        treatAllProfit: Math.round(payload.treat_all_net_gain),
        budgetSavedPct: payload.budget_saved_pct,
      };
    }

    // When dragging What-If Offer Cost slider, evaluate over unbiased sim_points (full cohort or uniform sample)
    const valUnit = payload.value_per_outcome_unit || 250;
    const pts: [number, number][] =
      Array.isArray(payload.sim_points) && payload.sim_points.length > 0
        ? payload.sim_points
        : (payload.customers || []).map((c) => [c.cate_uplift, c.baseline_control_outcome]);

    const scale = payload.rows_scored && pts.length ? payload.rows_scored / pts.length : 1;
    let p = 0,
      st = 0,
      lc = 0,
      dnd = 0,
      optProfit = 0,
      allProfit = 0;

    for (const [uVal, y0Val] of pts) {
      const net = uVal * valUnit - liveOfferCost;
      allProfit += net;
      if (net > 0) {
        p++;
        optProfit += net;
      } else if (uVal <= backfireCutoff) {
        dnd++;
      } else if (y0Val >= y0Cutoff) {
        st++;
      } else {
        lc++;
      }
    }

    return {
      persuadables: Math.round(p * scale),
      sureThings: Math.round(st * scale),
      lostCauses: Math.round(lc * scale),
      dnd: Math.round(dnd * scale),
      optimalProfit: Math.round(optProfit * scale),
      treatAllProfit: Math.round(allProfit * scale),
      budgetSavedPct: pts.length
        ? Number(((1 - p / pts.length) * 100).toFixed(1))
        : payload.budget_saved_pct,
    };
  }, [
    liveOfferCost,
    payload.treatment_cost_per_unit,
    payload.persuadables_count,
    payload.sure_things_count,
    payload.lost_causes_count,
    payload.do_not_disturb_count,
    payload.optimal_policy_net_gain,
    payload.treat_all_net_gain,
    payload.budget_saved_pct,
    payload.value_per_outcome_unit,
    payload.sim_points,
    payload.customers,
    payload.rows_scored,
    y0Cutoff,
    backfireCutoff,
  ]);

  const filteredCustomers = useMemo(() => {
    return liveCustomers.filter((c) => {
      if (segmentFilter === "ALL") return true;
      return c.live_segment.startsWith(segmentFilter);
    });
  }, [liveCustomers, segmentFilter]);

  // Chart 1: Cumulative Profit Targeting Curve (Qini / Policy Gain)
  useEffect(() => {
    if (!qiniChartRef.current || !payload.policy_curve?.length) return;
    const chart = echarts.init(qiniChartRef.current);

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
        data: ["Target Top Persuadables ($)", "Random Blanket Outreach ($)"],
      },
      grid: { left: 52, right: 16, top: 28, bottom: 24 },
      xAxis: {
        type: "category",
        data: payload.policy_curve.map((p) => `${p.targeted_pct}%`),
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
          name: "Target Top Persuadables ($)",
          type: "line",
          smooth: 0.25,
          lineStyle: { width: 3, color: "#10b981" },
          itemStyle: { color: "#10b981" },
          areaStyle: { color: "rgba(16, 185, 129, 0.16)" },
          data: payload.policy_curve.map((p) => p.causal_policy_profit),
        },
        {
          name: "Random Blanket Outreach ($)",
          type: "line",
          lineStyle: { width: 1.8, type: "dashed", color: "#64748b" },
          itemStyle: { color: "#64748b" },
          data: payload.policy_curve.map((p) => p.random_policy_profit),
        },
      ],
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(qiniChartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [payload.policy_curve]);

  // Chart 2: 4-Quadrant Customer Count Bar Chart
  useEffect(() => {
    if (!segChartRef.current) return;
    const chart = echarts.init(segChartRef.current);
    const quadData = [
      { name: "Persuadables", value: liveCounts.persuadables, color: "#10b981" },
      { name: "Sure Things", value: liveCounts.sureThings, color: "#38bdf8" },
      { name: "Lost Causes", value: liveCounts.lostCauses, color: "#94a3b8" },
      { name: "Do-Not-Disturb", value: liveCounts.dnd, color: "#f43f5e" },
    ];

    chart.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
      },
      grid: { left: 44, right: 16, top: 18, bottom: 26 },
      xAxis: {
        type: "category",
        data: quadData.map((d) => d.name),
        axisLabel: { color: "#cbd5e1", fontSize: 10 },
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
          barMaxWidth: 38,
          data: quadData.map((d) => ({
            value: d.value,
            itemStyle: { color: d.color, borderRadius: [5, 5, 0, 0] },
          })),
        },
      ],
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(segChartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [liveCounts]);

  const csvUri = outputUri || payload.uplift_parquet_uri;
  const isBin = payload.outcome_kind === "binary";
  const fmtEffect = (v: number) =>
    isBin ? `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}%` : `${v >= 0 ? "+" : ""}${v.toFixed(2)}`;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-fuchsia-400">
            <GitCompareArrows className="h-4 w-4" />
            Causal Uplift &amp; Promo ROI ({payload.treatment_column} → {payload.outcome_column})
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-white">{payload.model_used}</h2>
            <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/40">
              TRUE ATE {fmtEffect(payload.ate_estimate)} · {liveCounts.budgetSavedPct}% PROMO BUDGET SAVED
            </span>
          </div>
        </div>

        {csvUri && (
          <a
            href={getCsvDownloadUrl(csvUri)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-fuchsia-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-fuchsia-500"
          >
            <Download className="h-3.5 w-3.5" />
            Target Action Sheet CSV
          </a>
        )}
      </div>

      {/* Confounding Trap Alert Banner */}
      {payload.confounding_bias_detected && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-950/25 p-3.5 text-xs text-amber-100">
          <div className="flex items-center gap-2 font-bold text-amber-300">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            Historical Confounding Bias Corrected (Why Pivot Tables &amp; Chatbots Get This Backwards)
          </div>
          <p className="mt-1 text-slate-300">
            Raw spreadsheet average showed{" "}
            <strong className="font-mono text-rose-300">
              {fmtEffect(payload.naive_diff_in_means)}
            </strong>{" "}
            because offers were historically sent to struggling accounts. De-confounded causal adjustment revealed the true treatment lift is{" "}
            <strong className="font-mono text-emerald-300">
              {fmtEffect(payload.ate_estimate)}
            </strong>
            !
          </p>
        </div>
      )}

      {/* 3 KPI Summary Cards */}
      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-emerald-300">
            <Target className="h-3.5 w-3.5 text-emerald-400" />
            Persuadables (Target Now)
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-white">
            {liveCounts.persuadables} Accounts
          </div>
          <div className="text-[11px] text-emerald-300/80">
            Optimal Net Gain: <strong>{fmtUsd(liveCounts.optimalProfit)}</strong>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-cyan-300">
            <PiggyBank className="h-3.5 w-3.5 text-cyan-400" />
            Sure Things + Do-Not-Disturb
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-cyan-300">
            {liveCounts.sureThings} Sure · {liveCounts.dnd} Avoid
          </div>
          <div className="text-[11px] text-slate-400">
            Saves <strong>{liveCounts.budgetSavedPct}%</strong> of wasted promo spend
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Sparkles className="h-3.5 w-3.5 text-fuchsia-400" />
            Gain vs. Blanket &quot;Treat Everyone&quot;
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-emerald-400">
            +{fmtUsd(liveCounts.optimalProfit - liveCounts.treatAllProfit)}
          </div>
          <div className="text-[11px] text-slate-400">
            Blanket All: {fmtUsd(liveCounts.treatAllProfit)}
          </div>
        </div>
      </div>

      {/* Live Cost-per-Offer What-If Slider */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-2.5 text-xs">
        <div className="flex items-center gap-2 text-slate-200">
          <SlidersHorizontal className="h-4 w-4 text-fuchsia-400" />
          <span className="font-semibold">What-If Offer / Outreach Cost per Account:</span>
          <span className="text-slate-400">
            (Value per win: {fmtUsd(payload.value_per_outcome_unit)})
          </span>
        </div>
        <div className="flex items-center gap-2.5">
          <input
            type="range"
            min={0}
            max={Math.max(100, Math.round(payload.value_per_outcome_unit * 0.5))}
            step={1}
            value={liveOfferCost}
            onChange={(e) => setLiveOfferCost(Number(e.target.value))}
            className="h-1.5 w-36 cursor-pointer accent-fuchsia-400"
          />
          <span className="w-14 text-right font-mono font-bold text-fuchsia-300">
            ${liveOfferCost}
          </span>
        </div>
      </div>

      {/* Dual ECharts: Qini Cumulative Profit Policy Curve + 4-Quadrant Distribution */}
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/45 p-3.5">
          <div className="mb-1 text-xs font-semibold text-slate-200">
            Cumulative Net Profit by % of Cohort Targeted (Qini Policy Curve)
          </div>
          <div ref={qiniChartRef} className="h-40 w-full" />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/45 p-3.5">
          <div className="mb-1 text-xs font-semibold text-slate-200">
            4-Quadrant Causal Action Segmentation (Live @ ${liveOfferCost} Cost)
          </div>
          <div ref={segChartRef} className="h-40 w-full" />
        </div>
      </div>

      {/* Filterable Customer Action Ledger */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-slate-200">
            Individual Account Uplift &amp; Action Ledger ({filteredCustomers.length} shown)
          </span>
          <div className="flex flex-wrap gap-1.5 text-[11px]">
            {[
              { id: "ALL", label: "All Segments" },
              { id: "Persuadables", label: "Persuadables (Target)" },
              { id: "Sure Things", label: "Sure Things (Hold Offer)" },
              { id: "Do-Not-Disturb", label: "Do-Not-Disturb (Avoid)" },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setSegmentFilter(tab.id)}
                className={`rounded-lg px-2.5 py-1 font-medium ${
                  segmentFilter === tab.id
                    ? "bg-fuchsia-500/20 text-fuchsia-200 ring-1 ring-fuchsia-500/50"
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
                <th className="py-2 pr-3">Account</th>
                <th className="py-2 pr-3">Quadrant &amp; Action</th>
                <th className="py-2 pr-3 text-right">No-Offer Base</th>
                <th className="py-2 pr-3 text-right">Causal Lift (90% CI)</th>
                <th className="py-2 text-right">Net Profit Lift</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {filteredCustomers.slice(0, 60).map((c) => {
                const isTarget = c.live_segment.startsWith("Persuadables");
                const isAvoid = c.live_segment.startsWith("Do-Not-Disturb");
                const isSure = c.live_segment.startsWith("Sure Things");
                return (
                  <tr key={c.entity_id} className="hover:bg-slate-800/50">
                    <td className="py-2 pr-3 font-bold text-white">{c.entity_id}</td>
                    <td className="py-2 pr-3">
                      <span
                        className={`rounded px-2 py-0.5 text-[10px] font-semibold ${
                          isTarget
                            ? "bg-emerald-500/20 text-emerald-300"
                            : isAvoid
                              ? "bg-rose-500/20 text-rose-300"
                              : isSure
                                ? "bg-sky-500/20 text-sky-300"
                                : "bg-slate-800 text-slate-400"
                        }`}
                      >
                        {c.live_segment}
                      </span>
                    </td>
                    <td className="py-2 pr-3 text-right text-slate-300">
                      {isBin
                        ? `${(c.baseline_control_outcome * 100).toFixed(1)}%`
                        : c.baseline_control_outcome.toFixed(2)}
                    </td>
                    <td className="py-2 pr-3 text-right">
                      <span
                        className={
                          c.cate_uplift >= 0 ? "font-bold text-emerald-300" : "font-bold text-rose-300"
                        }
                      >
                        {fmtEffect(c.cate_uplift)}
                      </span>{" "}
                      <span className="text-[10px] text-slate-500">
                        [{fmtEffect(c.cate_ci_low)}..{fmtEffect(c.cate_ci_high)}]
                      </span>
                    </td>
                    <td
                      className={`py-2 text-right font-bold ${
                        c.live_net_profit > 0 ? "text-emerald-400" : "text-rose-400"
                      }`}
                    >
                      {c.live_net_profit > 0 ? "+" : ""}
                      {fmtUsd(c.live_net_profit)}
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
