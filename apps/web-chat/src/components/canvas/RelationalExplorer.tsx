"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import { ArrowRight, Database, Download, GitBranch, Network, TrendingUp } from "lucide-react";
import { RelationalCanvasPayload, getCsvDownloadUrl } from "@/lib/api";

export function RelationalExplorer({
  payload,
  outputUri,
}: {
  payload: RelationalCanvasPayload;
  outputUri?: string | null;
}) {
  const [selectedTable, setSelectedTable] = useState<string | null>(null);
  const attrChartRef = useRef<HTMLDivElement | null>(null);
  const sigChartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setSelectedTable(null);
  }, [payload.predictions_parquet_uri]);

  const hopColumns = useMemo(() => {
    const byDepth = new Map<number, typeof payload.table_attributions>();
    for (const t of payload.table_attributions) {
      const d = Math.max(0, t.hop_depth);
      const list = byDepth.get(d) || [];
      list.push(t);
      byDepth.set(d, list);
    }
    const depths = Array.from(byDepth.keys()).sort((a, b) => b - a);
    return depths.map((d) => ({
      depth: d,
      tables: byDepth.get(d) || [],
    }));
  }, [payload.table_attributions]);

  useEffect(() => {
    if (!attrChartRef.current) return;
    const chart = echarts.init(attrChartRef.current);
    const items = [...payload.table_attributions].reverse();

    chart.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
      },
      grid: { left: 115, right: 24, top: 10, bottom: 22 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value}%" },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      yAxis: {
        type: "category",
        data: items.map((i) => `${i.table_name} (h${Math.max(0, i.hop_depth)})`),
        axisLabel: { color: "#e2e8f0", fontSize: 11 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      series: [
        {
          type: "bar",
          data: items.map((i) => ({
            value: i.attribution_share_pct,
            itemStyle: {
              color:
                i.hop_depth === 0
                  ? "#64748b"
                  : i.hop_depth === 1
                    ? "#38bdf8"
                    : "#ec4899",
              borderRadius: [0, 4, 4, 0],
            },
          })),
        },
      ],
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(attrChartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [payload.table_attributions]);

  useEffect(() => {
    if (!sigChartRef.current || !payload.top_signals?.length) return;
    const chart = echarts.init(sigChartRef.current);
    const items = [...payload.top_signals.slice(0, 7)].reverse();

    chart.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
      },
      grid: { left: 155, right: 18, top: 10, bottom: 22 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      yAxis: {
        type: "category",
        data: items.map((s) =>
          s.feature.length > 24 ? `${s.feature.slice(0, 11)}…${s.feature.slice(-11)}` : s.feature,
        ),
        axisLabel: { color: "#cbd5e1", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      series: [
        {
          type: "bar",
          data: items.map((s) => ({
            value: s.importance,
            itemStyle: {
              color: s.feature.includes("__tabicl_") ? "#10b981" : "#818cf8",
              borderRadius: [0, 4, 4, 0],
            },
          })),
        },
      ],
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(sigChartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [payload.top_signals]);

  const csvUri = outputUri || payload.predictions_parquet_uri;
  const cols = payload.preview_columns?.length
    ? payload.preview_columns
    : Object.keys(payload.preview_rows[0] || {});

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-pink-400">
            <Network className="h-4 w-4" />
            Zero-Join Multi-Table Foreign-Key Graph Prediction
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-slate-100">{payload.model_used}</h2>
            <span className="rounded-full bg-pink-500/20 px-2.5 py-0.5 font-mono text-xs font-semibold text-pink-200 ring-1 ring-pink-500/50">
              {payload.tables_count} TABLES · {payload.max_hop_depth}-HOP DAG
            </span>
          </div>
        </div>

        {csvUri && (
          <a
            href={getCsvDownloadUrl(csvUri)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-pink-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-pink-500"
          >
            <Download className="h-3.5 w-3.5" />
            Export Scored Entities CSV
          </a>
        )}
      </div>

      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">
            Multi-Table RelICL {payload.metric_name}
          </div>
          <div className="mt-1 font-mono text-lg font-bold text-emerald-400">
            {payload.relicl_score.toFixed(4)}
          </div>
          <div className="text-[11px] text-slate-500">
            Single-table TabICLv2 baseline: {payload.single_table_score.toFixed(4)}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Relational Graph Lift</div>
          <div className="mt-1 flex items-center gap-1.5 font-mono text-lg font-bold text-pink-400">
            <TrendingUp className="h-4 w-4" />
            {payload.relative_lift_pct >= 0 ? "+" : ""}
            {payload.relative_lift_pct.toFixed(1)}%
          </div>
          <div className="text-[11px] text-slate-500">
            Entity-grouped leak-free holdout backtest
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Relational Footprint &amp; Scoring</div>
          <div className="mt-1 font-mono text-lg font-bold text-slate-100">
            {payload.total_rows_across_tables.toLocaleString()} rows
          </div>
          <div className="text-[11px] text-slate-500">
            Scored {payload.scored_entities_count} {payload.target_table} entities
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="flex items-center gap-1.5 font-medium text-slate-200">
            <GitBranch className="h-3.5 w-3.5 text-pink-400" />
            Bottom-Up TabICLv2 Neural Message-Passing Topology (Leaf Tables → Root Target:{" "}
            <code className="text-emerald-300">
              {payload.target_table}.{payload.target_column}
            </code>
            )
          </span>
          <span className="font-mono text-[11px] text-slate-400">
            {payload.edges.length} foreign-key {payload.edges.length === 1 ? "join" : "joins"} discovered
          </span>
        </div>

        <div className="flex flex-wrap items-stretch justify-between gap-3">
          {hopColumns.map((col, cIdx) => (
            <React.Fragment key={col.depth}>
              <div className="flex min-w-[165px] flex-1 flex-col gap-2">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  {col.depth === 0 ? "Hop 0 · Target Entity" : `Hop ${col.depth} · Child Tables`}
                </div>
                {col.tables.map((tbl) => {
                  const isTarget = tbl.table_name === payload.target_table;
                  const active = selectedTable === tbl.table_name;
                  return (
                    <button
                      key={tbl.table_name}
                      type="button"
                      onClick={() =>
                        setSelectedTable((cur) => (cur === tbl.table_name ? null : tbl.table_name))
                      }
                      className={`rounded-xl border p-2.5 text-left transition ${
                        active
                          ? "border-pink-400 bg-pink-500/15"
                          : isTarget
                            ? "border-emerald-500/50 bg-emerald-950/25 hover:border-emerald-400"
                            : "border-slate-800 bg-slate-900/80 hover:border-slate-600"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="flex items-center gap-1.5 font-mono text-xs font-semibold text-slate-100">
                          <Database className="h-3.5 w-3.5 text-pink-400" />
                          {tbl.table_name}
                        </span>
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-pink-300">
                          {tbl.attribution_share_pct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-slate-400">
                        {tbl.row_count.toLocaleString()} rows × {tbl.column_count} cols
                      </div>
                    </button>
                  );
                })}
              </div>

              {cIdx < hopColumns.length - 1 && (
                <div className="hidden items-center justify-center px-1 text-pink-400/80 md:flex">
                  <ArrowRight className="h-5 w-5" />
                </div>
              )}
            </React.Fragment>
          ))}
        </div>

        {payload.edges.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-2 border-t border-slate-800/80 pt-2.5 font-mono text-[11px]">
            {payload.edges
              .filter((e) => !selectedTable || e.child_table === selectedTable || e.parent_table === selectedTable)
              .map((e, idx) => (
                <span
                  key={idx}
                  className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1 text-slate-300"
                >
                  <span className="text-pink-300">{e.child_table}</span>.{e.fk_column} →{" "}
                  <span className="text-emerald-300">{e.parent_table}</span>.{e.pk_column}{" "}
                  <span className="text-slate-500">({e.mean_fanout}× fanout)</span>
                </span>
              ))}
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
          <div className="mb-1 text-xs font-medium text-slate-300">
            Predictive Signal Attribution by Table (%)
          </div>
          <div ref={attrChartRef} className="h-36 w-full" />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
          <div className="mb-1 text-xs font-medium text-slate-300">
            Top Propagated TabICLv2 Neural Messages &amp; Features
          </div>
          <div ref={sigChartRef} className="h-36 w-full" />
        </div>
      </div>

      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/40">
        <div className="border-b border-slate-800 px-3 py-2 text-xs font-medium text-slate-200">
          Scored <code className="text-emerald-300">{payload.target_table}</code> Entities (
          {payload.scored_split_tag === "unlabeled_scoring_tail"
            ? "Unlabeled Tail Predictions"
            : "Out-of-Fold Holdout"}
          )
        </div>
        <div className="max-h-48 overflow-auto">
          <table className="w-full text-left text-xs text-slate-300">
            <thead className="sticky top-0 bg-slate-900 text-[10px] uppercase text-slate-400">
              <tr>
                {cols.map((c) => (
                  <th key={c} className="whitespace-nowrap px-3 py-1.5">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {payload.preview_rows.map((row, rIdx) => (
                <tr key={rIdx} className="hover:bg-slate-800/40">
                  {cols.map((c) => (
                    <td
                      key={c}
                      className={`whitespace-nowrap px-3 py-1.5 font-mono text-[11px] ${
                        c === "predicted_probability" || c === "predicted_label"
                          ? "font-semibold text-emerald-300"
                          : ""
                      }`}
                    >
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
