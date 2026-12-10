"use client";

import React from "react";
import { Cpu, Layers, Sparkles } from "lucide-react";
import { CanvasPayload } from "@/lib/api";
import { ForecastFanChart } from "./ForecastFanChart";
import { TabularExplorer } from "./TabularExplorer";

export function SpecialistCanvas({
  payload,
  outputUri,
  loading,
}: {
  payload: CanvasPayload | null;
  outputUri?: string | null;
  loading: boolean;
}) {
  if (loading) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-sm text-slate-400">
        Loading specialist artifact from RustFS...
      </div>
    );
  }

  if (!payload) {
    return (
      <div className="flex h-full flex-col items-center justify-center p-10 text-center">
        <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-slate-800 bg-slate-900 text-emerald-400">
          <Layers className="h-7 w-7" />
        </div>
        <h3 className="mt-4 text-base font-semibold text-slate-200">
          Specialist Visual Canvas
        </h3>
        <p className="mt-2 max-w-md text-xs leading-relaxed text-slate-400">
          Attach any CSV or Parquet file—or click one of the 1-click sample datasets in the chat—to
          run zero-shot foundation models (<span className="text-emerald-400">Chronos-3</span> &{" "}
          <span className="text-sky-400">TabICLv2</span>) on dedicated GPU microservices.
        </p>
        <div className="mt-6 grid max-w-md grid-cols-2 gap-3 text-left text-xs">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="flex items-center gap-1.5 font-medium text-emerald-400">
              <Sparkles className="h-3.5 w-3.5" /> Chronos-3 Forecasting
            </div>
            <p className="mt-1 text-[11px] text-slate-400">
              Probabilistic P10–P90 fan charts, rolling MASE backtests, and text-steered promo adjustments.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="flex items-center gap-1.5 font-medium text-sky-400">
              <Cpu className="h-3.5 w-3.5" /> TabICLv2 Tabular
            </div>
            <p className="mt-1 text-[11px] text-slate-400">
              In-context churn, risk & pricing prediction with automatic UUID and post-event leakage blocking.
            </p>
          </div>
        </div>
      </div>
    );
  }

  if (payload.chart_type === "forecast_fan") {
    return <ForecastFanChart payload={payload} outputUri={outputUri} />;
  }
  return <TabularExplorer payload={payload} outputUri={outputUri} />;
}
