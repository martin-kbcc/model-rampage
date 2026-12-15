"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Activity, Cpu } from "lucide-react";
import {
  CanvasPayload,
  HardwareBracket,
  ServiceStatus,
  fetchCanvasPayload,
  fetchHealth,
} from "@/lib/api";
import { ConciergeThread } from "@/components/chat/ConciergeThread";
import { SpecialistCanvas } from "@/components/canvas/SpecialistCanvas";

export default function WorkspacePage() {
  const [bracket, setBracket] = useState<HardwareBracket>("gpu_pro_24gb");
  const [services, setServices] = useState<ServiceStatus[]>([]);
  const [canvasPayload, setCanvasPayload] = useState<CanvasPayload | null>(null);
  const [activeOutputUri, setActiveOutputUri] = useState<string | null>(null);
  const [canvasLoading, setCanvasLoading] = useState(false);

  useEffect(() => {
    fetchHealth().then(setServices);
    const timer = setInterval(() => fetchHealth().then(setServices), 15000);
    return () => clearInterval(timer);
  }, []);

  const handleOpenCanvas = useCallback(async (canvasUri: string, outputUri?: string | null) => {
    setCanvasLoading(true);
    setActiveOutputUri(outputUri || null);
    try {
      const data = await fetchCanvasPayload(canvasUri);
      setCanvasPayload(data);
    } catch (err) {
      console.error("Failed to fetch canvas payload:", err);
    } finally {
      setCanvasLoading(false);
    }
  }, []);

  const handleResetCanvas = useCallback(() => {
    setCanvasPayload(null);
    setActiveOutputUri(null);
  }, []);

  return (
    <div className="flex h-full flex-col bg-slate-950 text-slate-100">
      <header className="flex items-center justify-between border-b border-slate-800 bg-slate-950 px-5 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-600 font-bold text-white">
            MR
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-tight">Model Rampage</h1>
            <p className="text-[11px] text-slate-400">Zero-Shot Specialist Foundation Workbench · Specialist Fine-Tuning Engine</p>
          </div>
        </div>

        <div className="flex items-center gap-4">
          <div className="hidden items-center gap-2 md:flex">
            {services.map((s) => (
              <span
                key={s.service_id}
                className="inline-flex items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900 px-2.5 py-1 text-[11px]"
              >
                <Activity
                  className={`h-3 w-3 ${s.status === "online" ? "text-emerald-400" : "text-slate-500"}`}
                />
                {s.service_id}
              </span>
            ))}
          </div>

          <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1 text-xs">
            <Cpu className="h-3.5 w-3.5 text-emerald-400" />
            <select
              value={bracket}
              onChange={(e) => setBracket(e.target.value as HardwareBracket)}
              className="bg-transparent text-xs text-slate-200 focus:outline-none"
            >
              <option value="cpu">CPU Tier (Tiny Models)</option>
              <option value="gpu_entry_4gb">Entry GPU (4GB RTX 3050)</option>
              <option value="gpu_mid_12gb">Mid GPU (12GB)</option>
              <option value="gpu_pro_24gb"></option>
            </select>
          </div>
        </div>
      </header>

      <main className="grid flex-1 grid-cols-1 overflow-hidden lg:grid-cols-12">
        <section className="flex h-full flex-col overflow-hidden border-r border-slate-800 lg:col-span-5">
          <ConciergeThread
            hardwareBracket={bracket}
            onCanvasReady={handleOpenCanvas}
            onResetCanvas={handleResetCanvas}
          />
        </section>
        <section className="hidden h-full flex-col overflow-hidden bg-slate-950/60 lg:col-span-7 lg:flex">
          <SpecialistCanvas
            payload={canvasPayload}
            outputUri={activeOutputUri}
            loading={canvasLoading}
          />
        </section>
      </main>
    </div>
  );
}
