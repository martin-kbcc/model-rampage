"use client";

import React, { useCallback, useState } from "react";
import { CanvasPayload, HardwareBracket, fetchCanvasPayload } from "@/lib/api";
import { ConciergeThread } from "@/components/chat/ConciergeThread";
import { SpecialistCanvas } from "@/components/canvas/SpecialistCanvas";

export default function WorkspacePage() {
  const [bracket] = useState<HardwareBracket>("gpu_pro_24gb");
  const [canvasPayload, setCanvasPayload] = useState<CanvasPayload | null>(null);
  const [activeOutputUri, setActiveOutputUri] = useState<string | null>(null);
  const [canvasLoading, setCanvasLoading] = useState(false);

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
            <p className="text-[11px] text-slate-400">
              Zero-Shot Specialist Foundation Workbench · Specialist Fine-Tuning Engine
            </p>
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
