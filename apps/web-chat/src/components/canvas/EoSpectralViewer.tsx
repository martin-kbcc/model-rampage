"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import { Activity, Download, Eye, Globe, Layers, SlidersHorizontal } from "lucide-react";
import { EoSpectralCanvasPayload, getCsvDownloadUrl, getRawArtifactUrl } from "@/lib/api";

function turboRgb(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  const r = Math.round(
    255 *
      Math.max(
        0,
        Math.min(1, 0.13572 + x * (4.61539 + x * (-42.6603 + x * (132.131 + x * (-152.942 + x * 59.286))))),
      ),
  );
  const g = Math.round(
    255 *
      Math.max(
        0,
        Math.min(1, 0.0914 + x * (2.19418 + x * (4.84296 + x * (-14.185 + x * (4.27729 + x * 2.82956))))),
      ),
  );
  const b = Math.round(
    255 *
      Math.max(
        0,
        Math.min(1, 0.10667 + x * (12.6419 + x * (-60.582 + x * (110.362 + x * (-89.9031 + x * 27.3482))))),
      ),
  );
  return [r, g, b];
}

export function EoSpectralViewer({
  payload,
  outputUri,
}: {
  payload: EoSpectralCanvasPayload;
  outputUri?: string | null;
}) {
  const [baseComposite, setBaseComposite] = useState<"swir" | "rgb" | "counterfactual">("swir");
  const [liveCutoff, setLiveCutoff] = useState<number>(payload.divergence_threshold ?? 0.65);
  const [maskOpacity, setMaskOpacity] = useState<number>(62);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const signatureChartRef = useRef<HTMLDivElement | null>(null);
  const shiftChartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setLiveCutoff(payload.divergence_threshold ?? 0.65);
    setBaseComposite("swir");
  }, [payload.false_color_swir_png_uri, payload.divergence_threshold]);

  const maxSliderVal = useMemo(
    () => Math.max(1.6, Number((payload.peak_divergence_sigma * 0.98).toFixed(2))),
    [payload.peak_divergence_sigma],
  );

  const liveAreaStats = useMemo(() => {
    const grid = payload.divergence_grid;
    if (!grid || !grid.length || !grid[0]?.length) {
      return {
        pct: payload.changed_area_pct,
        ha: payload.changed_area_ha,
      };
    }
    const gh = grid.length;
    const gw = grid[0].length;
    let count = 0;
    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        if (grid[y][x] >= liveCutoff) count++;
      }
    }
    const ratio = count / (gh * gw);
    const totalHa =
      payload.total_scene_ha ||
      (payload.image_width * payload.image_height * payload.spatial_resolution_m ** 2) / 10000;
    return {
      pct: Number((ratio * 100).toFixed(2)),
      ha: Number((ratio * totalHa).toFixed(1)),
    };
  }, [
    payload.divergence_grid,
    payload.changed_area_pct,
    payload.changed_area_ha,
    payload.total_scene_ha,
    payload.image_width,
    payload.image_height,
    payload.spatial_resolution_m,
    liveCutoff,
  ]);

  useEffect(() => {
    const cvs = canvasRef.current;
    const grid = payload.divergence_grid;
    if (!cvs || !grid || !grid.length) return;

    const gh = grid.length;
    const gw = grid[0].length;
    const outSz = 256;
    cvs.width = outSz;
    cvs.height = outSz;
    const ctx = cvs.getContext("2d");
    if (!ctx) return;

    const imgData = ctx.createImageData(outSz, outSz);
    const data = imgData.data;
    const span = Math.max(payload.peak_divergence_sigma - liveCutoff, 0.05);

    for (let py = 0; py < outSz; py++) {
      const gy = (py / (outSz - 1)) * (gh - 1);
      const y0 = Math.floor(gy);
      const y1 = Math.min(gh - 1, y0 + 1);
      const wy = gy - y0;

      for (let px = 0; px < outSz; px++) {
        const gx = (px / (outSz - 1)) * (gw - 1);
        const x0 = Math.floor(gx);
        const x1 = Math.min(gw - 1, x0 + 1);
        const wx = gx - x0;

        const val =
          (1 - wy) * ((1 - wx) * grid[y0][x0] + wx * grid[y0][x1]) +
          wy * ((1 - wx) * grid[y1][x0] + wx * grid[y1][x1]);

        const off = (py * outSz + px) * 4;
        if (val < liveCutoff) {
          data[off + 3] = 0;
        } else {
          const ratio = Math.min(1, (val - liveCutoff) / span);
          const [r, g, b] = turboRgb(0.58 + 0.42 * ratio);
          data[off] = r;
          data[off + 1] = g;
          data[off + 2] = b;
          data[off + 3] = Math.round(255 * Math.min(1, 0.45 + 0.55 * ratio));
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [payload.divergence_grid, payload.peak_divergence_sigma, liveCutoff]);

  useEffect(() => {
    if (!signatureChartRef.current || !payload.band_shifts?.length) return;
    const chart = echarts.init(signatureChartRef.current);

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
        data: ["Observed Pass (16-bit)", "Prithvi Counterfactual"],
      },
      grid: { left: 48, right: 14, top: 28, bottom: 26 },
      xAxis: {
        type: "category",
        data: payload.band_shifts.map((b) => `${b.band_code}\n${b.wavelength_nm}nm`),
        axisLabel: { color: "#94a3b8", fontSize: 9, interval: 0 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          name: "Prithvi Counterfactual",
          type: "line",
          lineStyle: { width: 2, color: "#10b981", type: "dashed" },
          itemStyle: { color: "#10b981" },
          data: payload.band_shifts.map((b) => b.hotspot_predicted_refl),
        },
        {
          name: "Observed Pass (16-bit)",
          type: "line",
          lineStyle: { width: 2.5, color: "#f43f5e" },
          itemStyle: { color: "#f43f5e" },
          data: payload.band_shifts.map((b) => b.hotspot_observed_refl),
        },
      ],
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(signatureChartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [payload.band_shifts]);

  useEffect(() => {
    if (!shiftChartRef.current || !payload.band_shifts?.length) return;
    const chart = echarts.init(shiftChartRef.current);

    chart.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
      },
      grid: { left: 108, right: 18, top: 10, bottom: 24 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value}σ" },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      yAxis: {
        type: "category",
        data: payload.band_shifts.map((b) => b.band_name),
        axisLabel: { color: "#e2e8f0", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      series: [
        {
          type: "bar",
          data: payload.band_shifts.map((b) => ({
            value: b.mean_divergence_sigma,
            itemStyle: {
              color: b.wavelength_nm >= 800 ? "#f59e0b" : "#38bdf8",
              borderRadius: [0, 4, 4, 0],
            },
          })),
        },
      ],
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(shiftChartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [payload.band_shifts]);

  const activeImageUrl = getRawArtifactUrl(
    baseComposite === "swir"
      ? payload.false_color_swir_png_uri
      : baseComposite === "rgb"
        ? payload.true_color_png_uri
        : payload.counterfactual_rgb_png_uri,
  );
  const csvUri = outputUri || payload.patches_parquet_uri;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-lime-400">
            <Globe className="h-4 w-4" />
            16-Bit Multispectral Spatiotemporal Earth Observation ({payload.inference_mode})
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-slate-100">{payload.model_used}</h2>
            <span className="rounded-full bg-lime-500/20 px-2.5 py-0.5 font-mono text-xs font-semibold text-lime-200 ring-1 ring-lime-500/50">
              {payload.num_bands} HLS BANDS × {payload.num_timestamps} PASSES
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <a
            href={activeImageUrl}
            download={`prithvi_eo2_${baseComposite}.png`}
            className="inline-flex items-center gap-1.5 rounded-lg bg-lime-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-lime-500"
          >
            <Download className="h-3.5 w-3.5" />
            Composite PNG
          </a>
          {csvUri && (
            <a
              href={getCsvDownloadUrl(csvUri)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              <Download className="h-3.5 w-3.5" />
              Geospatial Patches CSV
            </a>
          )}
        </div>
      </div>

      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Disturbed / Changed Surface Area</div>
          <div className="mt-1 font-mono text-lg font-bold text-rose-400">
            {liveAreaStats.ha.toLocaleString()} ha
          </div>
          <div className="text-[11px] text-slate-500">
            {liveAreaStats.pct}% of tile ({payload.spatial_resolution_m}m HLS resolution)
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Dominant Infrared / Spectral Shift</div>
          <div className="mt-1 truncate font-mono text-base font-bold text-amber-300">
            {payload.dominant_divergent_band}
          </div>
          <div className="text-[11px] text-slate-500">
            Non-RGB SWIR/NIR reflectance anomaly
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Peak Prithvi MAE Divergence</div>
          <div className="mt-1 font-mono text-lg font-bold text-lime-300">
            {payload.peak_divergence_sigma.toFixed(3)}σ
          </div>
          <div className="text-[11px] text-slate-500">
            6-band standardized counterfactual residual
          </div>
        </div>
      </div>

      <div className="flex flex-col gap-2.5 rounded-xl border border-slate-800 bg-slate-900/80 px-4 py-3 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <Layers className="mr-1 h-4 w-4 text-lime-400" />
            {[
              { id: "swir", label: "SWIR/NIR False-Color (B12·B8A·B04)" },
              { id: "rgb", label: "True-Color RGB (B04·B03·B02)" },
              { id: "counterfactual", label: "Prithvi Counterfactual RGB" },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setBaseComposite(tab.id as "swir" | "rgb" | "counterfactual")}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                  baseComposite === tab.id
                    ? "bg-lime-500/20 text-lime-200 ring-1 ring-lime-400/60"
                    : "bg-slate-950 text-slate-400 hover:text-slate-200"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-2.5">
          <div className="flex min-w-[250px] flex-1 items-center gap-2.5">
            <SlidersHorizontal className="h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span className="whitespace-nowrap text-slate-200">Prithvi Divergence Cutoff:</span>
            <input
              type="range"
              min={0.15}
              max={maxSliderVal}
              step={0.02}
              value={liveCutoff}
              onChange={(e) => setLiveCutoff(Number(e.target.value))}
              className="h-1.5 w-full max-w-[180px] cursor-pointer accent-amber-400"
            />
            <span className="w-12 font-mono font-semibold text-amber-300">
              {liveCutoff.toFixed(2)}σ
            </span>
          </div>

          <div className="flex min-w-[220px] flex-1 items-center gap-2.5">
            <Eye className="h-3.5 w-3.5 shrink-0 text-rose-400" />
            <span className="whitespace-nowrap text-slate-200">Anomaly Mask Opacity:</span>
            <input
              type="range"
              min={0}
              max={100}
              value={maskOpacity}
              onChange={(e) => setMaskOpacity(Number(e.target.value))}
              className="h-1.5 w-full max-w-[160px] cursor-pointer accent-rose-500"
            />
            <span className="w-9 font-mono text-rose-300">{maskOpacity}%</span>
          </div>
        </div>
      </div>

      <div className="flex flex-col items-center justify-center rounded-xl border border-slate-800 bg-slate-950/90 p-4">
        <div className="relative inline-block overflow-hidden rounded-lg border border-slate-700 shadow-2xl">
          <img
            src={activeImageUrl}
            alt="HLS multispectral composite"
            className="block h-[320px] w-[320px] select-none object-contain"
          />
          <canvas
            ref={canvasRef}
            style={{ opacity: maskOpacity / 100 }}
            className="pointer-events-none absolute inset-0 h-full w-full select-none transition-opacity duration-75"
          />
        </div>
        <div className="mt-2 text-center text-[11px] text-slate-400">
          Toggle between <strong>True-Color RGB</strong> (where dark char blends into conifer canopy) and{" "}
          <strong>SWIR/NIR False-Color</strong> (2190nm / 865nm infrared) or lower Mask Opacity to inspect raw bands.
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
          <div className="mb-1 flex items-center gap-1.5 text-xs font-medium text-slate-300">
            <Activity className="h-3.5 w-3.5 text-rose-400" />
            16-Bit Spectral Signature (490nm Blue → 2190nm SWIR 2)
          </div>
          <div ref={signatureChartRef} className="h-40 w-full" />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
          <div className="mb-1 text-xs font-medium text-slate-300">
            Per-Band Prithvi Counterfactual Divergence (Amber = Infrared ≥ 865nm)
          </div>
          <div ref={shiftChartRef} className="h-40 w-full" />
        </div>
      </div>
    </div>
  );
}
