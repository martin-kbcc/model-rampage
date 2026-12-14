"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import { Box, Compass, Download, Eye, Layers, RotateCcw, Ruler } from "lucide-react";
import { Geometry3DCanvasPayload, getCsvDownloadUrl, getRawArtifactUrl } from "@/lib/api";

interface PinSample {
  px: number;
  py: number;
  xyz: [number, number, number];
  normal: [number, number, number] | null;
}

export function Geometry3DViewer({
  payload,
  outputUri,
}: {
  payload: Geometry3DCanvasPayload;
  outputUri?: string | null;
}) {
  const [layerMode, setLayerMode] = useState<"depth" | "normal" | "rgb">("depth");
  const [overlayOpacity, setOverlayOpacity] = useState<number>(68);
  const [pins, setPins] = useState<PinSample[]>([]);
  const [hoverSample, setHoverSample] = useState<PinSample | null>(null);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<HTMLDivElement | null>(null);

  // Initialize pins from server-computed measure_pairs if provided, else default to foreground crate span
  useEffect(() => {
    if (payload.measurements && payload.measurements.length > 0) {
      const m0 = payload.measurements[0];
      setPins([
        {
          px: m0.point_a.pixel[0],
          py: m0.point_a.pixel[1],
          xyz: m0.point_a.xyz_m,
          normal: m0.point_a.normal.length === 3 ? (m0.point_a.normal as [number, number, number]) : null,
        },
        {
          px: m0.point_b.pixel[0],
          py: m0.point_b.pixel[1],
          xyz: m0.point_b.xyz_m,
          normal: m0.point_b.normal.length === 3 ? (m0.point_b.normal as [number, number, number]) : null,
        },
      ]);
    } else {
      setPins([]);
    }
  }, [payload.source_image_uri]);

  const sampleGridAtPixel = (imgX: number, imgY: number): PinSample | null => {
    const gh = payload.points_grid?.length || 0;
    const gw = payload.points_grid?.[0]?.length || 0;
    if (!gh || !gw) return null;

    const gx = Math.max(0, Math.min(gw - 1, Math.round((imgX / Math.max(1, payload.image_width - 1)) * (gw - 1))));
    const gy = Math.max(0, Math.min(gh - 1, Math.round((imgY / Math.max(1, payload.image_height - 1)) * (gh - 1))));
    const xyz = payload.points_grid[gy]?.[gx];
    if (!xyz) return null;
    const nrm = payload.normals_grid?.[gy]?.[gx] ?? null;
    return {
      px: Math.round(imgX),
      py: Math.round(imgY),
      xyz,
      normal: nrm,
    };
  };

  const clientEventToImagePixel = (e: React.MouseEvent): [number, number] | null => {
    const el = stageRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const v = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return [u * (payload.image_width - 1), v * (payload.image_height - 1)];
  };

  const handleStageClick = (e: React.MouseEvent) => {
    const coords = clientEventToImagePixel(e);
    if (!coords) return;
    const sample = sampleGridAtPixel(coords[0], coords[1]);
    if (!sample) return;

    setPins((prev) => {
      if (prev.length >= 2) return [sample];
      return [...prev, sample];
    });
  };

  const handleStageMove = (e: React.MouseEvent) => {
    const coords = clientEventToImagePixel(e);
    if (!coords) return;
    setHoverSample(sampleGridAtPixel(coords[0], coords[1]));
  };

  const liveTape = useMemo(() => {
    if (pins.length < 2) return null;
    const [a, b] = pins;
    const dx = b.xyz[0] - a.xyz[0];
    const dy = b.xyz[1] - a.xyz[1];
    const dz = b.xyz[2] - a.xyz[2];
    const dist3d = Math.hypot(dx, dy, dz);

    let angleDeg: number | null = null;
    if (a.normal && b.normal) {
      const naMag = Math.hypot(a.normal[0], a.normal[1], a.normal[2]);
      const nbMag = Math.hypot(b.normal[0], b.normal[1], b.normal[2]);
      if (naMag > 1e-5 && nbMag > 1e-5) {
        const dot =
          (a.normal[0] * b.normal[0] + a.normal[1] * b.normal[1] + a.normal[2] * b.normal[2]) /
          (naMag * nbMag);
        angleDeg = (Math.acos(Math.max(-1, Math.min(1, dot))) * 180) / Math.PI;
      }
    }
    return { dist3d, dx, dy, dz, angleDeg };
  }, [pins]);

  useEffect(() => {
    if (!chartRef.current || !payload.depth_histogram?.length) return;
    const instance = echarts.init(chartRef.current);

    instance.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
        formatter: (params: any) => {
          const item = Array.isArray(params) ? params[0] : params;
          const b = payload.depth_histogram[item.dataIndex];
          if (!b) return "";
          return `Depth ${b.bin_start_m.toFixed(2)}m – ${b.bin_end_m.toFixed(2)}m: <b>${b.pct_pixels}%</b> of scene`;
        },
      },
      grid: { left: 42, right: 12, top: 14, bottom: 26 },
      xAxis: {
        type: "category",
        data: payload.depth_histogram.map((b) => `${b.bin_start_m.toFixed(1)}m`),
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value}%" },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          type: "bar",
          data: payload.depth_histogram.map((b) => b.pct_pixels),
          itemStyle: {
            color: "#06b6d4",
            borderRadius: [3, 3, 0, 0],
          },
        },
      ],
    });

    const obs = new ResizeObserver(() => instance.resize());
    obs.observe(chartRef.current);
    return () => {
      obs.disconnect();
      instance.dispose();
    };
  }, [payload.depth_histogram]);

  const sourceUrl = getRawArtifactUrl(payload.source_image_uri);
  const depthUrl = getRawArtifactUrl(payload.depth_png_uri);
  const normalUrl = getRawArtifactUrl(payload.normal_png_uri);
  const csvUri = outputUri || payload.points_parquet_uri;
  const orient = payload.orientation_breakdown || {};

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-cyan-400">
            <Box className="h-4 w-4" />
            Single-Photo Metric 3D Point Cloud, Surface Normals &amp; Laser Tape Measure
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-slate-100">{payload.model_used}</h2>
            <span className="rounded-full bg-cyan-500/20 px-2.5 py-0.5 font-mono text-xs font-semibold text-cyan-200 ring-1 ring-cyan-500/50">
              FoV {payload.fov_x_deg.toFixed(1)}° × {payload.fov_y_deg.toFixed(1)}°
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <a
            href={layerMode === "normal" ? normalUrl : depthUrl}
            download={layerMode === "normal" ? "moge2_normals.png" : "moge2_metric_depth.png"}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-cyan-500"
          >
            <Download className="h-3.5 w-3.5" />
            {layerMode === "normal" ? "Normals PNG" : "Depth PNG"}
          </a>
          {csvUri && (
            <a
              href={getCsvDownloadUrl(csvUri)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              <Download className="h-3.5 w-3.5" />
              3D Cloud CSV
            </a>
          )}
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Metric Depth Range (Z)</div>
          <div className="mt-1 font-mono text-lg font-bold text-cyan-300">
            {payload.depth_min_m.toFixed(2)}m – {payload.depth_max_m.toFixed(2)}m
          </div>
          <div className="text-[11px] text-slate-500">
            Median depth: {payload.depth_median_m.toFixed(2)}m ({payload.valid_mask_pct}% valid)
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">3D Laser Tape Measure (A ↔ B)</div>
          <div className="mt-1 font-mono text-lg font-bold text-amber-300">
            {liveTape ? `${liveTape.dist3d.toFixed(3)} m` : pins.length === 1 ? "Click Point B..." : "Click 2 points"}
          </div>
          <div className="truncate font-mono text-[11px] text-slate-500">
            {liveTape
              ? `ΔX ${liveTape.dx.toFixed(2)}m · ΔY ${liveTape.dy.toFixed(2)}m · ΔZ ${liveTape.dz.toFixed(2)}m`
              : "Euclidean distance in camera-space meters"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">3D Dihedral Surface Angle</div>
          <div className="mt-1 font-mono text-lg font-bold text-emerald-400">
            {liveTape && liveTape.angleDeg !== null ? `${liveTape.angleDeg.toFixed(1)}°` : "—"}
          </div>
          <div className="text-[11px] text-slate-500">
            {liveTape && liveTape.angleDeg !== null
              ? liveTape.angleDeg > 75 && liveTape.angleDeg < 105
                ? "Orthogonal planes (~90°)"
                : liveTape.angleDeg < 15
                  ? "Coplanar surfaces (~0°)"
                  : "Oblique surface angle"
              : "arccos(n_A · n_B) between clicked normals"}
          </div>
        </div>
      </div>

      {/* Layer Switcher & Opacity Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/80 px-4 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          <Layers className="mr-1 h-4 w-4 text-cyan-400" />
          {[
            { id: "depth", label: "Metric Depth (Turbo)" },
            { id: "normal", label: "3D Surface Normals" },
            { id: "rgb", label: "Raw RGB Photo" },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setLayerMode(tab.id as "depth" | "normal" | "rgb")}
              className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                layerMode === tab.id
                  ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/60"
                  : "bg-slate-950 text-slate-400 hover:text-slate-200"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-3">
          {layerMode !== "rgb" && (
            <div className="flex items-center gap-2">
              <Eye className="h-3.5 w-3.5 text-cyan-400" />
              <span className="text-slate-300">Overlay:</span>
              <input
                type="range"
                min={0}
                max={100}
                value={overlayOpacity}
                onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                className="h-1.5 w-28 cursor-pointer accent-cyan-400"
              />
              <span className="w-9 font-mono text-cyan-300">{overlayOpacity}%</span>
            </div>
          )}

          <button
            type="button"
            onClick={() => setPins([])}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] text-slate-300 hover:border-amber-400 hover:text-amber-200"
          >
            <RotateCcw className="h-3 w-3" />
            Clear Tape
          </button>
        </div>
      </div>

      {/* Interactive Click-to-Measure 3D Inspection Stage */}
      <div className="flex flex-col items-center justify-center rounded-xl border border-slate-800 bg-slate-950/90 p-4">
        <div
          ref={stageRef}
          onClick={handleStageClick}
          onMouseMove={handleStageMove}
          onMouseLeave={() => setHoverSample(null)}
          title="Click any two points to measure 3D metric distance (meters) and surface normal angle (degrees)"
          className="relative inline-block cursor-crosshair overflow-hidden rounded-lg border border-slate-700 shadow-2xl"
        >
          <img
            src={sourceUrl}
            alt="3D scene source"
            className="block max-h-[360px] w-auto select-none object-contain"
          />
          {layerMode !== "rgb" && (
            <img
              src={layerMode === "depth" ? depthUrl : normalUrl}
              alt="MoGe-2 3D geometry layer"
              style={{ opacity: overlayOpacity / 100 }}
              className="pointer-events-none absolute inset-0 h-full w-full select-none object-contain transition-opacity duration-75"
            />
          )}

          <svg
            viewBox={`0 0 ${payload.image_width} ${payload.image_height}`}
            className="pointer-events-none absolute inset-0 h-full w-full"
          >
            {pins.length === 2 && liveTape && (
              <g>
                <line
                  x1={pins[0].px}
                  y1={pins[0].py}
                  x2={pins[1].px}
                  y2={pins[1].py}
                  stroke="#0f172a"
                  strokeWidth={5}
                  strokeLinecap="round"
                />
                <line
                  x1={pins[0].px}
                  y1={pins[0].py}
                  x2={pins[1].px}
                  y2={pins[1].py}
                  stroke="#fde047"
                  strokeWidth={2.5}
                  strokeDasharray="6 4"
                  strokeLinecap="round"
                />
                <rect
                  x={(pins[0].px + pins[1].px) / 2 - 58}
                  y={(pins[0].py + pins[1].py) / 2 - 13}
                  width={116}
                  height={22}
                  rx={5}
                  fill="#0f172a"
                  stroke="#fde047"
                  strokeWidth={1.5}
                />
                <text
                  x={(pins[0].px + pins[1].px) / 2}
                  y={(pins[0].py + pins[1].py) / 2 + 2}
                  textAnchor="middle"
                  fill="#fef08a"
                  fontSize="11"
                  fontFamily="monospace"
                  fontWeight="bold"
                >
                  {liveTape.dist3d.toFixed(2)}m
                  {liveTape.angleDeg !== null ? ` · ${liveTape.angleDeg.toFixed(0)}°` : ""}
                </text>
              </g>
            )}

            {pins.map((pin, idx) => (
              <g key={idx}>
                <circle
                  cx={pin.px}
                  cy={pin.py}
                  r={8}
                  fill={idx === 0 ? "#06b6d4" : "#f59e0b"}
                  stroke="#0f172a"
                  strokeWidth={2}
                />
                <text
                  x={pin.px}
                  y={pin.py + 3.5}
                  textAnchor="middle"
                  fill="#0f172a"
                  fontSize="10"
                  fontFamily="monospace"
                  fontWeight="bold"
                >
                  {idx === 0 ? "A" : "B"}
                </text>
              </g>
            ))}
          </svg>
        </div>

        <div className="mt-2 flex w-full items-center justify-between px-1 font-mono text-[11px] text-slate-400">
          <span className="inline-flex items-center gap-1.5">
            <Ruler className="h-3.5 w-3.5 text-amber-400" />
            Click any 2 surfaces on the image to measure 3D metric span &amp; plane angle
          </span>
          {hoverSample && (
            <span className="text-cyan-300">
              Cursor 3D: X={hoverSample.xyz[0].toFixed(2)}m, Y={hoverSample.xyz[1].toFixed(2)}m, Z=
              {hoverSample.xyz[2].toFixed(2)}m
            </span>
          )}
        </div>
      </div>

      {/* Bottom Split: ECharts Metric Depth Histogram + 3D Orientation & Pin Coordinates */}
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
          <div className="mb-1 text-xs font-medium text-slate-300">
            Metric Scene Depth Distribution (Meters from Camera)
          </div>
          <div ref={chartRef} className="h-36 w-full" />
        </div>

        <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/40 p-3 text-xs">
          <div>
            <div className="flex items-center gap-1.5 font-medium text-slate-300">
              <Compass className="h-3.5 w-3.5 text-emerald-400" />
              3D Surface Normal Orientation &amp; Pin Telemetry
            </div>
            {orient.horizontal_pct !== undefined && (
              <div className="mt-2.5 grid grid-cols-3 gap-2 text-center font-mono text-[11px]">
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2">
                  <div className="text-slate-400">Horizontal</div>
                  <div className="mt-0.5 text-sm font-bold text-emerald-400">
                    {orient.horizontal_pct}%
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2">
                  <div className="text-slate-400">Vertical</div>
                  <div className="mt-0.5 text-sm font-bold text-cyan-300">
                    {orient.vertical_pct}%
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2">
                  <div className="text-slate-400">Sloped</div>
                  <div className="mt-0.5 text-sm font-bold text-amber-300">
                    {orient.sloped_pct}%
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="mt-3 space-y-1 border-t border-slate-800 pt-2 font-mono text-[11px] text-slate-300">
            <div>
              Pin A:{" "}
              {pins[0]
                ? `px(${pins[0].px}, ${pins[0].py}) → (${pins[0].xyz.map((v) => v.toFixed(2)).join(", ")}) m`
                : "Not set (click image)"}
            </div>
            <div>
              Pin B:{" "}
              {pins[1]
                ? `px(${pins[1].px}, ${pins[1].py}) → (${pins[1].xyz.map((v) => v.toFixed(2)).join(", ")}) m`
                : "Not set (click second point)"}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
