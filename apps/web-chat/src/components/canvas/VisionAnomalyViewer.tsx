"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import {
  AlertOctagon,
  CheckCircle2,
  Crosshair,
  Download,
  Eye,
  Layers,
  ScanEye,
  SlidersHorizontal,
} from "lucide-react";
import { DefectRegionItem, VisionCanvasPayload, getCsvDownloadUrl, getRawArtifactUrl } from "@/lib/api";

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

function extractLiveRegionsFromGrid(
  grid: number[][],
  threshold: number,
  imgW: number,
  imgH: number,
): { regions: DefectRegionItem[]; coveragePct: number } {
  const gh = grid.length;
  const gw = grid[0]?.length || 0;
  if (!gh || !gw) return { regions: [], coveragePct: 0 };

  const total = gh * gw;
  const visited = new Uint8Array(total);
  let aboveCount = 0;
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      if (grid[y][x] >= threshold) aboveCount++;
    }
  }
  const coveragePct = Number(((aboveCount / total) * 100).toFixed(2));
  const scaleX = imgW / gw;
  const scaleY = imgH / gh;
  const found: DefectRegionItem[] = [];

  const dirs = [
    [-1, -1], [0, -1], [1, -1],
    [-1, 0],           [1, 0],
    [-1, 1],  [0, 1],  [1, 1],
  ];

  for (let sy = 0; sy < gh; sy++) {
    for (let sx = 0; sx < gw; sx++) {
      const startIdx = sy * gw + sx;
      if (visited[startIdx] || grid[sy][sx] < threshold) continue;

      const cells: [number, number][] = [[sx, sy]];
      visited[startIdx] = 1;
      for (let head = 0; head < cells.length; head++) {
        const [cx, cy] = cells[head];
        for (const [dx, dy] of dirs) {
          const nx = cx + dx;
          const ny = cy + dy;
          if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) continue;
          const nIdx = ny * gw + nx;
          if (!visited[nIdx] && grid[ny][nx] >= threshold) {
            visited[nIdx] = 1;
            cells.push([nx, ny]);
          }
        }
      }

      if (cells.length < 2) continue;

      let minX = gw, maxX = 0, minY = gh, maxY = 0;
      let sum = 0, peak = -Infinity, wx = 0, wy = 0;
      for (const [cx, cy] of cells) {
        const v = grid[cy][cx];
        sum += v;
        if (v > peak) peak = v;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;
        wx += (cx + 0.5) * v;
        wy += (cy + 0.5) * v;
      }

      const bx = Math.round(minX * scaleX);
      const by = Math.round(minY * scaleY);
      const bw = Math.max(6, Math.round((maxX - minX + 1) * scaleX));
      const bh = Math.max(6, Math.round((maxY - minY + 1) * scaleY));
      const centX = Math.round((wx / Math.max(sum, 1e-6)) * scaleX);
      const centY = Math.round((wy / Math.max(sum, 1e-6)) * scaleY);

      found.push({
        region_id: 0,
        bbox: [bx, by, bw, bh],
        peak_score: Number(peak.toFixed(4)),
        mean_score: Number((sum / cells.length).toFixed(4)),
        area_pct: Number(((cells.length / total) * 100).toFixed(2)),
        centroid: [centX, centY],
      });
    }
  }

  found.sort((a, b) => b.peak_score - a.peak_score);
  const ranked = found.slice(0, 12).map((r, i) => ({ ...r, region_id: i + 1 }));
  return { regions: ranked, coveragePct };
}

export function VisionAnomalyViewer({
  payload,
  outputUri,
}: {
  payload: VisionCanvasPayload;
  outputUri?: string | null;
}) {
  const [liveThreshold, setLiveThreshold] = useState<number>(payload.threshold);
  const [opacity, setOpacity] = useState<number>(74);
  const [heatmapMode, setHeatmapMode] = useState<"hotspot" | "full">("hotspot");
  const [showBoxes, setShowBoxes] = useState<boolean>(true);
  const [highlightedRegion, setHighlightedRegion] = useState<number | null>(null);

  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const histChartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setLiveThreshold(payload.threshold);
  }, [payload.source_image_uri, payload.threshold]);

  const hasLiveGrid = Boolean(payload.anomaly_grid && payload.anomaly_grid.length > 0);
  const mapMin = payload.map_min ?? 0.0;
  const mapMax = payload.map_max ?? 1.0;
  const mapMid = Number(((mapMin + mapMax) / 2).toFixed(3));
  const mapP90 = payload.map_p90 ?? Number((mapMin + 0.75 * (mapMax - mapMin)).toFixed(3));
  const kShot = payload.k_shot ?? 0;

  const liveStats = useMemo(() => {
    if (!hasLiveGrid || !payload.anomaly_grid) {
      return {
        regions: payload.regions,
        coveragePct: payload.defect_coverage_pct,
      };
    }
    return extractLiveRegionsFromGrid(
      payload.anomaly_grid,
      liveThreshold,
      payload.image_width,
      payload.image_height,
    );
  }, [
    hasLiveGrid,
    payload.anomaly_grid,
    payload.regions,
    payload.defect_coverage_pct,
    payload.image_width,
    payload.image_height,
    liveThreshold,
  ]);

  const liveIsAnomalous = payload.anomaly_score >= liveThreshold;

  useEffect(() => {
    const cvs = overlayCanvasRef.current;
    const grid = payload.anomaly_grid;
    if (!cvs || !grid || !grid.length) return;

    const gh = grid.length;
    const gw = grid[0].length;
    const outW = 256;
    const outH = 256;
    cvs.width = outW;
    cvs.height = outH;
    const ctx = cvs.getContext("2d");
    if (!ctx) return;

    const imgData = ctx.createImageData(outW, outH);
    const data = imgData.data;
    const fullSpan = Math.max(mapMax - mapMin, 1e-5);
    const hotSpan = Math.max(mapMax - liveThreshold, 1e-4);

    for (let py = 0; py < outH; py++) {
      const gy = (py / (outH - 1)) * (gh - 1);
      const y0 = Math.floor(gy);
      const y1 = Math.min(gh - 1, y0 + 1);
      const wy = gy - y0;

      for (let px = 0; px < outW; px++) {
        const gx = (px / (outW - 1)) * (gw - 1);
        const x0 = Math.floor(gx);
        const x1 = Math.min(gw - 1, x0 + 1);
        const wx = gx - x0;

        const val =
          (1 - wy) * ((1 - wx) * grid[y0][x0] + wx * grid[y0][x1]) +
          wy * ((1 - wx) * grid[y1][x0] + wx * grid[y1][x1]);

        const offset = (py * outW + px) * 4;
        if (heatmapMode === "full") {
          const normT = (val - mapMin) / fullSpan;
          const [r, g, b] = turboRgb(normT);
          data[offset] = r;
          data[offset + 1] = g;
          data[offset + 2] = b;
          data[offset + 3] = 255;
        } else if (val < liveThreshold) {
          data[offset + 3] = 0;
        } else {
          const hotRatio = Math.min(1, (val - liveThreshold) / hotSpan);
          const [r, g, b] = turboRgb(0.55 + 0.45 * hotRatio);
          data[offset] = r;
          data[offset + 1] = g;
          data[offset + 2] = b;
          data[offset + 3] = Math.round(255 * Math.min(1, 0.42 + 0.58 * hotRatio));
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [payload.anomaly_grid, liveThreshold, heatmapMode, mapMin, mapMax]);

  useEffect(() => {
    if (!histChartRef.current || !payload.score_histogram?.length) return;
    const instance = echarts.init(histChartRef.current);

    instance.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
        formatter: (params: any) => {
          const item = Array.isArray(params) ? params[0] : params;
          return `Raw Score Bin ${item.name}: <b>${item.value}%</b> of pixels`;
        },
      },
      grid: { left: 40, right: 14, top: 14, bottom: 26 },
      xAxis: {
        type: "category",
        data: payload.score_histogram.map((b) => b.bin_start.toFixed(2)),
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        scale: true,
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value}%" },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          type: "bar",
          data: payload.score_histogram.map((b) => ({
            value: b.pct_pixels,
            itemStyle: {
              color: b.bin_end > liveThreshold ? "#f43f5e" : "#38bdf8",
              borderRadius: [3, 3, 0, 0],
            },
          })),
        },
      ],
    });

    const obs = new ResizeObserver(() => instance.resize());
    obs.observe(histChartRef.current);
    return () => {
      obs.disconnect();
      instance.dispose();
    };
  }, [payload.score_histogram, liveThreshold]);

  const sourceUrl = getRawArtifactUrl(payload.source_image_uri);
  const fallbackHeatmapUrl = getRawArtifactUrl(
    heatmapMode === "hotspot" ? payload.heatmap_rgba_uri : payload.heatmap_full_uri,
  );
  const overlayDownloadUrl = getRawArtifactUrl(payload.overlay_png_uri);
  const topRegion = liveStats.regions[0] || null;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-rose-400">
            <ScanEye className="h-4 w-4" />
            Pure Anomalib WinCLIP Defect Localization ({kShot > 0 ? `${kShot}-Shot Reference` : "0-Shot Raw"})
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-slate-100">
              {payload.model_used} · <span className="text-rose-300">{payload.object_name}</span>
            </h2>
            {liveIsAnomalous ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/20 px-2.5 py-0.5 text-xs font-semibold text-rose-300 ring-1 ring-rose-500/50">
                <AlertOctagon className="h-3.5 w-3.5" />
                ANOMALY (&ge; {liveThreshold.toFixed(3)})
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/20 px-2.5 py-0.5 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/50">
                <CheckCircle2 className="h-3.5 w-3.5" />
                NOMINAL (&lt; {liveThreshold.toFixed(3)})
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <a
            href={overlayDownloadUrl}
            download="anomaly_inspection_report.png"
            className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-500"
          >
            <Download className="h-3.5 w-3.5" />
            Annotated PNG
          </a>
          {outputUri && (
            <a
              href={getCsvDownloadUrl(outputUri)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              <Download className="h-3.5 w-3.5" />
              Regions CSV
            </a>
          )}
        </div>
      </div>

      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Raw WinCLIP pred_score</div>
          <div className={`mt-1 text-lg font-bold ${liveIsAnomalous ? "text-rose-400" : "text-emerald-400"}`}>
            {payload.anomaly_score.toFixed(4)}
          </div>
          <div className="text-[11px] text-slate-500">
            Map range: [{mapMin.toFixed(3)}, {mapMax.toFixed(3)}]
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Regions &ge; {liveThreshold.toFixed(3)}</div>
          <div className="mt-1 text-lg font-bold text-slate-100">
            {liveStats.regions.length} {liveStats.regions.length === 1 ? "hotspot" : "hotspots"}
          </div>
          <div className="text-[11px] text-slate-500">{liveStats.coveragePct}% surface area</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Peak Hotspot Centroid</div>
          <div className="mt-1 font-mono text-lg font-bold text-slate-100">
            {topRegion ? `(${topRegion.centroid[0]}, ${topRegion.centroid[1]})` : "None"}
          </div>
          <div className="text-[11px] text-slate-500">
            Frame: {payload.image_width}×{payload.image_height}px
          </div>
        </div>
      </div>

      <div className="flex flex-col gap-2.5 rounded-xl border border-slate-800 bg-slate-900/80 px-4 py-3 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex min-w-[260px] flex-1 items-center gap-3">
            <SlidersHorizontal className="h-4 w-4 shrink-0 text-amber-400" />
            <span className="whitespace-nowrap font-medium text-slate-200">Decision Threshold:</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.005}
              value={liveThreshold}
              onChange={(e) => setLiveThreshold(Number(e.target.value))}
              aria-label="Live Decision Threshold Slider"
              className="h-1.5 w-full max-w-[210px] cursor-pointer accent-amber-400"
            />
            <span className="w-12 font-mono text-xs font-semibold text-amber-300">
              {liveThreshold.toFixed(3)}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setLiveThreshold(0.5)}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[10px] text-slate-300 hover:border-amber-400"
            >
              0.500 (Default)
            </button>
            <button
              type="button"
              onClick={() => setLiveThreshold(mapMid)}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[10px] text-slate-300 hover:border-amber-400"
            >
              Map Mid ({mapMid.toFixed(3)})
            </button>
            <button
              type="button"
              onClick={() => setLiveThreshold(mapP90)}
              className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-200 hover:border-amber-400"
            >
              Isolate Top 10% ({mapP90.toFixed(3)})
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-2.5">
          <div className="flex min-w-[240px] flex-1 items-center gap-3">
            <Eye className="h-4 w-4 shrink-0 text-rose-400" />
            <span className="whitespace-nowrap font-medium text-slate-200">Heatmap Opacity:</span>
            <input
              type="range"
              min={0}
              max={100}
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
              aria-label="Heatmap Opacity Slider"
              className="h-1.5 w-full max-w-[210px] cursor-pointer accent-rose-500"
            />
            <span className="w-10 font-mono text-xs font-semibold text-rose-300">{opacity}%</span>
            <div className="hidden items-center gap-1 sm:flex">
              {[
                { label: "Raw", val: 0 },
                { label: "Blend", val: 74 },
                { label: "100%", val: 100 },
              ].map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => setOpacity(preset.val)}
                  className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[10px] text-slate-300 hover:border-rose-500"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setHeatmapMode((m) => (m === "hotspot" ? "full" : "hotspot"))}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] text-slate-200 hover:border-rose-500"
            >
              <Layers className="h-3.5 w-3.5 text-rose-400" />
              {heatmapMode === "hotspot" ? "Threshold Mask" : "Full Thermal"}
            </button>
            <button
              type="button"
              onClick={() => setShowBoxes((b) => !b)}
              className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] ${
                showBoxes
                  ? "border-rose-500/60 bg-rose-500/15 text-rose-200"
                  : "border-slate-700 bg-slate-950 text-slate-400"
              }`}
            >
              <Crosshair className="h-3.5 w-3.5" />
              Boxes {showBoxes ? "ON" : "OFF"}
            </button>
          </div>
        </div>
      </div>

      <div className="flex items-center justify-center rounded-xl border border-slate-800 bg-slate-950/90 p-4">
        <div className="relative inline-block overflow-hidden rounded-lg border border-slate-700 shadow-2xl">
          <img
            src={sourceUrl}
            alt={payload.object_name}
            className="block max-h-[360px] w-auto select-none object-contain"
          />
          {hasLiveGrid ? (
            <canvas
              ref={overlayCanvasRef}
              style={{ opacity: opacity / 100 }}
              className="pointer-events-none absolute inset-0 h-full w-full select-none transition-opacity duration-75"
            />
          ) : (
            <img
              src={fallbackHeatmapUrl}
              alt="Anomaly heatmap overlay"
              style={{ opacity: opacity / 100 }}
              className="pointer-events-none absolute inset-0 h-full w-full select-none object-contain transition-opacity duration-75"
            />
          )}
          {showBoxes && liveStats.regions.length > 0 && (
            <svg
              viewBox={`0 0 ${payload.image_width} ${payload.image_height}`}
              className="pointer-events-none absolute inset-0 h-full w-full"
            >
              {liveStats.regions.map((r) => {
                const [x, y, w, h] = r.bbox;
                const isActive = highlightedRegion === r.region_id;
                return (
                  <g key={r.region_id}>
                    <rect
                      x={x}
                      y={y}
                      width={w}
                      height={h}
                      fill={isActive ? "rgba(244, 63, 94, 0.16)" : "none"}
                      stroke={isActive ? "#fde047" : "#f43f5e"}
                      strokeWidth={isActive ? 3 : 2}
                      rx={3}
                    />
                    <rect x={x} y={Math.max(0, y - 18)} width={76} height={16} fill="#e11d48" rx={3} />
                    <text
                      x={x + 4}
                      y={Math.max(12, y - 6)}
                      fill="#ffffff"
                      fontSize="10"
                      fontFamily="monospace"
                      fontWeight="bold"
                    >
                      #{r.region_id} · {r.peak_score.toFixed(3)}
                    </text>
                  </g>
                );
              })}
            </svg>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
          <div className="mb-1 text-xs font-medium text-slate-300">
            Raw WinCLIP Pixel Score Distribution (Rose &gt; {liveThreshold.toFixed(3)})
          </div>
          <div ref={histChartRef} className="h-36 w-full" />
        </div>

        <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/40">
          <div className="border-b border-slate-800 px-3 py-2 text-xs font-medium text-slate-300">
            Regions Above {liveThreshold.toFixed(3)} (Hover to highlight)
          </div>
          <div className="max-h-40 overflow-auto">
            {liveStats.regions.length === 0 ? (
              <div className="p-4 text-xs text-slate-400">
                No regions exceed {liveThreshold.toFixed(3)}. Lower the Decision Threshold slider to inspect lower-scoring areas.
              </div>
            ) : (
              <table className="w-full text-left text-xs text-slate-300">
                <thead className="sticky top-0 bg-slate-900 text-[10px] uppercase text-slate-400">
                  <tr>
                    <th className="px-3 py-1.5">ID</th>
                    <th className="px-3 py-1.5">BBox [x,y,w,h]</th>
                    <th className="px-3 py-1.5">Area</th>
                    <th className="px-3 py-1.5">Peak</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {liveStats.regions.map((r) => (
                    <tr
                      key={r.region_id}
                      onMouseEnter={() => setHighlightedRegion(r.region_id)}
                      onMouseLeave={() => setHighlightedRegion(null)}
                      className="cursor-pointer hover:bg-rose-500/10"
                    >
                      <td className="px-3 py-1.5 font-mono font-semibold text-rose-300">#{r.region_id}</td>
                      <td className="px-3 py-1.5 font-mono text-[11px]">[{r.bbox.join(", ")}]</td>
                      <td className="px-3 py-1.5 font-mono text-[11px]">{r.area_pct}%</td>
                      <td className="px-3 py-1.5 font-mono font-semibold text-rose-400">
                        {r.peak_score.toFixed(4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
