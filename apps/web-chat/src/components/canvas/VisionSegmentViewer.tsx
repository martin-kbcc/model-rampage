"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import { Boxes, Crosshair, Download, Eye, Filter, Shapes } from "lucide-react";
import { VisionSegmentCanvasPayload, getCsvDownloadUrl, getRawArtifactUrl } from "@/lib/api";

const FALLBACK_COLORS = [
  "#f97316",
  "#10b981",
  "#38bdf8",
  "#f43f5e",
  "#a855f7",
  "#eab308",
];

export function VisionSegmentViewer({
  payload,
  outputUri,
}: {
  payload: VisionSegmentCanvasPayload;
  outputUri?: string | null;
}) {
  const [selectedClass, setSelectedClass] = useState<string>("ALL");
  const [minConfidence, setMinConfidence] = useState<number>(
    Number(Math.max(0.1, payload.box_threshold ?? 0.25).toFixed(2)),
  );
  const [maskOpacity, setMaskOpacity] = useState<number>(58);
  const [showContours, setShowContours] = useState<boolean>(true);
  const [hoveredId, setHoveredId] = useState<number | null>(null);

  const chartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setSelectedClass("ALL");
    setMinConfidence(Number(Math.max(0.1, payload.box_threshold ?? 0.25).toFixed(2)));
    setHoveredId(null);
  }, [payload.source_image_uri, payload.box_threshold]);

  const classNames = useMemo(() => {
    const set = new Set<string>(payload.prompts || []);
    for (const inst of payload.instances) set.add(inst.label);
    return Array.from(set);
  }, [payload.prompts, payload.instances]);

  const colorForClass = (cls: string) => {
    if (payload.class_colors?.[cls]) return payload.class_colors[cls];
    const idx = Math.max(0, classNames.indexOf(cls));
    return FALLBACK_COLORS[idx % FALLBACK_COLORS.length];
  };

  const filteredInstances = useMemo(() => {
    return payload.instances.filter(
      (inst) =>
        inst.confidence >= minConfidence &&
        (selectedClass === "ALL" || inst.label === selectedClass),
    );
  }, [payload.instances, minConfidence, selectedClass]);

  const liveClassCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const inst of payload.instances) {
      if (inst.confidence >= minConfidence) {
        counts[inst.label] = (counts[inst.label] || 0) + 1;
      }
    }
    return counts;
  }, [payload.instances, minConfidence]);

  const filteredCoveragePct = useMemo(() => {
    const sum = filteredInstances.reduce((acc, i) => acc + i.area_pct, 0);
    return Number(Math.min(100, sum).toFixed(2));
  }, [filteredInstances]);

  const meanAreaPx = useMemo(() => {
    if (!filteredInstances.length) return 0;
    return Math.round(
      filteredInstances.reduce((acc, i) => acc + i.area_px, 0) / filteredInstances.length,
    );
  }, [filteredInstances]);

  const meanSamIou = useMemo(() => {
    if (!filteredInstances.length) return "0.000";
    return (
      filteredInstances.reduce((acc, i) => acc + i.sam_iou, 0) / filteredInstances.length
    ).toFixed(3);
  }, [filteredInstances]);

  const hoveredInstance = useMemo(
    () => filteredInstances.find((i) => i.instance_id === hoveredId) || null,
    [filteredInstances, hoveredId],
  );

  useEffect(() => {
    if (!chartRef.current) return;
    const instance = echarts.init(chartRef.current);
    const sortedByArea = [...filteredInstances].sort((a, b) => b.area_px - a.area_px);

    instance.setOption({
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        textStyle: { color: "#f8fafc", fontSize: 11 },
        formatter: (params: any) => {
          const p = Array.isArray(params) ? params[0] : params;
          const item = sortedByArea[p.dataIndex];
          if (!item) return "";
          return `#${item.instance_id} (${item.label})<br/>Area: <b>${item.area_px.toLocaleString()} px²</b> (${item.area_pct}%)<br/>SAM IoU: <b>${item.sam_iou.toFixed(3)}</b>`;
        },
      },
      grid: { left: 48, right: 12, top: 14, bottom: 26 },
      xAxis: {
        type: "category",
        data: sortedByArea.map((i) => `#${i.instance_id}`),
        axisLabel: { color: "#94a3b8", fontSize: 10 },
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
          data: sortedByArea.map((i) => ({
            value: i.area_px,
            itemStyle: {
              color: colorForClass(i.label),
              borderRadius: [3, 3, 0, 0],
            },
          })),
        },
      ],
    });

    const obs = new ResizeObserver(() => instance.resize());
    obs.observe(chartRef.current);
    return () => {
      obs.disconnect();
      instance.dispose();
    };
  }, [filteredInstances, classNames]);

  const sourceUrl = getRawArtifactUrl(payload.source_image_uri);
  const maskRgbaUrl = getRawArtifactUrl(payload.mask_rgba_uri);
  const overlayDownloadUrl = getRawArtifactUrl(payload.overlay_png_uri);
  const csvUri = outputUri || payload.instances_parquet_uri;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-violet-400">
            <Shapes className="h-4 w-4" />
            Open-Vocabulary Dense Counting &amp; Pixel Metrology
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-slate-100">{payload.model_used}</h2>
            <span className="inline-flex items-center gap-1 rounded-full bg-violet-500/20 px-2.5 py-0.5 text-xs font-semibold text-violet-200 ring-1 ring-violet-500/50">
              <Boxes className="h-3.5 w-3.5" />
              {filteredInstances.length} INSTANCES
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <a
            href={overlayDownloadUrl}
            download="grounded_sam2_metrology.png"
            className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-violet-500"
          >
            <Download className="h-3.5 w-3.5" />
            Annotated PNG
          </a>
          {csvUri && (
            <a
              href={getCsvDownloadUrl(csvUri)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              <Download className="h-3.5 w-3.5" />
              Instances CSV
            </a>
          )}
        </div>
      </div>

      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Exact Object Count</div>
          <div className="mt-1 text-lg font-bold text-violet-300">
            {filteredInstances.length}{" "}
            <span className="text-xs font-normal text-slate-400">
              / {payload.total_instances} total
            </span>
          </div>
          <div className="truncate text-[11px] text-slate-500">
            {Object.entries(liveClassCounts)
              .map(([k, v]) => `${k}: ${v}`)
              .join(" · ") || "No active matches"}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Pixel Surface Coverage</div>
          <div className="mt-1 text-lg font-bold text-emerald-400">{filteredCoveragePct}%</div>
          <div className="text-[11px] text-slate-500">
            Frame: {payload.image_width}×{payload.image_height}px
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Mean Object Area &amp; SAM IoU</div>
          <div className="mt-1 font-mono text-lg font-bold text-slate-100">
            {meanAreaPx.toLocaleString()} px²
          </div>
          <div className="text-[11px] text-slate-500">Avg SAM 2.1 IoU: {meanSamIou}</div>
        </div>
      </div>

      <div className="flex flex-col gap-2.5 rounded-xl border border-slate-800 bg-slate-900/80 px-4 py-3 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-slate-400">Classes:</span>
            <button
              type="button"
              onClick={() => setSelectedClass("ALL")}
              className={`rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                selectedClass === "ALL"
                  ? "bg-violet-500/25 text-violet-200 ring-1 ring-violet-400/60"
                  : "bg-slate-950 text-slate-400 hover:text-slate-200"
              }`}
            >
              All ({Object.values(liveClassCounts).reduce((a, b) => a + b, 0)})
            </button>
            {classNames.map((cls) => (
              <button
                key={cls}
                type="button"
                onClick={() => setSelectedClass(cls)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-medium transition ${
                  selectedClass === cls
                    ? "bg-slate-800 text-white ring-1 ring-violet-400"
                    : "bg-slate-950 text-slate-300 hover:bg-slate-800"
                }`}
              >
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ backgroundColor: colorForClass(cls) }}
                />
                {cls} ({liveClassCounts[cls] || 0})
              </button>
            ))}
          </div>

          {hoveredInstance && (
            <div className="font-mono text-[11px] text-amber-300">
              #{hoveredInstance.instance_id} {hoveredInstance.label} ·{" "}
              {hoveredInstance.area_px.toLocaleString()} px² · IoU {hoveredInstance.sam_iou.toFixed(3)}
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-2.5">
          <div className="flex min-w-[210px] flex-1 items-center gap-2.5">
            <Filter className="h-3.5 w-3.5 shrink-0 text-violet-400" />
            <span className="whitespace-nowrap text-slate-300">Min Conf:</span>
            <input
              type="range"
              min={0.1}
              max={0.95}
              step={0.01}
              value={minConfidence}
              onChange={(e) => setMinConfidence(Number(e.target.value))}
              className="h-1.5 w-full max-w-[150px] cursor-pointer accent-violet-500"
            />
            <span className="w-10 font-mono text-violet-300">{minConfidence.toFixed(2)}</span>
          </div>

          <div className="flex min-w-[210px] flex-1 items-center gap-2.5">
            <Eye className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
            <span className="whitespace-nowrap text-slate-300">Mask Opacity:</span>
            <input
              type="range"
              min={0}
              max={100}
              value={maskOpacity}
              onChange={(e) => setMaskOpacity(Number(e.target.value))}
              className="h-1.5 w-full max-w-[150px] cursor-pointer accent-emerald-500"
            />
            <span className="w-9 font-mono text-emerald-300">{maskOpacity}%</span>
          </div>

          <button
            type="button"
            onClick={() => setShowContours((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] ${
              showContours
                ? "border-violet-500/60 bg-violet-500/15 text-violet-200"
                : "border-slate-700 bg-slate-950 text-slate-400"
            }`}
          >
            <Crosshair className="h-3.5 w-3.5" />
            Polygons {showContours ? "ON" : "OFF"}
          </button>
        </div>
      </div>

      <div className="flex items-center justify-center rounded-xl border border-slate-800 bg-slate-950/90 p-4">
        <div className="relative inline-block overflow-hidden rounded-lg border border-slate-700 shadow-2xl">
          <img
            src={sourceUrl}
            alt="Segmentation source"
            className="block max-h-[370px] w-auto select-none object-contain"
          />
          {selectedClass === "ALL" && (
            <img
              src={maskRgbaUrl}
              alt="SAM 2.1 RGBA masks"
              style={{ opacity: maskOpacity / 100 }}
              className="pointer-events-none absolute inset-0 h-full w-full select-none object-contain transition-opacity duration-75"
            />
          )}
          <svg
            viewBox={`0 0 ${payload.image_width} ${payload.image_height}`}
            className="absolute inset-0 h-full w-full"
          >
            {filteredInstances.map((inst) => {
              const isHovered = hoveredId === inst.instance_id;
              const col = colorForClass(inst.label);
              const pts = (inst.polygon || []).map((p) => `${p[0]},${p[1]}`).join(" ");
              return (
                <g
                  key={inst.instance_id}
                  onMouseEnter={() => setHoveredId(inst.instance_id)}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer"
                >
                  {pts ? (
                    <polygon
                      points={pts}
                      fill={col}
                      fillOpacity={
                        isHovered
                          ? 0.55
                          : selectedClass !== "ALL"
                            ? (maskOpacity / 100) * 0.65
                            : 0.04
                      }
                      stroke={isHovered ? "#fde047" : showContours ? "#ffffff" : "none"}
                      strokeWidth={isHovered ? 3 : 1.5}
                    />
                  ) : (
                    <rect
                      x={inst.bbox[0]}
                      y={inst.bbox[1]}
                      width={inst.bbox[2]}
                      height={inst.bbox[3]}
                      fill="none"
                      stroke={isHovered ? "#fde047" : col}
                      strokeWidth={2}
                    />
                  )}
                  {showContours && (
                    <text
                      x={inst.centroid[0]}
                      y={inst.centroid[1] + 4}
                      textAnchor="middle"
                      fill="#ffffff"
                      stroke="#0f172a"
                      strokeWidth={2.5}
                      paintOrder="stroke"
                      fontSize="11"
                      fontFamily="monospace"
                      fontWeight="bold"
                    >
                      #{inst.instance_id}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
          <div className="mb-1 text-xs font-medium text-slate-300">
            Instance Pixel Area Distribution (Sorted Largest → Smallest, px²)
          </div>
          <div ref={chartRef} className="h-40 w-full" />
        </div>

        <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/40">
          <div className="border-b border-slate-800 px-3 py-2 text-xs font-medium text-slate-300">
            Instance Metrology Ledger (Hover row or object mask)
          </div>
          <div className="max-h-44 overflow-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="sticky top-0 bg-slate-900 text-[10px] uppercase text-slate-400">
                <tr>
                  <th className="px-2.5 py-1.5">ID</th>
                  <th className="px-2.5 py-1.5">Class</th>
                  <th className="px-2.5 py-1.5">Conf</th>
                  <th className="px-2.5 py-1.5">SAM IoU</th>
                  <th className="px-2.5 py-1.5">Area (px²)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {filteredInstances.map((inst) => (
                  <tr
                    key={inst.instance_id}
                    onMouseEnter={() => setHoveredId(inst.instance_id)}
                    onMouseLeave={() => setHoveredId(null)}
                    className={`cursor-pointer ${
                      hoveredId === inst.instance_id ? "bg-violet-500/20" : "hover:bg-slate-800/50"
                    }`}
                  >
                    <td className="px-2.5 py-1.5 font-mono font-semibold text-violet-300">
                      #{inst.instance_id}
                    </td>
                    <td className="px-2.5 py-1.5">
                      <span className="inline-flex items-center gap-1.5">
                        <span
                          className="inline-block h-2 w-2 rounded-full"
                          style={{ backgroundColor: colorForClass(inst.label) }}
                        />
                        {inst.label}
                      </span>
                    </td>
                    <td className="px-2.5 py-1.5 font-mono text-[11px]">
                      {inst.confidence.toFixed(3)}
                    </td>
                    <td className="px-2.5 py-1.5 font-mono text-[11px] text-emerald-400">
                      {inst.sam_iou.toFixed(3)}
                    </td>
                    <td className="px-2.5 py-1.5 font-mono text-[11px]">
                      {inst.area_px.toLocaleString()} ({inst.area_pct}%)
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
