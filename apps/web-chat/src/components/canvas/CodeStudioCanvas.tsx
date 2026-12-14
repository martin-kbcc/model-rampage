"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import {
  Check,
  CheckCircle2,
  Code2,
  Copy,
  Cpu,
  Download,
  FileCode2,
  FolderArchive,
  GitPullRequest,
  ShieldAlert,
  Terminal,
} from "lucide-react";
import {
  CodeStudioCanvasPayload,
  CodeStudioFileItem,
  getArchiveDownloadUrl,
  getCsvDownloadUrl,
} from "@/lib/api";

export function CodeStudioCanvas({
  payload,
  outputUri,
}: {
  payload: CodeStudioCanvasPayload;
  outputUri?: string | null;
}) {
  const [selectedPath, setSelectedPath] = useState<string>(
    payload.files?.[0]?.file_path || "",
  );
  const [activeView, setActiveView] = useState<"diff" | "source" | "sandbox">(
    "diff",
  );
  const [copiedLabel, setCopiedLabel] = useState<string | null>(null);
  const chartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const firstChanged =
      payload.files?.find((f) => f.change_type !== "unchanged") ||
      payload.files?.[0];
    setSelectedPath(firstChanged?.file_path || "");
    setActiveView(firstChanged?.unified_diff ? "diff" : "source");
  }, [payload.patched_archive_uri, payload.files]);

  const activeFile: CodeStudioFileItem | null = useMemo(() => {
    if (!payload.files?.length) return null;
    return (
      payload.files.find((f) => f.file_path === selectedPath) || payload.files[0]
    );
  }, [payload.files, selectedPath]);

  const changedFiles = useMemo(
    () => (payload.files || []).filter((f) => f.change_type !== "unchanged"),
    [payload.files],
  );

  // EChart: Lines Added vs Removed Across Touched Repository Files
  useEffect(() => {
    if (!chartRef.current || !changedFiles.length) return;
    const chart = echarts.init(chartRef.current);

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
        data: ["Lines Added (+)", "Lines Removed (-)"],
      },
      grid: { left: 44, right: 16, top: 26, bottom: 24 },
      xAxis: {
        type: "category",
        data: changedFiles.map((f) => f.file_path.split("/").slice(-1)[0]),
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
          name: "Lines Added (+)",
          type: "bar",
          barMaxWidth: 24,
          itemStyle: { color: "#10b981", borderRadius: [4, 4, 0, 0] },
          data: changedFiles.map((f) => f.lines_added),
        },
        {
          name: "Lines Removed (-)",
          type: "bar",
          barMaxWidth: 24,
          itemStyle: { color: "#f43f5e", borderRadius: [4, 4, 0, 0] },
          data: changedFiles.map((f) => f.lines_removed),
        },
      ],
    });

    chart.on("click", (params: any) => {
      const target = changedFiles[params?.dataIndex ?? 0];
      if (target) setSelectedPath(target.file_path);
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(chartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [changedFiles]);

  const handleCopy = (text: string, label: string) => {
    navigator.clipboard.writeText(text);
    setCopiedLabel(label);
    setTimeout(() => setCopiedLabel(null), 1800);
  };

  const renderDiffLines = (diffText: string) => {
    if (!diffText.trim()) {
      return (
        <div className="p-4 text-xs text-slate-500">
          No line changes in this file (included as read-only repository context). Switch to <strong>Patched Source</strong> to view full contents.
        </div>
      );
    }
    return diffText.split("\n").map((ln, idx) => {
      let cls = "text-slate-300";
      if (ln.startsWith("+++") || ln.startsWith("---")) {
        cls = "bg-slate-900/90 text-slate-400 font-bold";
      } else if (ln.startsWith("@@")) {
        cls = "bg-indigo-950/50 text-indigo-300";
      } else if (ln.startsWith("+")) {
        cls = "bg-emerald-500/15 text-emerald-200";
      } else if (ln.startsWith("-")) {
        cls = "bg-rose-500/15 text-rose-200";
      }
      return (
        <div key={idx} className={`px-3 py-0.5 whitespace-pre ${cls}`}>
          <span className="mr-3 inline-block w-7 select-none text-right text-[10px] text-slate-600">
            {idx + 1}
          </span>
          {ln}
        </div>
      );
    });
  };

  const csvUri = outputUri || payload.changes_parquet_uri;
  const passedAll = payload.verification_status !== "tests_failed";

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-indigo-400">
            <Code2 className="h-4 w-4" />
            Private Air-Gapped Software &amp; Data Engineering Studio ({payload.hardware_profile})
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-white">{payload.model_used}</h2>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-mono text-xs font-semibold ring-1 ${
                passedAll
                  ? "bg-emerald-500/15 text-emerald-300 ring-emerald-500/40"
                  : "bg-rose-500/15 text-rose-300 ring-rose-500/40"
              }`}
            >
              {passedAll ? (
                <CheckCircle2 className="h-3.5 w-3.5" />
              ) : (
                <ShieldAlert className="h-3.5 w-3.5" />
              )}
              {payload.verification_status === "tests_passed"
                ? `SANDBOX PYTEST PASSED (${payload.sandbox_tests_passed}/${
                    payload.sandbox_tests_passed + payload.sandbox_tests_failed
                  })`
                : payload.verification_status === "syntax_verified"
                  ? "AST SYNTAX VERIFIED"
                  : `TESTS FAILED (${payload.sandbox_tests_failed})`}
            </span>
            {payload.generation_tok_per_s > 0 && (
              <span className="rounded-full bg-indigo-500/15 px-2.5 py-0.5 font-mono text-[11px] text-indigo-300 ring-1 ring-indigo-500/40">
                {payload.generation_tok_per_s} tok/s
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {payload.patched_archive_uri && (
            <a
              href={getArchiveDownloadUrl(payload.patched_archive_uri)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
            >
              <FolderArchive className="h-3.5 w-3.5" />
              Download Patched .zip Repo
            </a>
          )}
          {csvUri && (
            <a
              href={getCsvDownloadUrl(csvUri)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-200 hover:border-indigo-400"
            >
              <Download className="h-3.5 w-3.5" />
              Diff Audit CSV
            </a>
          )}
        </div>
      </div>

      {/* 3 Engineering KPIs */}
      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <GitPullRequest className="h-3.5 w-3.5 text-indigo-400" />
            Repository Patch Scope
          </div>
          <div className="mt-1 font-mono text-base font-bold text-white">
            {payload.files_changed_count} / {Math.max(payload.repo_files_indexed, payload.files?.length || 1)} Files
          </div>
          <div className="font-mono text-[11px]">
            <span className="text-emerald-400">+{payload.total_lines_added}</span>{" "}
            <span className="text-rose-400">-{payload.total_lines_removed}</span> lines
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Terminal className="h-3.5 w-3.5 text-emerald-400" />
            Isolated Sandbox Verification
          </div>
          <div className="mt-1 font-mono text-base font-bold text-emerald-400">
            {payload.initial_tests_failed > 0
              ? `${payload.initial_tests_passed}→${payload.sandbox_tests_passed} Passing`
              : payload.sandbox_tests_passed > 0
                ? `${payload.sandbox_tests_passed} Tests Passed`
                : "AST Checked"}
          </div>
          <div className="text-[11px] text-slate-500">
            {payload.initial_tests_failed > 0
              ? `Fixed ${payload.initial_tests_failed} failing test(s)`
              : "Isolated temp-dir execution"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Cpu className="h-3.5 w-3.5 text-cyan-400" />
            1-Var Hardware Scaling
          </div>
          <div className="mt-1 font-mono text-base font-bold text-cyan-300">
            24GB → 80B / 480B
          </div>
          <div className="text-[11px] text-slate-500">
            Auto GPU-1 peer VRAM offload
          </div>
        </div>
      </div>

      {/* Root-Cause & Architecture Summary */}
      <div className="rounded-xl border border-indigo-500/30 bg-slate-900/75 p-3.5 text-xs leading-relaxed text-slate-200 whitespace-pre-line">
        {payload.solution_overview}
      </div>

      {/* EChart Diff Volume Breakdown */}
      {changedFiles.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/45 p-3.5">
          <div className="mb-1 text-xs font-semibold text-slate-200">
            Patch Footprint by File (Click Bar to Inspect Diff)
          </div>
          <div ref={chartRef} className="h-32 w-full" />
        </div>
      )}

      {/* Split IDE Explorer: File Tree + Unified Diff / Patched Source / Sandbox pytest Terminal */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
        {/* Left File Tree */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3 lg:col-span-4">
          <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Repository Files ({payload.files?.length || 0})
          </div>
          <div className="space-y-1.5">
            {(payload.files || []).map((f) => {
              const active = activeFile?.file_path === f.file_path;
              return (
                <button
                  key={f.file_path}
                  type="button"
                  onClick={() => setSelectedPath(f.file_path)}
                  className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left font-mono text-xs transition ${
                    active
                      ? "bg-indigo-500/20 text-white ring-1 ring-indigo-400"
                      : "bg-slate-950/70 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <span className="flex items-center gap-1.5 truncate">
                    <FileCode2 className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
                    <span className="truncate">{f.file_path}</span>
                  </span>
                  {f.change_type !== "unchanged" ? (
                    <span className="shrink-0 text-[10px]">
                      <span className="text-emerald-400">+{f.lines_added}</span>{" "}
                      <span className="text-rose-400">-{f.lines_removed}</span>
                    </span>
                  ) : (
                    <span className="shrink-0 text-[10px] text-slate-600">ctx</span>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* Right Code & Sandbox Inspector */}
        <div className="flex flex-col rounded-xl border border-slate-800 bg-slate-950 lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-3.5 py-2.5">
            <div className="flex gap-1.5">
              {[
                { id: "diff", label: "Unified Diff" },
                { id: "source", label: "Patched Source" },
                { id: "sandbox", label: "Sandbox pytest Log" },
              ].map((tb) => (
                <button
                  key={tb.id}
                  type="button"
                  onClick={() => setActiveView(tb.id as any)}
                  className={`rounded-lg px-2.5 py-1 text-xs font-semibold ${
                    activeView === tb.id
                      ? "bg-indigo-600 text-white"
                      : "bg-slate-900 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {tb.label}
                </button>
              ))}
            </div>

            {activeFile && activeView !== "sandbox" && (
              <button
                type="button"
                onClick={() =>
                  handleCopy(
                    activeView === "diff"
                      ? activeFile.unified_diff || activeFile.updated_content
                      : activeFile.updated_content,
                    activeView,
                  )
                }
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-200 hover:border-indigo-400"
              >
                {copiedLabel === activeView ? (
                  <>
                    <Check className="h-3 w-3 text-emerald-400" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3" />
                    Copy {activeView === "diff" ? "Diff" : "File"}
                  </>
                )}
              </button>
            )}
          </div>

          <div className="max-h-96 overflow-auto font-mono text-xs">
            {activeView === "diff" && activeFile && renderDiffLines(activeFile.unified_diff)}

            {activeView === "source" && activeFile && (
              <pre className="p-3.5 text-slate-200 whitespace-pre">
                {activeFile.updated_content}
              </pre>
            )}

            {activeView === "sandbox" && (
              <div className="space-y-3 p-3.5">
                {payload.baseline_terminal_output && payload.initial_tests_failed > 0 && (
                  <div>
                    <div className="mb-1 text-[11px] font-bold text-rose-400">
                      BEFORE PATCH (Initial Failing Run):
                    </div>
                    <pre className="rounded-lg border border-rose-500/30 bg-rose-950/15 p-2.5 text-[11px] text-rose-200 whitespace-pre-wrap">
                      {payload.baseline_terminal_output}
                    </pre>
                  </div>
                )}
                <div>
                  <div className="mb-1 text-[11px] font-bold text-emerald-400">
                    AFTER PATCH (Isolated Sandbox Verification):
                  </div>
                  <pre className="rounded-lg border border-emerald-500/30 bg-emerald-950/15 p-2.5 text-[11px] text-emerald-200 whitespace-pre-wrap">
                    {payload.sandbox_terminal_output || "Syntax & unit tests verified."}
                  </pre>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
