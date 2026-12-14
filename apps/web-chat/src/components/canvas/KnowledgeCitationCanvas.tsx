"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import {
  BookOpenCheck,
  Database,
  Download,
  FileCheck2,
  Quote,
  ShieldAlert,
  ShieldCheck,
  Zap,
} from "lucide-react";
import {
  RagCitationCanvasItem,
  RagKnowledgeCanvasPayload,
  getCsvDownloadUrl,
} from "@/lib/api";

export function KnowledgeCitationCanvas({
  payload,
  outputUri,
}: {
  payload: RagKnowledgeCanvasPayload;
  outputUri?: string | null;
}) {
  const [selectedTag, setSelectedTag] = useState<string>(
    payload.citations?.[0]?.citation_tag || "C1",
  );
  const chartRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setSelectedTag(payload.citations?.[0]?.citation_tag || "C1");
  }, [payload.query, payload.citations]);

  const activeCitation: RagCitationCanvasItem | null = useMemo(() => {
    if (!payload.citations?.length) return null;
    return (
      payload.citations.find((c) => c.citation_tag === selectedTag) ||
      payload.citations[0]
    );
  }, [payload.citations, selectedTag]);

  const renderedAnswerTokens = useMemo(() => {
    const text = payload.synthesized_answer || "";
    const parts = text.split(/(\[C\d+(?:,\s*C\d+)*\])/g);
    return parts.map((part, idx) => {
      const m = part.match(/^\[(C\d+(?:,\s*C\d+)*)\]$/);
      if (!m) {
        return <span key={idx}>{part}</span>;
      }
      const tags = m[1].split(",").map((s) => s.trim());
      return (
        <span key={idx} className="mx-0.5 inline-flex items-center gap-1">
          {tags.map((tg) => (
            <button
              key={tg}
              type="button"
              onClick={() => setSelectedTag(tg)}
              className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-bold transition ${
                selectedTag === tg
                  ? "bg-emerald-500 text-slate-950 shadow"
                  : "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40 hover:bg-emerald-500/35"
              }`}
            >
              {tg}
            </button>
          ))}
        </span>
      );
    });
  }, [payload.synthesized_answer, selectedTag]);

  useEffect(() => {
    if (!chartRef.current || !payload.citations?.length) return;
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
        data: [
          "Cross-Encoder Rerank (%)",
          "Qwen3 Dense Cosine (%)",
          "BM25 Lexical Match (%)",
        ],
      },
      grid: { left: 46, right: 16, top: 28, bottom: 26 },
      xAxis: {
        type: "category",
        data: payload.citations.map(
          (c) => `[${c.citation_tag}] ${c.doc_name.slice(0, 18)}`,
        ),
        axisLabel: { color: "#cbd5e1", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 100,
        axisLabel: { color: "#94a3b8", fontSize: 10, formatter: "{value}%" },
        splitLine: { lineStyle: { color: "#1e293b" } },
      },
      series: [
        {
          name: "Cross-Encoder Rerank (%)",
          type: "bar",
          barMaxWidth: 20,
          itemStyle: { color: "#10b981", borderRadius: [4, 4, 0, 0] },
          data: payload.citations.map((c) =>
            Number((c.rerank_score * 100).toFixed(1)),
          ),
        },
        {
          name: "Qwen3 Dense Cosine (%)",
          type: "bar",
          barMaxWidth: 20,
          itemStyle: { color: "#38bdf8", borderRadius: [4, 4, 0, 0] },
          data: payload.citations.map((c) =>
            Number((Math.max(0, c.dense_score) * 100).toFixed(1)),
          ),
        },
        {
          name: "BM25 Lexical Match (%)",
          type: "bar",
          barMaxWidth: 20,
          itemStyle: { color: "#f59e0b", borderRadius: [4, 4, 0, 0] },
          data: payload.citations.map((c) =>
            Number((c.bm25_score * 100).toFixed(1)),
          ),
        },
      ],
    });

    chart.on("click", (params: any) => {
      const cit = payload.citations[params?.dataIndex ?? 0];
      if (cit) setSelectedTag(cit.citation_tag);
    });

    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(chartRef.current);
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [payload.citations]);

  const csvUri = outputUri || payload.citations_parquet_uri;
  const groundedPct = (payload.groundedness_score * 100).toFixed(1);

  const renderHighlightedPassage = (cit: RagCitationCanvasItem) => {
    const full = cit.chunk_text || "";
    const s = Math.max(0, Math.min(full.length, cit.quote_start_char ?? 0));
    const e = Math.max(s, Math.min(full.length, cit.quote_end_char ?? 0));
    if (e > s && full.slice(s, e) === cit.verbatim_quote) {
      return (
        <>
          <span>{full.slice(0, s)}</span>
          <mark className="rounded bg-emerald-400/25 px-1 py-0.5 text-emerald-200 ring-1 ring-emerald-400/50">
            {full.slice(s, e)}
          </mark>
          <span>{full.slice(e)}</span>
        </>
      );
    }
    return <span>{full}</span>;
  };

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-400">
            <BookOpenCheck className="h-4 w-4" />
            Private Air-Gapped Citation RAG ({payload.documents_indexed} Docs ·{" "}
            {payload.total_chunks_indexed} Passages Indexed)
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-semibold text-white">{payload.model_used}</h2>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-mono text-xs font-semibold ring-1 ${
                payload.abstained_unanswerable
                  ? "bg-amber-500/15 text-amber-300 ring-amber-500/40"
                  : "bg-emerald-500/15 text-emerald-300 ring-emerald-500/40"
              }`}
            >
              {payload.abstained_unanswerable ? (
                <ShieldAlert className="h-3.5 w-3.5" />
              ) : (
                <ShieldCheck className="h-3.5 w-3.5" />
              )}
              {groundedPct}% CLAIM FAITHFULNESS · VERBATIM VERIFIED
            </span>
            {payload.index_cache_hit && (
              <span className="inline-flex items-center gap-1 rounded-full bg-cyan-500/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-cyan-300 ring-1 ring-cyan-500/40">
                <Zap className="h-3 w-3" />
                S3 VECTOR CACHE HIT
              </span>
            )}
          </div>
        </div>

        {csvUri && (
          <a
            href={getCsvDownloadUrl(csvUri)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
          >
            <Download className="h-3.5 w-3.5" />
            Citations Audit CSV
          </a>
        )}
      </div>

      {/* Grounded Answer Box */}
      <div className="rounded-2xl border border-emerald-500/30 bg-slate-900/80 p-4">
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
          <span className="font-semibold uppercase tracking-wider text-emerald-300">
            Grounded Synthesis (Click [C1]–[C{payload.citations?.length || 1}] to Inspect Exact Source Span)
          </span>
          <span className="font-mono text-slate-500">{payload.generator_used}</span>
        </div>
        <div className="whitespace-pre-line text-xs leading-relaxed text-slate-100">
          {renderedAnswerTokens}
        </div>
      </div>

      {/* 3 Retrieval Funnel KPIs */}
      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Database className="h-3.5 w-3.5 text-cyan-400" />
            2-Stage Retrieval Funnel
          </div>
          <div className="mt-1 font-mono text-base font-bold text-white">
            {payload.total_chunks_indexed} → {payload.hybrid_candidates_evaluated} →{" "}
            {payload.citations?.length || 0}
          </div>
          <div className="text-[11px] text-slate-500">
            Corpus → Hybrid RRF → Qwen3 Reranked
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <FileCheck2 className="h-3.5 w-3.5 text-emerald-400" />
            Top Cross-Encoder Match
          </div>
          <div className="mt-1 font-mono text-base font-bold text-emerald-400">
            {(payload.top_rerank_score * 100).toFixed(1)}% Relevance
          </div>
          <div className="truncate text-[11px] text-slate-500">
            {payload.citations?.[0]?.doc_name || "N/A"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <ShieldCheck className="h-3.5 w-3.5 text-amber-400" />
            Zero-Leakage Guarantee
          </div>
          <div className="mt-1 font-mono text-base font-bold text-amber-300">
            100% Local VPC
          </div>
          <div className="text-[11px] text-slate-500">
            Exact char-offset quote verification
          </div>
        </div>
      </div>

      {/* Hybrid Score Breakdown EChart */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/45 p-3.5">
        <div className="mb-1 text-xs font-semibold text-slate-200">
          Two-Stage Evidence Scoring: Cross-Encoder Rerank vs. Dense Vector vs. BM25 Lexical (Click Bar to Inspect)
        </div>
        <div ref={chartRef} className="h-40 w-full" />
      </div>

      {/* Verbatim Source Document Viewer */}
      {activeCitation && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-1.5">
              {payload.citations.map((cit) => {
                const active = cit.citation_tag === activeCitation.citation_tag;
                return (
                  <button
                    key={cit.citation_tag}
                    type="button"
                    onClick={() => setSelectedTag(cit.citation_tag)}
                    className={`rounded-lg px-2.5 py-1 font-mono text-xs font-semibold transition ${
                      active
                        ? "bg-emerald-500/25 text-emerald-200 ring-1 ring-emerald-400"
                        : "bg-slate-950 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    [{cit.citation_tag}] {cit.doc_name} ({(cit.rerank_score * 100).toFixed(0)}%)
                  </button>
                );
              })}
            </div>
            <span className="rounded bg-slate-800 px-2.5 py-0.5 font-mono text-[11px] text-cyan-300">
              {activeCitation.source_modality.replace("_", " ").toUpperCase()} ·{" "}
              {activeCitation.location_label}
            </span>
          </div>

          <div className="mb-2.5 rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold text-emerald-300">
              <Quote className="h-3.5 w-3.5" />
              Verified Verbatim Quote ({activeCitation.doc_name} · {activeCitation.section_title})
            </div>
            <p className="mt-1 font-mono text-xs text-white">
              &ldquo;{activeCitation.verbatim_quote}&rdquo;
            </p>
          </div>

          <div className="whitespace-pre-wrap rounded-xl border border-slate-800 bg-slate-950 p-3.5 font-mono text-xs leading-relaxed text-slate-300">
            {renderHighlightedPassage(activeCitation)}
          </div>
        </div>
      )}
    </div>
  );
}
