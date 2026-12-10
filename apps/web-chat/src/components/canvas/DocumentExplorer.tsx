"use client";

import React, { useEffect, useState } from "react";
import { Download, FileSpreadsheet, FileText, Layers } from "lucide-react";
import { DocumentCanvasPayload, getCsvDownloadUrl } from "@/lib/api";

export function DocumentExplorer({
  payload,
}: {
  payload: DocumentCanvasPayload;
}) {
  const defaultTab =
    payload.tables.length > 0
      ? `table-${payload.primary_table_index ?? payload.tables[0].table_index}`
      : "markdown";
  const [activeTab, setActiveTab] = useState<string>(defaultTab);

  useEffect(() => {
    setActiveTab(defaultTab);
  }, [payload.markdown_uri, defaultTab]);

  const selectedTable = payload.tables.find((t) => `table-${t.table_index}` === activeTab) || null;
  const totalRows = payload.tables.reduce((acc, t) => acc + t.row_count, 0);

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-amber-400">
            <FileText className="h-4 w-4" />
            Document Layout & Table-to-Parquet Extraction
          </div>
          <h2 className="mt-1 text-lg font-semibold text-slate-100">{payload.model_used}</h2>
        </div>

        {selectedTable && (
          <a
            href={getCsvDownloadUrl(selectedTable.parquet_uri)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-amber-500"
          >
            <Download className="h-3.5 w-3.5" />
            Export Table {selectedTable.table_index + 1} CSV
          </a>
        )}
      </div>

      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Pages Analyzed</div>
          <div className="mt-1 text-lg font-bold text-amber-400">{payload.page_count}</div>
          <div className="text-[11px] text-slate-500">DocLayNet reading-order graph</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Parquet Tables Extracted</div>
          <div className="mt-1 text-lg font-bold text-slate-100">{payload.tables_extracted}</div>
          <div className="text-[11px] text-slate-500">Auto-promoted for DuckDB & Chronos-3</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="text-[11px] text-slate-400">Structured Rows Recovered</div>
          <div className="mt-1 text-lg font-bold text-emerald-400">{totalRows.toLocaleString()}</div>
          <div className="text-[11px] text-slate-500">Typed numeric & ISO date columns</div>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2 border-b border-slate-800 pb-2">
        {payload.tables.map((t) => {
          const id = `table-${t.table_index}`;
          const isPrimary = t.table_index === payload.primary_table_index;
          return (
            <button
              key={id}
              type="button"
              onClick={() => setActiveTab(id)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                activeTab === id
                  ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/50"
                  : "bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
              }`}
            >
              <FileSpreadsheet className="h-3.5 w-3.5" />
              Table {t.table_index + 1} (p.{t.page_number} · {t.row_count}×{t.column_count})
              {isPrimary && (
                <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                  Active
                </span>
              )}
            </button>
          );
        })}
        <button
          type="button"
          onClick={() => setActiveTab("markdown")}
          className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
            activeTab === "markdown"
              ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/50"
              : "bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
          }`}
        >
          <Layers className="h-3.5 w-3.5" />
          Structured Markdown
        </button>
      </div>

      {selectedTable ? (
        <div className="flex flex-1 flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-900/40">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-3 py-2 text-[11px] text-slate-400">
            <span>
              Parquet Artifact: <code className="text-slate-300">{selectedTable.parquet_uri}</code>
            </span>
            <span>Ready for DuckDB SQL, Chronos-3 & TabICLv2</span>
          </div>
          <div className="flex-1 overflow-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="sticky top-0 bg-slate-900 text-[11px] text-slate-300">
                <tr>
                  {selectedTable.columns.map((c) => (
                    <th key={c} className="px-3 py-2 font-medium">
                      <div>{c}</div>
                      <div className="font-mono text-[10px] font-normal text-amber-400/80">
                        {selectedTable.dtypes[c] || "string"}
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {selectedTable.preview_rows.map((row, idx) => (
                  <tr key={idx} className="hover:bg-slate-800/40">
                    {selectedTable.columns.map((c) => (
                      <td key={c} className="whitespace-nowrap px-3 py-1.5 font-mono text-[11px]">
                        {row[c] === null || row[c] === undefined ? "—" : String(row[c])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div className="flex-1 overflow-auto rounded-xl border border-slate-800 bg-slate-900/50 p-4">
          <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-slate-300">
            {payload.markdown_preview || "No Markdown preview available."}
          </pre>
        </div>
      )}
    </div>
  );
}
