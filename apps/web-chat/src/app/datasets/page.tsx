"use client";

import React, { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  ArrowUpRight,
  Cloud,
  Database,
  Eye,
  FileText,
  HardDrive,
  History,
  Plus,
  RefreshCw,
  Save,
  Search,
  Sparkles,
  Tag,
  Trash2,
  Upload,
} from "lucide-react";
import {
  CatalogDataset,
  StorageBackendInfo,
  deleteCatalogDataset,
  fetchCatalogDatasetDetail,
  fetchCatalogDatasetPreview,
  fetchCatalogDatasets,
  fetchStorageInfo,
  getRawArtifactUrl,
  patchCatalogDatasetMetadata,
  seedSampleCatalogDatasets,
  uploadCatalogDataset,
  uploadCatalogDatasetVersion,
} from "@/lib/api";

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${(bytes / 1024 ** idx).toFixed(idx === 0 ? 0 : 2)} ${units[idx]}`;
}

const MODALITY_FILTERS = [
  "ALL",
  "tabular",
  "forecasting",
  "relational",
  "telemetry",
  "documents",
  "vision",
  "eo_spectral",
  "audio",
  "video",
  "optimization",
  "causal",
  "rag",
  "coding",
];

export default function DataHubPage() {
  const router = useRouter();
  const [storageInfo, setStorageInfo] = useState<StorageBackendInfo | null>(null);
  const [datasets, setDatasets] = useState<CatalogDataset[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<CatalogDataset | null>(null);
  const [preview, setPreview] = useState<any | null>(null);
  const [activeTab, setActiveTab] = useState<"semantics" | "preview" | "versions">("semantics");

  const [search, setSearch] = useState<string>("");
  const [modality, setModality] = useState<string>("ALL");
  const [busyNote, setBusyNote] = useState<string | null>(null);
  const [showUploadModal, setShowUploadModal] = useState<boolean>(false);

  // Editable semantic metadata fields
  const [editName, setEditName] = useState<string>("");
  const [editSlug, setEditSlug] = useState<string>("");
  const [editDesc, setEditDesc] = useState<string>("");
  const [editRules, setEditRules] = useState<string>("");
  const [editTarget, setEditTarget] = useState<string>("");
  const [editTags, setEditTags] = useState<string>("");
  const [editGlossaryText, setEditGlossaryText] = useState<string>("");

  // Upload modal form state
  const [upFile, setUpFile] = useState<File | null>(null);
  const [upName, setUpName] = useState<string>("");
  const [upDesc, setUpDesc] = useState<string>("");
  const [upRules, setUpRules] = useState<string>("");
  const [upTarget, setUpTarget] = useState<string>("");
  const [upTags, setUpTags] = useState<string>("");
  const versionInputRef = useRef<HTMLInputElement | null>(null);

  const refreshList = async (pickId?: string | null) => {
    const [sInfo, items] = await Promise.all([
      fetchStorageInfo(),
      fetchCatalogDatasets(search, modality),
    ]);
    setStorageInfo(sInfo);
    setDatasets(items);
    const nextId = pickId !== undefined ? pickId : selectedId || items[0]?.dataset_id || null;
    setSelectedId(nextId);
  };

  useEffect(() => {
    refreshList().catch(() => {});
  }, [search, modality]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      setPreview(null);
      return;
    }
    fetchCatalogDatasetDetail(selectedId)
      .then((d) => {
        setDetail(d);
        setEditName(d.display_name);
        setEditSlug(d.slug);
        setEditDesc(d.description || "");
        setEditRules(d.business_rules || "");
        setEditTarget(d.default_target || "");
        setEditTags((d.tags || []).join(", "));
        const glLines = Object.entries(d.column_glossary || {}).map(([k, v]) => `${k}: ${v}`);
        setEditGlossaryText(glLines.join("\n"));
      })
      .catch(() => {});

    fetchCatalogDatasetPreview(selectedId)
      .then((p) => setPreview(p))
      .catch(() => setPreview(null));
  }, [selectedId]);

  const handleSeedSamples = async () => {
    setBusyNote("Seeding 3 enterprise multi-modal datasets + semantic glossaries...");
    try {
      const items = await seedSampleCatalogDatasets();
      await refreshList(items[0]?.dataset_id || null);
    } catch (err: any) {
      alert(err?.message || "Failed to seed sample datasets");
    } finally {
      setBusyNote(null);
    }
  };

  const handleCreateUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!upFile) return;
    setBusyNote(`Uploading & profiling ${upFile.name}...`);
    try {
      const fd = new FormData();
      fd.append("file", upFile);
      if (upName.trim()) fd.append("display_name", upName.trim());
      fd.append("description", upDesc);
      fd.append("business_rules", upRules);
      if (upTarget.trim()) fd.append("default_target", upTarget.trim());
      const tagList = upTags
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean);
      fd.append("tags_json", JSON.stringify(tagList));

      const created = await uploadCatalogDataset(fd);
      setShowUploadModal(false);
      setUpFile(null);
      setUpName("");
      setUpDesc("");
      setUpRules("");
      setUpTarget("");
      setUpTags("");
      await refreshList(created.dataset_id);
    } catch (err: any) {
      alert(err?.message || "Upload failed");
    } finally {
      setBusyNote(null);
    }
  };

  const handleSaveSemantics = async () => {
    if (!detail) return;
    setBusyNote("Saving semantic metadata & column glossary to PostgreSQL 17...");
    try {
      const glossaryObj: Record<string, string> = {};
      for (const line of editGlossaryText.split("\n")) {
        const idx = line.indexOf(":");
        if (idx > 0) {
          const k = line.slice(0, idx).trim();
          const v = line.slice(idx + 1).trim();
          if (k && v) glossaryObj[k] = v;
        }
      }
      const tagList = editTags
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean);

      const updated = await patchCatalogDatasetMetadata(detail.dataset_id, {
        display_name: editName,
        slug: editSlug,
        description: editDesc,
        business_rules: editRules,
        default_target: editTarget.trim() || null,
        column_glossary: glossaryObj,
        tags: tagList,
      });
      setDetail(updated);
      await refreshList(updated.dataset_id);
    } catch (err: any) {
      alert(err?.message || "Failed to save metadata");
    } finally {
      setBusyNote(null);
    }
  };

  const handleVersionFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f || !detail) return;
    setBusyNote(`Uploading new version v${detail.active_version + 1} (${f.name})...`);
    try {
      const updated = await uploadCatalogDatasetVersion(
        detail.dataset_id,
        f,
        `Refreshed from ${f.name}`,
      );
      await refreshList(updated.dataset_id);
      const full = await fetchCatalogDatasetDetail(updated.dataset_id);
      setDetail(full);
      const prev = await fetchCatalogDatasetPreview(updated.dataset_id);
      setPreview(prev);
    } catch (err: any) {
      alert(err?.message || "Version upload failed");
    } finally {
      setBusyNote(null);
      e.target.value = "";
    }
  };

  const handleActivateVersion = async (vNum: number) => {
    if (!detail) return;
    setBusyNote(`Switching active pointer to v${vNum}...`);
    try {
      const updated = await patchCatalogDatasetMetadata(detail.dataset_id, {
        active_version: vNum,
      });
      setDetail(updated);
      const prev = await fetchCatalogDatasetPreview(detail.dataset_id);
      setPreview(prev);
      await refreshList(detail.dataset_id);
    } finally {
      setBusyNote(null);
    }
  };

  const handleDelete = async () => {
    if (!detail) return;
    if (!confirm(`Delete dataset "${detail.display_name}" (@${detail.slug}) and purge its S3/R2 objects?`)) {
      return;
    }
    setBusyNote(`Purging @${detail.slug}...`);
    try {
      await deleteCatalogDataset(detail.dataset_id);
      await refreshList(null);
    } finally {
      setBusyNote(null);
    }
  };

  const handleOpenInWorkbench = (ds: CatalogDataset) => {
    sessionStorage.setItem(
      "rampage_selected_catalog_dataset",
      JSON.stringify({
        dataset_id: ds.dataset_id,
        slug: ds.slug,
        display_name: ds.display_name,
        uri: ds.active_uri,
        filename: ds.filename,
        profile: ds.profile,
        description: ds.description,
        business_rules: ds.business_rules,
      }),
    );
    router.push(`/workbench?dataset=${encodeURIComponent(ds.slug)}`);
  };

  return (
    <div className="flex h-full w-full flex-col bg-slate-950">
      {/* Top Storage Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-950/90 px-6 py-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-400">
            <Database className="h-4 w-4" />
            Cloud-Agnostic Object Data Hub &amp; Semantic LLM Catalog
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-3">
            <h1 className="text-lg font-bold text-white">Enterprise Datasets</h1>
            {storageInfo && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900 px-3 py-0.5 font-mono text-xs text-cyan-300">
                {storageInfo.provider_id === "cloudflare_r2" ? (
                  <Cloud className="h-3.5 w-3.5 text-amber-400" />
                ) : (
                  <HardDrive className="h-3.5 w-3.5 text-cyan-400" />
                )}
                {storageInfo.display_name} · s3://{storageInfo.bucket} ({formatBytes(storageInfo.total_bytes)})
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          {busyNote && (
            <span className="animate-pulse rounded-lg bg-emerald-500/15 px-3 py-1.5 text-xs text-emerald-300">
              {busyNote}
            </span>
          )}
          <button
            type="button"
            onClick={handleSeedSamples}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-emerald-500/60 hover:text-white"
          >
            <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
            Seed 3 Sample Datasets
          </button>
          <button
            type="button"
            onClick={() => setShowUploadModal(true)}
            className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white shadow-lg hover:bg-emerald-500"
          >
            <Upload className="h-3.5 w-3.5" />
            Upload Dataset
          </button>
        </div>
      </header>

      {/* Split Layout: Left Catalog Directory + Right Inspector & Semantic Editor */}
      <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-12">
        {/* Left Pane: Filterable Dataset Directory */}
        <div className="flex min-h-0 flex-col border-r border-slate-800 lg:col-span-5">
          <div className="space-y-2.5 border-b border-slate-800/80 p-4">
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search by @slug, title, filename, or business description..."
                className="w-full rounded-xl border border-slate-800 bg-slate-900 py-2 pl-9 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
              />
            </div>
            <div className="flex flex-wrap gap-1.5">
              {MODALITY_FILTERS.map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setModality(m)}
                  className={`rounded-lg px-2.5 py-1 font-mono text-[10px] font-medium transition ${
                    modality === m
                      ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/50"
                      : "bg-slate-900 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>

          <div className="flex-1 space-y-2 overflow-y-auto p-3">
            {datasets.length === 0 ? (
              <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-slate-800 p-8 text-center">
                <Database className="h-8 w-8 text-slate-600" />
                <div className="mt-2 text-sm font-medium text-slate-300">No datasets in catalog yet</div>
                <p className="mt-1 max-w-xs text-xs text-slate-500">
                  Upload any CSV, Parquet, PDF, RGB photo, 16-bit GeoTIFF, or multi-table ZIP/SQLite bundle—or seed the 3 enterprise samples above.
                </p>
              </div>
            ) : (
              datasets.map((d) => {
                const active = d.dataset_id === selectedId;
                return (
                  <div
                    key={d.dataset_id}
                    onClick={() => setSelectedId(d.dataset_id)}
                    className={`cursor-pointer rounded-xl border p-3.5 transition ${
                      active
                        ? "border-emerald-500/60 bg-emerald-950/20"
                        : "border-slate-800/90 bg-slate-900/50 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="truncate text-sm font-semibold text-slate-100">
                          {d.display_name}
                        </div>
                        <div className="mt-0.5 flex flex-wrap items-center gap-2 font-mono text-[11px]">
                          <span className="text-emerald-400">@{d.slug}</span>
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-cyan-300">
                            v{d.active_version}
                          </span>
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-amber-300">
                            {d.modality}
                          </span>
                          <span className="text-slate-500">{formatBytes(d.byte_size)}</span>
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleOpenInWorkbench(d);
                        }}
                        className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-emerald-600/20 px-2.5 py-1 text-[11px] font-medium text-emerald-300 ring-1 ring-emerald-500/40 hover:bg-emerald-600 hover:text-white"
                      >
                        Analyze
                        <ArrowUpRight className="h-3 w-3" />
                      </button>
                    </div>

                    {d.description && (
                      <p className="mt-2 line-clamp-2 text-xs text-slate-400">{d.description}</p>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Right Pane: Semantic Metadata Editor + Multi-Modal Preview + Version Lineage */}
        <div className="flex min-h-0 flex-col overflow-y-auto p-6 lg:col-span-7">
          {!detail ? (
            <div className="flex h-full items-center justify-center text-xs text-slate-500">
              Select a dataset on the left to edit semantic LLM context, preview contents, or manage versions.
            </div>
          ) : (
            <div className="flex flex-col gap-5">
              {/* Dataset Title & Actions */}
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800 pb-4">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="text-xl font-bold text-white">{detail.display_name}</h2>
                    <span className="rounded-md bg-emerald-500/20 px-2 py-0.5 font-mono text-xs font-semibold text-emerald-300">
                      @{detail.slug}
                    </span>
                    <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-xs text-cyan-300">
                      v{detail.active_version}
                    </span>
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-slate-400">
                    {detail.active_uri} · SHA256 {detail.content_sha256.slice(0, 12)}…
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <input
                    ref={versionInputRef}
                    type="file"
                    onChange={handleVersionFileChange}
                    className="hidden"
                  />
                  <button
                    type="button"
                    onClick={() => versionInputRef.current?.click()}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-500"
                  >
                    <RefreshCw className="h-3.5 w-3.5 text-cyan-400" />
                    Upload v{detail.active_version + 1}
                  </button>
                  <button
                    type="button"
                    onClick={() => handleOpenInWorkbench(detail)}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                  >
                    Open in Workbench
                    <ArrowUpRight className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={handleDelete}
                    className="inline-flex items-center gap-1 rounded-lg border border-rose-900/70 bg-rose-950/40 px-2.5 py-1.5 text-xs text-rose-300 hover:bg-rose-900/60"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              {/* Sub-Navigation Tabs */}
              <div className="flex items-center gap-2 border-b border-slate-800 pb-2.5">
                {[
                  { id: "semantics", label: "Semantic LLM Metadata & Glossary", icon: FileText },
                  { id: "preview", label: "Multi-Modal Data Preview", icon: Eye },
                  {
                    id: "versions",
                    label: `Version Lineage (${detail.versions?.length || 1})`,
                    icon: History,
                  },
                ].map((t) => {
                  const Icon = t.icon;
                  return (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setActiveTab(t.id as any)}
                      className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                        activeTab === t.id
                          ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/50"
                          : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5" />
                      {t.label}
                    </button>
                  );
                })}
              </div>

              {/* TAB 1: SEMANTIC CONTEXT & GLOSSARY EDITOR */}
              {activeTab === "semantics" && (
                <div className="space-y-4">
                  <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/15 p-3 text-xs text-emerald-200">
                    Everything saved below is automatically injected into the Concierge LLM system prompt whenever you reference{" "}
                    <code className="font-mono font-bold text-emerald-300">@{detail.slug}</code> in chat or click{" "}
                    <strong>Open in Workbench</strong>.
                  </div>

                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <div>
                      <label className="block text-[11px] font-medium text-slate-400">
                        Display Name
                      </label>
                      <input
                        type="text"
                        value={editName}
                        onChange={(e) => setEditName(e.target.value)}
                        className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs text-white"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-medium text-slate-400">
                        @Chat Handle (slug)
                      </label>
                      <input
                        type="text"
                        value={editSlug}
                        onChange={(e) => setEditSlug(e.target.value)}
                        className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 font-mono text-xs text-emerald-300"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-medium text-slate-400">
                        Default Target Column
                      </label>
                      <input
                        type="text"
                        value={editTarget}
                        onChange={(e) => setEditTarget(e.target.value)}
                        placeholder="e.g. account_default"
                        className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 font-mono text-xs text-amber-300"
                      />
                    </div>
                  </div>

                  <div>
                    <label className="block text-[11px] font-medium text-slate-400">
                      Business Description (What does this dataset represent?)
                    </label>
                    <textarea
                      rows={3}
                      value={editDesc}
                      onChange={(e) => setEditDesc(e.target.value)}
                      placeholder="Describe the tables, sensors, spatial resolution, or business process..."
                      className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-900 p-3 text-xs text-slate-100"
                    />
                  </div>

                  <div>
                    <label className="block text-[11px] font-medium text-slate-400">
                      Mandatory Business Rules &amp; Caveats for the Concierge LLM
                    </label>
                    <textarea
                      rows={3}
                      value={editRules}
                      onChange={(e) => setEditRules(e.target.value)}
                      placeholder="e.g. Exclude sandbox rows where status='test'; values are in net USD excluding VAT; flag probabilities >= 0.75..."
                      className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-900 p-3 text-xs text-slate-100"
                    />
                  </div>

                  <div>
                    <label className="block text-[11px] font-medium text-slate-400">
                      Column / Table Glossary (One <code>column_name: meaning</code> per line)
                    </label>
                    <textarea
                      rows={4}
                      value={editGlossaryText}
                      onChange={(e) => setEditGlossaryText(e.target.value)}
                      placeholder={"account_default: 1 if customer defaulted within 90 days\nevidence_rejected: 1 if chargeback dispute evidence failed"}
                      className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-900 p-3 font-mono text-xs text-slate-200"
                    />
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-1 items-center gap-2">
                      <Tag className="h-3.5 w-3.5 text-slate-400" />
                      <input
                        type="text"
                        value={editTags}
                        onChange={(e) => setEditTags(e.target.value)}
                        placeholder="Comma-separated tags (e.g. finance, q4, relational)"
                        className="w-full rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
                      />
                    </div>

                    <button
                      type="button"
                      onClick={handleSaveSemantics}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
                    >
                      <Save className="h-3.5 w-3.5" />
                      Save Semantic Metadata
                    </button>
                  </div>
                </div>
              )}

              {/* TAB 2: MULTI-MODAL PREVIEW */}
              {activeTab === "preview" && (
                <div className="space-y-4">
                  {!preview ? (
                    <div className="text-xs text-slate-400">Loading preview from object store...</div>
                  ) : preview.preview_kind === "tabular" ? (
                    <div className="overflow-hidden rounded-xl border border-slate-800">
                      <div className="bg-slate-900 px-3 py-2 text-xs text-slate-300">
                        DuckDB Preview · {preview.total_rows?.toLocaleString()} total rows ×{" "}
                        {preview.columns?.length} columns
                      </div>
                      <div className="max-h-96 overflow-auto">
                        <table className="w-full text-left text-xs text-slate-300">
                          <thead className="sticky top-0 bg-slate-900 font-mono text-[10px] text-slate-400">
                            <tr>
                              {(preview.columns || []).map((c: any) => (
                                <th key={c.name} className="whitespace-nowrap px-3 py-1.5">
                                  {c.name} <span className="text-slate-600">({c.dtype})</span>
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/70 font-mono text-[11px]">
                            {(preview.rows || []).map((r: any, idx: number) => (
                              <tr key={idx} className="hover:bg-slate-900/50">
                                {(preview.columns || []).map((c: any) => (
                                  <td key={c.name} className="whitespace-nowrap px-3 py-1.5">
                                    {r[c.name] === null || r[c.name] === undefined
                                      ? "null"
                                      : String(r[c.name])}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  ) : preview.preview_kind === "relational" ? (
                    <div className="space-y-3">
                      {(preview.tables || []).map((t: any) => (
                        <div
                          key={t.table_name}
                          className="rounded-xl border border-slate-800 bg-slate-900/60 p-3"
                        >
                          <div className="flex items-center justify-between font-mono text-xs">
                            <span className="font-semibold text-pink-300">{t.table_name}</span>
                            <span className="text-slate-400">
                              {t.row_count?.toLocaleString()} rows · {t.columns?.length} cols
                            </span>
                          </div>
                          <div className="mt-1.5 font-mono text-[11px] text-slate-400">
                            Columns: {(t.columns || []).join(", ")}
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : preview.preview_kind === "eo_spectral" ? (
                    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                      {preview.preview_image_uri && (
                        <div className="flex flex-col items-center rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                          <img
                            src={getRawArtifactUrl(preview.preview_image_uri)}
                            alt="SWIR/NIR False-Color Preview"
                            className="h-56 w-56 rounded-lg object-contain"
                          />
                          <span className="mt-2 font-mono text-[11px] text-lime-300">
                            SWIR2 / Narrow-NIR / Red Composite · Shape{" "}
                            {JSON.stringify(preview.tensor_shape)} ({preview.dtype})
                          </span>
                        </div>
                      )}
                      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                        <div className="mb-2 text-xs font-semibold text-slate-200">
                          16-Bit Reflectance Band Distribution (Latest Pass)
                        </div>
                        <table className="w-full font-mono text-xs text-slate-300">
                          <thead className="text-[10px] text-slate-500">
                            <tr>
                              <th className="py-1 text-left">Band</th>
                              <th className="py-1 text-right">Min</th>
                              <th className="py-1 text-right">Median</th>
                              <th className="py-1 text-right">Max</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/70">
                            {(preview.band_stats || []).map((b: any) => (
                              <tr key={b.band}>
                                <td className="py-1.5 text-amber-300">{b.band}</td>
                                <td className="py-1.5 text-right">{b.min}</td>
                                <td className="py-1.5 text-right">{b.median}</td>
                                <td className="py-1.5 text-right">{b.max}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  ) : preview.preview_kind === "image" ? (
                    <div className="flex flex-col items-center rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                      <img
                        src={getRawArtifactUrl(preview.preview_image_uri)}
                        alt={detail.display_name}
                        className="max-h-80 rounded-lg object-contain"
                      />
                      <div className="mt-2 font-mono text-xs text-slate-400">
                        {preview.width} × {preview.height} px ({preview.mode})
                      </div>
                    </div>
                  ) : (
                    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 font-mono text-xs text-slate-300">
                      Document: {preview.filename} ({formatBytes(preview.byte_size)}) — ready for IBM Docling table extraction.
                    </div>
                  )}
                </div>
              )}

              {/* TAB 3: VERSION HISTORY & ROLLBACK */}
              {activeTab === "versions" && (
                <div className="space-y-2.5">
                  {(detail.versions || []).map((v) => {
                    const isCurrent = v.version_num === detail.active_version;
                    return (
                      <div
                        key={v.version_id}
                        className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/60 p-3 text-xs"
                      >
                        <div>
                          <div className="flex items-center gap-2 font-mono">
                            <span className="font-bold text-cyan-300">v{v.version_num}</span>
                            <span className="text-slate-200">{v.filename}</span>
                            <span className="text-slate-500">{formatBytes(v.byte_size)}</span>
                            {isCurrent && (
                              <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                                ACTIVE
                              </span>
                            )}
                          </div>
                          <div className="mt-1 text-[11px] text-slate-400">
                            {v.notes || "Snapshot"} · SHA256 {v.content_sha256.slice(0, 12)}…
                          </div>
                        </div>

                        {!isCurrent && (
                          <button
                            type="button"
                            onClick={() => handleActivateVersion(v.version_num)}
                            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1 text-[11px] text-slate-200 hover:border-emerald-500"
                          >
                            Rollback to v{v.version_num}
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Upload Dataset Modal */}
      {showUploadModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <form
            onSubmit={handleCreateUpload}
            className="w-full max-w-lg space-y-3.5 rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-white">
                Register Dataset in Cloud-Agnostic Data Hub
              </h3>
              <button
                type="button"
                onClick={() => setShowUploadModal(false)}
                className="text-xs text-slate-400 hover:text-white"
              >
                Close
              </button>
            </div>

            <div>
              <label className="block text-[11px] text-slate-400">
                File (.csv, .parquet, .zip, .sqlite, .pdf, .png, .jpg, .tif, .npz)
              </label>
              <input
                type="file"
                required
                onChange={(e) => {
                  const f = e.target.files?.[0] || null;
                  setUpFile(f);
                  if (f && !upName) setUpName(f.name.replace(/\.[^.]+$/, ""));
                }}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-xs text-slate-200"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-[11px] text-slate-400">Display Name</label>
                <input
                  type="text"
                  value={upName}
                  onChange={(e) => setUpName(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white"
                />
              </div>
              <div>
                <label className="block text-[11px] text-slate-400">
                  Default Target Column (optional)
                </label>
                <input
                  type="text"
                  value={upTarget}
                  onChange={(e) => setUpTarget(e.target.value)}
                  placeholder="e.g. churn_flag"
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-amber-300"
                />
              </div>
            </div>

            <div>
              <label className="block text-[11px] text-slate-400">
                Semantic Business Description (Passed to LLM)
              </label>
              <textarea
                rows={2}
                value={upDesc}
                onChange={(e) => setUpDesc(e.target.value)}
                placeholder="Explain what entities, sensors, or tables this file contains..."
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-xs text-white"
              />
            </div>

            <div>
              <label className="block text-[11px] text-slate-400">
                Business Rules &amp; Filtering Caveats (Passed to LLM)
              </label>
              <textarea
                rows={2}
                value={upRules}
                onChange={(e) => setUpRules(e.target.value)}
                placeholder="Any domain rules, unit definitions, or thresholds..."
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-xs text-white"
              />
            </div>

            <div>
              <label className="block text-[11px] text-slate-400">Tags (comma-separated)</label>
              <input
                type="text"
                value={upTags}
                onChange={(e) => setUpTags(e.target.value)}
                placeholder="production, finance, relational"
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white"
              />
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setShowUploadModal(false)}
                className="rounded-xl border border-slate-700 px-4 py-2 text-xs text-slate-300"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                <Plus className="h-3.5 w-3.5" />
                Upload &amp; Profile v1
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
