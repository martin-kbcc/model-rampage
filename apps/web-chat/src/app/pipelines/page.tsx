"use client";

import React, { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  CheckCircle2,
  Copy,
  Download,
  GitBranch,
  Globe,
  KeyRound,
  Play,
  Plus,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
} from "lucide-react";
import {
  ApiDeploymentRecord,
  CatalogDataset,
  DriftEventRecord,
  GATEWAY_URL,
  PipelineRecord,
  PipelineStepSpec,
  SavedPredictorRecord,
  createApiDeployment,
  createPipelineApi,
  deleteDeploymentApi,
  deletePipelineApi,
  fetchAllPredictors,
  fetchCatalogDatasets,
  fetchPipelinesBundle,
  getCsvDownloadUrl,
  invokeLiveServeRows,
  rotateDeploymentKeyApi,
  runPipelineApi,
  seedDemoPipelines,
} from "@/lib/api";

const SPECIALIST_CHOICES = [
  { id: "svc-causal", label: "Causal Promo & Discount Uplift Scorer (CSV)" },
  { id: "svc-optimizer", label: "Optimal Budget & Order Solver (CSV)" },
  { id: "svc-forecasting", label: "Sales & Demand Forecaster (CSV)" },
  { id: "svc-tabular", label: "Spreadsheet Outcome & Risk Scorer (CSV)" },
  { id: "svc-relational", label: "Multi-File Linked Company Scorer (.zip)" },
  { id: "svc-documents", label: "PDF / Invoice Table Extractor (.pdf/.docx)" },
  { id: "svc-rag", label: "Private Knowledge & Contract Citation Q&A (.md/.txt/.pdf/.zip)" },
  { id: "svc-coder", label: "Private Software & Data Engineering Studio (.zip/.py/.sql/.ts)" },
  { id: "svc-vision-segment", label: "Photo Object Counter & Area Measurer (.jpg/.png/.zip)" },
  { id: "svc-vision-anomaly", label: "Visual Defect & Damage Inspector (.jpg/.png/.zip)" },
  { id: "svc-video-track", label: "Video Throughput & Wait-Time Tracker (.mp4)" },
  { id: "svc-audio", label: "Call Transcription & Sound Fault Inspector (.wav/.mp3)" },
  { id: "svc-telemetry", label: "Operational Incident Root-Cause Scanner (CSV)" },
];

export default function AutomationsAndLiveApisPage() {
  const router = useRouter();
  const [activeTab, setActiveTab] = useState<"workflows" | "apis" | "drift">("workflows");

  const [pipelines, setPipelines] = useState<PipelineRecord[]>([]);
  const [deployments, setDeployments] = useState<ApiDeploymentRecord[]>([]);
  const [driftEvents, setDriftEvents] = useState<DriftEventRecord[]>([]);
  const [predictors, setPredictors] = useState<SavedPredictorRecord[]>([]);
  const [datasets, setDatasets] = useState<CatalogDataset[]>([]);

  const [busy, setBusy] = useState<string | null>(null);
  const [freshKeys, setFreshKeys] = useState<Record<string, string>>({});
  const [lastRunBanner, setLastRunBanner] = useState<any | null>(null);

  // Live API Interactive Sandbox state
  const [sandboxDep, setSandboxDep] = useState<ApiDeploymentRecord | null>(null);
  const [sandboxKey, setSandboxKey] = useState<string>("");
  const [sandboxResult, setSandboxResult] = useState<any | null>(null);

  // Create Multi-Step Workflow Modal state
  const [showBuilder, setShowBuilder] = useState<boolean>(false);
  const [wfName, setWfName] = useState<string>("");
  const [wfDesc, setWfDesc] = useState<string>("");
  const [wfSchedule, setWfSchedule] = useState<string>("Weekly · Monday 07:00 AM");
  const [wfDefaultUri, setWfDefaultUri] = useState<string>("");
  const [step1Mode, setStep1Mode] = useState<"specialist" | "saved_predictor">("specialist");
  const [step1Service, setStep1Service] = useState<string>("svc-optimizer");
  const [step1Predictor, setStep1Predictor] = useState<string>("");
  const [includeSqlStep, setIncludeSqlStep] = useState<boolean>(true);
  const [step2Sql, setStep2Sql] = useState<string>(
    "SELECT * FROM dataset LIMIT 100",
  );

  // Create Live API Modal state
  const [showApiModal, setShowApiModal] = useState<boolean>(false);
  const [apiTargetType, setApiTargetType] = useState<"predictor" | "pipeline">("predictor");
  const [apiTargetRef, setApiTargetRef] = useState<string>("");
  const [apiName, setApiName] = useState<string>("");

  const reloadAll = async () => {
    try {
      const [bundle, preds, dsets] = await Promise.all([
        fetchPipelinesBundle(),
        fetchAllPredictors(),
        fetchCatalogDatasets(),
      ]);
      setPipelines(bundle.pipelines || []);
      setDeployments(bundle.deployments || []);
      setDriftEvents(bundle.drift_events || []);
      setPredictors(preds.predictors || []);
      setDatasets(dsets || []);
    } catch {}
  };

  useEffect(() => {
    reloadAll();
  }, []);

  const handleSeedAutomations = async () => {
    setBusy("Seeding 2 ready-to-run Multi-Step Business Automations...");
    try {
      await seedDemoPipelines();
      await reloadAll();
    } catch (err: any) {
      alert(err?.message || "Failed to seed automations");
    } finally {
      setBusy(null);
    }
  };

  const handleRunWorkflow = async (pip: PipelineRecord) => {
    setBusy(`Running ${pip.steps.length}-step workflow @${pip.slug}...`);
    try {
      const res = await runPipelineApi(pip.pipeline_id);
      setLastRunBanner(res);
      await reloadAll();
    } catch (err: any) {
      alert(err?.message || "Workflow run failed");
    } finally {
      setBusy(null);
    }
  };

  const handlePublishQuickApi = async (
    targetType: "predictor" | "pipeline",
    slugOrId: string,
    title: string,
  ) => {
    setBusy(`Publishing authenticated Live API for ${title}...`);
    try {
      const dep = await createApiDeployment({
        target_type: targetType,
        target_id_or_slug: slugOrId,
        display_name: `${title} API`,
      });
      if (dep.api_key) {
        setFreshKeys((prev) => ({ ...prev, [dep.deployment_id]: dep.api_key! }));
        setSandboxDep(dep);
        setSandboxKey(dep.api_key);
      }
      setActiveTab("apis");
      await reloadAll();
    } catch (err: any) {
      alert(err?.message || "Failed to publish API");
    } finally {
      setBusy(null);
    }
  };

  const handleCreateWorkflow = async (e: React.FormEvent) => {
    e.preventDefault();
    const steps: PipelineStepSpec[] = [];
    if (step1Mode === "specialist") {
      steps.push({
        step_type: "specialist",
        name: `Run ${step1Service}`,
        service_id: step1Service,
      });
    } else {
      if (!step1Predictor) {
        alert("Select a Saved Predictor for Step 1.");
        return;
      }
      steps.push({
        step_type: "saved_predictor",
        name: `Score & Check Drift (@${step1Predictor})`,
        predictor_slug: step1Predictor,
      });
    }
    if (includeSqlStep && step2Sql.trim()) {
      steps.push({
        step_type: "sql_transform",
        name: "Filter & Format Final Table",
        sql_query: step2Sql.trim(),
      });
    }
    setBusy("Saving multi-step workflow...");
    try {
      await createPipelineApi({
        display_name: wfName || "Custom Business Workflow",
        description: wfDesc,
        schedule_label: wfSchedule,
        default_input_uri: wfDefaultUri || undefined,
        steps,
      });
      setShowBuilder(false);
      setWfName("");
      setWfDesc("");
      await reloadAll();
    } catch (err: any) {
      alert(err?.message || "Failed to create workflow");
    } finally {
      setBusy(null);
    }
  };

  const handleCreateApiFromModal = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!apiTargetRef) {
      alert("Choose a Saved Predictor or Automation to publish.");
      return;
    }
    await handlePublishQuickApi(apiTargetType, apiTargetRef, apiName || apiTargetRef);
    setShowApiModal(false);
  };

  const handleSimulateLiveCall = async (dep: ApiDeploymentRecord, injectShift: boolean) => {
    let keyToUse =
      (sandboxDep?.deployment_id === dep.deployment_id && sandboxKey) ||
      freshKeys[dep.deployment_id];
    if (!keyToUse) {
      const rotated = await rotateDeploymentKeyApi(dep.deployment_id);
      keyToUse = rotated.api_key!;
      setFreshKeys((prev) => ({ ...prev, [dep.deployment_id]: keyToUse }));
    }
    setSandboxDep(dep);
    setSandboxKey(keyToUse);
    setBusy(
      injectShift
        ? "Sending 10x shifted test batch to trigger Data Drift Shield..."
        : "Sending normal live webhook batch to /v1/serve...",
    );
    try {
      const sampleRows = injectShift
        ? [
            { account_id: "SHIFT_01", monthly_spend_usd: 14500, support_tickets_90d: 45, late_invoices: 18 },
            { account_id: "SHIFT_02", monthly_spend_usd: 18200, support_tickets_90d: 52, late_invoices: 22 },
            { account_id: "SHIFT_03", monthly_spend_usd: 16100, support_tickets_90d: 39, late_invoices: 15 },
            { account_id: "SHIFT_04", monthly_spend_usd: 19800, support_tickets_90d: 61, late_invoices: 25 },
          ]
        : [
            { account_id: "LIVE_01", monthly_spend_usd: 1250, support_tickets_90d: 1, late_invoices: 0 },
            { account_id: "LIVE_02", monthly_spend_usd: 1480, support_tickets_90d: 7, late_invoices: 3 },
            { account_id: "LIVE_03", monthly_spend_usd: 1690, support_tickets_90d: 2, late_invoices: 0 },
            { account_id: "LIVE_04", monthly_spend_usd: 1120, support_tickets_90d: 8, late_invoices: 4 },
          ];
      const res = await invokeLiveServeRows(dep.slug, keyToUse, sampleRows);
      setSandboxResult(res);
      await reloadAll();
    } catch (err: any) {
      alert(err?.message || "Live API test failed");
    } finally {
      setBusy(null);
    }
  };

  const handleOpenOutputInWorkbench = (title: string, slug: string, outUri?: string | null, cvUri?: string | null) => {
    if (!outUri) return;
    sessionStorage.setItem(
      "rampage_selected_catalog_dataset",
      JSON.stringify({
        dataset_id: slug,
        slug,
        display_name: title,
        uri: outUri,
        filename: "automation_output.parquet",
        profile: null,
        description: `Output table generated by automation @${slug}.`,
        business_rules: "Query this output table directly with query_dataset_sql.",
        canvas_payload_uri: cvUri,
      }),
    );
    router.push(`/workbench?dataset=${encodeURIComponent(slug)}`);
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto bg-slate-950 p-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-cyan-400">
            <GitBranch className="h-4 w-4" />
            Multi-Step Business Automations, 1-Click Live APIs &amp; Data Drift Shield
          </div>
          <h1 className="mt-1 text-xl font-bold text-white">
            Automate Repeatable Workflows &amp; Connect External Tools
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {busy && (
            <span className="animate-pulse rounded-lg bg-cyan-500/15 px-3 py-1.5 text-xs text-cyan-300">
              {busy}
            </span>
          )}
          <button
            type="button"
            onClick={reloadAll}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200 hover:border-cyan-500"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
          <button
            type="button"
            onClick={handleSeedAutomations}
            className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-950/30 px-3.5 py-2 text-xs font-semibold text-emerald-200 hover:bg-emerald-900/50"
          >
            <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
            + Seed 2 Business Automations
          </button>
        </div>
      </div>

      {/* 3-Tab Bar */}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setActiveTab("workflows")}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-bold transition ${
              activeTab === "workflows"
                ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/50"
                : "bg-slate-900 text-slate-400 hover:text-slate-200"
            }`}
          >
            <GitBranch className="h-4 w-4 text-emerald-400" />
            1. Multi-Step Workflows ({pipelines.length})
          </button>

          <button
            type="button"
            onClick={() => setActiveTab("apis")}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-bold transition ${
              activeTab === "apis"
                ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/50"
                : "bg-slate-900 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Globe className="h-4 w-4 text-cyan-400" />
            2. Live Integration APIs ({deployments.length})
          </button>

          <button
            type="button"
            onClick={() => setActiveTab("drift")}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-bold transition ${
              activeTab === "drift"
                ? "bg-amber-500/20 text-amber-200 ring-1 ring-amber-500/50"
                : "bg-slate-900 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Activity className="h-4 w-4 text-amber-400" />
            3. Data Health &amp; Drift Shield ({driftEvents.length})
          </button>
        </div>

        {activeTab === "workflows" && (
          <button
            type="button"
            onClick={() => {
              if (!step1Predictor && predictors[0]) setStep1Predictor(predictors[0].slug);
              if (!wfDefaultUri && datasets[0]) setWfDefaultUri(datasets[0].active_uri);
              setShowBuilder(true);
            }}
            className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
          >
            <Plus className="h-3.5 w-3.5" />
            New Multi-Step Workflow
          </button>
        )}

        {activeTab === "apis" && (
          <button
            type="button"
            onClick={() => {
              if (predictors[0]) {
                setApiTargetType("predictor");
                setApiTargetRef(predictors[0].slug);
              } else if (pipelines[0]) {
                setApiTargetType("pipeline");
                setApiTargetRef(pipelines[0].slug);
              }
              setShowApiModal(true);
            }}
            className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500"
          >
            <KeyRound className="h-3.5 w-3.5" />
            Publish New Live API
          </button>
        )}
      </div>

      {/* Latest Run Toast */}
      {lastRunBanner && (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/40 bg-emerald-950/20 px-4 py-3 text-xs">
          <div>
            <span className="font-bold text-emerald-300">
              Workflow @{lastRunBanner.pipeline_slug} {lastRunBanner.status.toUpperCase()} in{" "}
              {lastRunBanner.total_execution_ms} ms
            </span>
            {lastRunBanner.drift_report && (
              <div className="mt-0.5 text-slate-300">{lastRunBanner.drift_report.headline}</div>
            )}
          </div>
          {lastRunBanner.final_output_uri && (
            <div className="flex items-center gap-2">
              <a
                href={getCsvDownloadUrl(lastRunBanner.final_output_uri)}
                className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 font-semibold text-white hover:bg-emerald-500"
              >
                <Download className="h-3.5 w-3.5" />
                Download Final CSV
              </a>
              <button
                type="button"
                onClick={() =>
                  handleOpenOutputInWorkbench(
                    `@${lastRunBanner.pipeline_slug} Output`,
                    lastRunBanner.pipeline_slug,
                    lastRunBanner.final_output_uri,
                    lastRunBanner.final_canvas_uri,
                  )
                }
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-200 hover:border-emerald-400"
              >
                Inspect in Workbench
                <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      )}

      {/* TAB 1: MULTI-STEP WORKFLOWS */}
      {activeTab === "workflows" && (
        <div className="mt-5 space-y-4">
          {pipelines.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-800 p-10 text-center">
              <div className="text-sm font-semibold text-slate-200">
                No Multi-Step Workflows saved yet
              </div>
              <p className="mx-auto mt-1 max-w-lg text-xs text-slate-500">
                Click <strong>+ Seed 2 Business Automations</strong> in the top-right to load ready-to-run workflows (Optimal Budget Plan → Active Purchase Order CSV, and Weekly Customer Churn + Drift Shield → Priority Call List).
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {pipelines.map((pip) => (
                <div
                  key={pip.pipeline_id}
                  className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/60 p-5"
                >
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="text-base font-bold text-white">{pip.display_name}</div>
                        <div className="mt-1 flex flex-wrap items-center gap-2 font-mono text-[11px]">
                          <span className="text-emerald-400">@{pip.slug}</span>
                          <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-cyan-300">
                            {pip.schedule_label}
                          </span>
                          <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-300">
                            {pip.total_runs} run(s)
                          </span>
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={async () => {
                          if (confirm(`Delete automation @${pip.slug}?`)) {
                            await deletePipelineApi(pip.pipeline_id);
                            await reloadAll();
                          }
                        }}
                        className="rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:border-rose-800 hover:text-rose-300"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    {pip.description && (
                      <p className="mt-2.5 text-xs text-slate-400">{pip.description}</p>
                    )}

                    {/* Visual Step Chain */}
                    <div className="mt-3.5 flex flex-wrap items-center gap-2 rounded-xl border border-slate-800/90 bg-slate-950/75 p-3">
                      {pip.steps.map((st, idx) => (
                        <React.Fragment key={idx}>
                          <div className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-[11px]">
                            <div className="font-mono text-[9px] uppercase text-cyan-400">
                              Step {idx + 1} · {st.step_type.replace("_", " ")}
                            </div>
                            <div className="font-semibold text-slate-100">{st.name}</div>
                          </div>
                          {idx < pip.steps.length - 1 && (
                            <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-500" />
                          )}
                        </React.Fragment>
                      ))}
                    </div>
                  </div>

                  <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => handleRunWorkflow(pip)}
                        className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                      >
                        <Play className="h-3.5 w-3.5 fill-current" />
                        Run Now
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          handlePublishQuickApi("pipeline", pip.pipeline_id, pip.display_name)
                        }
                        className="inline-flex items-center gap-1 rounded-xl border border-cyan-500/40 bg-cyan-950/30 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-900/50"
                      >
                        <KeyRound className="h-3.5 w-3.5 text-cyan-400" />
                        Publish Live API
                      </button>
                    </div>

                    {pip.last_output_uri && (
                      <div className="flex items-center gap-1.5">
                        <a
                          href={getCsvDownloadUrl(pip.last_output_uri)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] text-slate-200 hover:border-emerald-500"
                        >
                          <Download className="h-3 w-3" />
                          CSV
                        </a>
                        <button
                          type="button"
                          onClick={() =>
                            handleOpenOutputInWorkbench(
                              pip.display_name,
                              pip.slug,
                              pip.last_output_uri,
                              pip.last_canvas_uri,
                            )
                          }
                          className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-950/30 px-2.5 py-1 text-[11px] font-medium text-emerald-300"
                        >
                          Inspect
                          <ArrowUpRight className="h-3 w-3" />
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* TAB 2: 1-CLICK LIVE INTEGRATION APIs (/v1/serve/{slug}) */}
      {activeTab === "apis" && (
        <div className="mt-5 space-y-4">
          <div className="rounded-xl border border-cyan-500/25 bg-cyan-950/15 p-3.5 text-xs text-slate-300">
            <strong className="text-cyan-300">Connect Excel, Zapier, Make, or Your ERP:</strong>{" "}
            Every published link below accepts either direct spreadsheet file uploads or JSON rows protected by its private{" "}
            <code className="text-cyan-300">rk_live_...</code> key—and automatically runs the <strong>Data Drift Shield</strong> on every call.
          </div>

          {deployments.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-800 p-10 text-center text-xs text-slate-500">
              No Live Integration APIs published yet. Click <strong>Publish Live API</strong> on any Workflow in Tab 1 (or click <strong>Publish New Live API</strong> above).
            </div>
          ) : (
            <div className="space-y-4">
              {deployments.map((dep) => {
                const revealedKey = freshKeys[dep.deployment_id];
                const fullUrl = `${GATEWAY_URL}${dep.endpoint_path}`;
                const curlSnippet = `curl -X POST "${fullUrl}?format=csv" \\\n  -H "X-Rampage-Key: ${
                  revealedKey || dep.api_key_prefix
                }" \\\n  -F "file=@monday_batch.csv" -o scored_results.csv`;

                return (
                  <div
                    key={dep.deployment_id}
                    className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="text-base font-bold text-white">{dep.display_name}</span>
                          <span className="rounded-full bg-emerald-500/20 px-2.5 py-0.5 font-mono text-[10px] font-bold text-emerald-300">
                            ACTIVE
                          </span>
                        </div>
                        <div className="mt-1 font-mono text-xs text-cyan-300">POST {fullUrl}</div>
                        <div className="mt-1 text-[11px] text-slate-400">
                          Target: {dep.target_type} <strong>@{dep.target_slug}</strong> · Calls:{" "}
                          <strong>{dep.total_requests}</strong> · Avg Latency:{" "}
                          <strong>{dep.avg_latency_ms} ms</strong> · Drift Warnings:{" "}
                          <strong className={dep.drift_alert_count > 0 ? "text-amber-300" : "text-emerald-300"}>
                            {dep.drift_alert_count}
                          </strong>
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          onClick={() => handleSimulateLiveCall(dep, false)}
                          className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                        >
                          <Play className="h-3.5 w-3.5 fill-current" />
                          Test Normal Batch
                        </button>
                        {dep.target_type === "predictor" ||
                        dep.target_slug.includes("retention") ? (
                          <button
                            type="button"
                            onClick={() => handleSimulateLiveCall(dep, true)}
                            className="inline-flex items-center gap-1.5 rounded-xl border border-amber-500/50 bg-amber-950/30 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-900/50"
                          >
                            <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                            Simulate Shifted Batch (Drift Test)
                          </button>
                        ) : null}
                        <button
                          type="button"
                          onClick={async () => {
                            const rot = await rotateDeploymentKeyApi(dep.deployment_id);
                            if (rot.api_key) {
                              setFreshKeys((prev) => ({
                                ...prev,
                                [dep.deployment_id]: rot.api_key!,
                              }));
                            }
                            await reloadAll();
                          }}
                          className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-200 hover:border-cyan-400"
                        >
                          Rotate Key
                        </button>
                        <button
                          type="button"
                          onClick={async () => {
                            if (confirm(`Revoke and delete endpoint ${dep.endpoint_path}?`)) {
                              await deleteDeploymentApi(dep.deployment_id);
                              await reloadAll();
                            }
                          }}
                          className="rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:text-rose-300"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>

                    {revealedKey && (
                      <div className="mt-3 flex items-center justify-between gap-2 rounded-xl border border-amber-500/40 bg-amber-950/25 px-3.5 py-2 font-mono text-xs text-amber-200">
                        <span className="truncate">
                          Active Secret Key: <strong>{revealedKey}</strong>
                        </span>
                        <button
                          type="button"
                          onClick={() => navigator.clipboard.writeText(revealedKey)}
                          className="inline-flex shrink-0 items-center gap-1 rounded bg-amber-500/20 px-2 py-1 text-[11px] hover:bg-amber-500/35"
                        >
                          <Copy className="h-3 w-3" />
                          Copy Key
                        </button>
                      </div>
                    )}

                    <pre className="mt-3 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] text-slate-300">
                      {curlSnippet}
                    </pre>
                  </div>
                );
              })}
            </div>
          )}

          {sandboxResult && (
            <div className="rounded-2xl border border-cyan-500/40 bg-slate-900/80 p-4 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-bold text-white">
                  Live API Response · /{sandboxResult.endpoint} ({sandboxResult.execution_time_ms}{" "}
                  ms · {sandboxResult.rows_count} rows)
                </span>
                {sandboxResult.drift_report && (
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-mono text-[11px] font-bold ${
                      sandboxResult.drift_report.status === "healthy"
                        ? "bg-emerald-500/20 text-emerald-300"
                        : "bg-rose-500/20 text-rose-300"
                    }`}
                  >
                    {sandboxResult.drift_report.status === "healthy" ? (
                      <ShieldCheck className="h-3.5 w-3.5" />
                    ) : (
                      <ShieldAlert className="h-3.5 w-3.5" />
                    )}
                    {sandboxResult.drift_report.status.toUpperCase()} (PSI{" "}
                    {sandboxResult.drift_report.max_psi})
                  </span>
                )}
              </div>
              {sandboxResult.drift_report && (
                <p className="mt-1.5 text-slate-300">{sandboxResult.drift_report.headline}</p>
              )}
              <pre className="mt-2.5 max-h-48 overflow-auto rounded-xl bg-slate-950 p-3 font-mono text-[11px] text-emerald-300">
                {JSON.stringify(sandboxResult.rows?.slice(0, 5), null, 2)}
              </pre>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: DATA HEALTH & DRIFT SHIELD AUDIT LOG */}
      {activeTab === "drift" && (
        <div className="mt-5 space-y-3">
          {driftEvents.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-800 p-10 text-center text-xs text-slate-500">
              No Data Health checks recorded yet. Run the <strong>Customer Churn Automation</strong> in Tab 1 or click <strong>Simulate Shifted Batch</strong> in Tab 2 to watch the Drift Shield inspect incoming columns!
            </div>
          ) : (
            driftEvents.map((ev) => {
              const healthy = ev.status === "healthy";
              return (
                <div
                  key={ev.event_id}
                  className={`rounded-2xl border p-4 ${
                    healthy
                      ? "border-slate-800 bg-slate-900/55"
                      : "border-rose-500/50 bg-rose-950/15"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      {healthy ? (
                        <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                      ) : (
                        <ShieldAlert className="h-4 w-4 text-rose-400" />
                      )}
                      <span className="font-mono text-xs font-bold text-white">
                        @{ev.source_slug} ({ev.source_type})
                      </span>
                      <span
                        className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase ${
                          healthy
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-rose-500/20 text-rose-300"
                        }`}
                      >
                        {ev.status.replace("_", " ")} · Max Shift {ev.max_psi}
                      </span>
                    </div>
                    <span className="font-mono text-[11px] text-slate-500">
                      {ev.created_at.slice(0, 19).replace("T", " ")}
                    </span>
                  </div>
                  <p className="mt-2 text-xs text-slate-200">{ev.headline}</p>
                </div>
              );
            })
          )}
        </div>
      )}

      {/* MODAL 1: NEW MULTI-STEP WORKFLOW BUILDER */}
      {showBuilder && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <form
            onSubmit={handleCreateWorkflow}
            className="w-full max-w-lg space-y-3.5 rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-white">Build Multi-Step Business Workflow</h3>
              <button
                type="button"
                onClick={() => setShowBuilder(false)}
                className="text-xs text-slate-400 hover:text-white"
              >
                Close
              </button>
            </div>

            <div>
              <label className="block text-[11px] text-slate-400">Workflow Name</label>
              <input
                type="text"
                required
                value={wfName}
                onChange={(e) => setWfName(e.target.value)}
                placeholder="e.g. Monthly Supplier Invoice Audit"
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-[11px] text-slate-400">Schedule Tag</label>
                <input
                  type="text"
                  value={wfSchedule}
                  onChange={(e) => setWfSchedule(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-cyan-300"
                />
              </div>
              <div>
                <label className="block text-[11px] text-slate-400">Default My Data File</label>
                <select
                  value={wfDefaultUri}
                  onChange={(e) => setWfDefaultUri(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white"
                >
                  <option value="">-- Supplied at Run Time --</option>
                  {datasets.map((d) => (
                    <option key={d.dataset_id} value={d.active_uri}>
                      @{d.slug} · {d.display_name}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-950 p-3 space-y-2.5">
              <div className="flex items-center justify-between text-xs font-semibold text-emerald-300">
                <span>Step 1 · AI Engine or Saved Predictor</span>
                <div className="flex gap-1.5">
                  <button
                    type="button"
                    onClick={() => setStep1Mode("specialist")}
                    className={`rounded px-2 py-0.5 text-[11px] ${
                      step1Mode === "specialist"
                        ? "bg-emerald-600 text-white"
                        : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    AI Capability
                  </button>
                  <button
                    type="button"
                    onClick={() => setStep1Mode("saved_predictor")}
                    className={`rounded px-2 py-0.5 text-[11px] ${
                      step1Mode === "saved_predictor"
                        ? "bg-emerald-600 text-white"
                        : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    Saved Predictor
                  </button>
                </div>
              </div>

              {step1Mode === "specialist" ? (
                <select
                  value={step1Service}
                  onChange={(e) => setStep1Service(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white"
                >
                  {SPECIALIST_CHOICES.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.label}
                    </option>
                  ))}
                </select>
              ) : (
                <select
                  value={step1Predictor}
                  onChange={(e) => setStep1Predictor(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white"
                >
                  <option value="">-- Choose Saved Predictor --</option>
                  {predictors.map((p) => (
                    <option key={p.predictor_id} value={p.slug}>
                      @{p.slug} · {p.display_name}
                    </option>
                  ))}
                </select>
              )}
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-950 p-3 space-y-2">
              <label className="flex items-center gap-2 text-xs font-semibold text-cyan-300">
                <input
                  type="checkbox"
                  checked={includeSqlStep}
                  onChange={(e) => setIncludeSqlStep(e.target.checked)}
                />
                Step 2 · Filter or Summarize Output Table (SQL)
              </label>
              {includeSqlStep && (
                <textarea
                  rows={2}
                  value={step2Sql}
                  onChange={(e) => setStep2Sql(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 p-2 font-mono text-xs text-amber-200"
                />
              )}
            </div>

            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setShowBuilder(false)}
                className="rounded-xl border border-slate-700 px-4 py-2 text-xs text-slate-300"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                Save Workflow
              </button>
            </div>
          </form>
        </div>
      )}

      {/* MODAL 2: PUBLISH LIVE INTEGRATION API */}
      {showApiModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <form
            onSubmit={handleCreateApiFromModal}
            className="w-full max-w-md space-y-3.5 rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl"
          >
            <h3 className="text-base font-bold text-white">Publish 1-Click Live Integration API</h3>

            <div>
              <label className="block text-[11px] text-slate-400">What Do You Want to Expose?</label>
              <select
                value={apiTargetType}
                onChange={(e) => {
                  const t = e.target.value as "predictor" | "pipeline";
                  setApiTargetType(t);
                  setApiTargetRef(
                    t === "predictor" ? predictors[0]?.slug || "" : pipelines[0]?.slug || "",
                  );
                }}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
              >
                <option value="predictor">Saved In-Context Predictor</option>
                <option value="pipeline">Multi-Step Workflow Automation</option>
              </select>
            </div>

            <div>
              <label className="block text-[11px] text-slate-400">Target Resource</label>
              <select
                value={apiTargetRef}
                onChange={(e) => setApiTargetRef(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
              >
                <option value="">-- Select Target --</option>
                {apiTargetType === "predictor"
                  ? predictors.map((p) => (
                      <option key={p.predictor_id} value={p.slug}>
                        @{p.slug} · {p.display_name}
                      </option>
                    ))
                  : pipelines.map((plItem) => (
                      <option key={plItem.pipeline_id} value={plItem.slug}>
                        @{plItem.slug} · {plItem.display_name}
                      </option>
                    ))}
              </select>
            </div>

            <div>
              <label className="block text-[11px] text-slate-400">Endpoint Label (optional)</label>
              <input
                type="text"
                value={apiName}
                onChange={(e) => setApiName(e.target.value)}
                placeholder="e.g. ERP Monday Churn Webhook"
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white"
              />
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setShowApiModal(false)}
                className="rounded-xl border border-slate-700 px-4 py-2 text-xs text-slate-300"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="rounded-xl bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500"
              >
                Generate API Key &amp; Endpoint
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
