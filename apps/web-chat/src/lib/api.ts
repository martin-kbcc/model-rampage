export type HardwareBracket = "cpu" | "gpu_entry_4gb" | "gpu_mid_12gb" | "gpu_pro_24gb";

export interface ColumnProfile {
  name: string;
  dtype: string;
  null_count: number;
  n_unique: number;
}

export interface DatasetProfile {
  artifact_uri: string;
  row_count: number;
  column_count: number;
  columns: ColumnProfile[];
  sample_rows: Record<string, unknown>[];
  suggested_domain: string;
}

export interface BacktestMetrics {
  metric_name: string;
  specialist_score: number;
  baseline_name: string;
  baseline_score: number;
  relative_improvement_pct: number;
}

export interface ToolRunRecord {
  service_id: string;
  request_id: string;
  status: string;
  execution_time_ms: number;
  output_artifact_uri?: string | null;
  canvas_payload_uri?: string | null;
  summary?: Record<string, any> | null;
  warnings: string[];
  error_message?: string | null;
}

export interface ChatTurnResponse {
  thread_id: string;
  reply: string;
  active_artifact_uri?: string | null;
  tool_runs: ToolRunRecord[];
  active_canvas_uri?: string | null;
  active_output_uri?: string | null;
}

export interface ThreadSummary {
  thread_id: string;
  title: string;
  active_artifact_uri?: string | null;
  active_canvas_uri?: string | null;
  active_output_uri?: string | null;
  created_at: string;
  updated_at: string;
}

export interface PersistedUiMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  createdAt: string;
  attachedFilename?: string | null;
  attachedProfile?: DatasetProfile | null;
  toolRuns?: ToolRunRecord[];
}

export interface ThreadDetail extends ThreadSummary {
  messages: PersistedUiMessage[];
}

export interface ServiceStatus {
  service_id: string;
  display_name: string;
  domain: string;
  status: "online" | "offline";
  models?: string[];
}

export interface ForecastCanvasPayload {
  chart_type: "forecast_fan";
  model_used: string;
  target_column: string;
  frequency: string;
  horizon: number;
  backtest: BacktestMetrics;
  series: {
    series_id: string;
    history: { timestamp: string; value: number }[];
    forecast: { timestamp: string; p10: number; p50: number; p90: number }[];
  }[];
}

export interface TabularCanvasPayload {
  chart_type: "tabular_insights";
  model_used: string;
  problem_type: "binary" | "multiclass" | "regression";
  target_column: string;
  validation_metric: BacktestMetrics;
  leakage_columns_dropped: string[];
  top_drivers: { feature: string; importance: number }[];
  prediction_distribution: Record<string, number>;
  preview_rows: Record<string, unknown>[];
}

export interface ExtractedCanvasTable {
  table_index: number;
  page_number: number;
  row_count: number;
  column_count: number;
  columns: string[];
  dtypes: Record<string, string>;
  parquet_uri: string;
  preview_rows: Record<string, unknown>[];
}

export interface DocumentCanvasPayload {
  chart_type: "document_extraction";
  model_used: string;
  page_count: number;
  tables_extracted: number;
  primary_table_index?: number | null;
  primary_table_uri?: number | string | null;
  markdown_uri?: string | null;
  markdown_preview: string;
  tables: ExtractedCanvasTable[];
}

export type CanvasPayload = ForecastCanvasPayload | TabularCanvasPayload | DocumentCanvasPayload;

const GATEWAY_URL = process.env.NEXT_PUBLIC_GATEWAY_URL || "http://localhost:8080";

export async function fetchHealth(): Promise<ServiceStatus[]> {
  try {
    const res = await fetch(`${GATEWAY_URL}/healthz`, { cache: "no-store" });
    if (!res.ok) return [];
    const data = await res.json();
    return data.services || [];
  } catch {
    return [];
  }
}

export async function fetchThreads(): Promise<ThreadSummary[]> {
  try {
    const res = await fetch(`${GATEWAY_URL}/v1/threads`, { cache: "no-store" });
    if (!res.ok) return [];
    const data = await res.json();
    return data.threads || [];
  } catch {
    return [];
  }
}

export async function fetchThreadDetail(threadId: string): Promise<ThreadDetail | null> {
  const res = await fetch(`${GATEWAY_URL}/v1/threads/${encodeURIComponent(threadId)}`, {
    cache: "no-store",
  });
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`Failed to load thread (${res.status})`);
  return res.json();
}

export async function deleteThread(threadId: string): Promise<void> {
  await fetch(`${GATEWAY_URL}/v1/threads/${encodeURIComponent(threadId)}`, {
    method: "DELETE",
  });
}

export async function uploadDataset(file: File): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/direct`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    throw new Error(`Upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function streamChatTurn(
  params: {
    thread_id?: string | null;
    message: string;
    artifact_uri?: string | null;
    attached_filename?: string | null;
    attached_profile?: DatasetProfile | null;
    hardware_bracket: HardwareBracket;
  },
  onStatus?: (status: string) => void,
  onToolRun?: (run: ToolRunRecord) => void,
  signal?: AbortSignal,
): Promise<ChatTurnResponse> {
  const res = await fetch(`${GATEWAY_URL}/v1/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`Gateway error (${res.status}): ${await res.text()}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResponse: ChatTurnResponse | null = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split("\n\n");
    buffer = events.pop() || "";

    for (const evt of events) {
      const line = evt.trim();
      if (!line.startsWith("data: ")) continue;
      const parsed = JSON.parse(line.slice(6));
      if (parsed.type === "status" && onStatus) {
        onStatus(parsed.text);
      } else if (parsed.type === "tool_run" && onToolRun) {
        onToolRun(parsed.run);
      } else if (parsed.type === "final") {
        finalResponse = parsed.response;
      }
    }
  }

  if (!finalResponse) {
    throw new Error("Stream ended without final response payload.");
  }
  return finalResponse;
}

export async function fetchCanvasPayload(uri: string): Promise<CanvasPayload> {
  const res = await fetch(`${GATEWAY_URL}/v1/artifacts/canvas?uri=${encodeURIComponent(uri)}`);
  if (!res.ok) throw new Error(`Failed to load canvas artifact (${res.status})`);
  return res.json();
}

export function getCsvDownloadUrl(outputUri: string): string {
  return `${GATEWAY_URL}/v1/artifacts/download-csv?uri=${encodeURIComponent(outputUri)}`;
}

export function buildSampleRetailForecastFile(): File {
  const rows = ["sku,date,demand"];
  const start = new Date("2026-06-01T00:00:00Z");
  for (const [sku, base, slope] of [
    ["SKU_COFFEE_PRO", 140, 0.9],
    ["SKU_ESPRESSO_PODS", 260, 1.4],
  ] as const) {
    for (let t = 0; t < 120; t++) {
      const d = new Date(start.getTime() + t * 86400000).toISOString().slice(0, 10);
      const weekly = 26 * Math.sin((2 * Math.PI * t) / 7);
      const val = Math.max(15, base + slope * t + weekly + ((t * 17) % 9) - 4).toFixed(1);
      rows.push(`${sku},${d},${val}`);
    }
  }
  return new File([rows.join("\n")], "sample_retail_demand.csv", { type: "text/csv" });
}

export function buildSampleChurnTabularFile(): File {
  const rows = ["customer_uuid,usage_drop_z,support_tickets_z,plan_tier,post_churn_cancel_date,churn"];
  for (let i = 0; i < 260; i++) {
    const u = (((i * 37) % 100) / 25 - 2).toFixed(3);
    const s = (((i * 53 + 19) % 100) / 25 - 2).toFixed(3);
    const tier = i % 3 === 0 ? "starter" : i % 3 === 1 ? "growth" : "scale";
    const logit = 3.0 * (parseFloat(u) * parseFloat(s)) + (tier === "starter" ? 0.6 : -0.25);
    const prob = 1 / (1 + Math.exp(-logit));
    const h = Math.sin((i + 1) * 12.9898) * 43758.5453;
    const draw = h - Math.floor(h);
    const c = draw < prob ? 1 : 0;
    const isUnlabeled = i >= 220;
    const leakDate = !isUnlabeled && c === 1 ? "2026-11-20" : "";
    rows.push(`usr_${10000 + i},${u},${s},${tier},${leakDate},${isUnlabeled ? "" : c}`);
  }
  return new File([rows.join("\n")], "sample_saas_churn.csv", { type: "text/csv" });
}

export async function createSamplePdfUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-pdf`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample PDF creation failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}
