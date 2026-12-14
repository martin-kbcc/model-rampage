export const RAMPAGE_EDITION = process.env.NEXT_PUBLIC_RAMPAGE_EDITION || "local";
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

export interface DefectRegionItem {
  region_id: number;
  bbox: [number, number, number, number];
  peak_score: number;
  mean_score: number;
  area_pct: number;
  centroid: [number, number];
}

export interface VisionCanvasPayload {
  chart_type: "vision_anomaly";
  model_used: string;
  object_name: string;
  k_shot?: number;
  prompt_context?: string | null;
  anomaly_score: number;
  map_min?: number;
  map_max?: number;
  map_p90?: number;
  anomaly_grid?: number[][];
  threshold: number;
  is_anomalous: boolean;
  defect_coverage_pct: number;
  image_width: number;
  image_height: number;
  source_image_uri: string;
  heatmap_rgba_uri: string;
  heatmap_full_uri: string;
  overlay_png_uri: string;
  score_histogram: { bin_start: number; bin_end: number; pct_pixels: number }[];
  regions: DefectRegionItem[];
}

export interface SegmentedCanvasInstance {
  instance_id: number;
  label: string;
  confidence: number;
  sam_iou: number;
  bbox: [number, number, number, number];
  area_px: number;
  area_pct: number;
  perimeter_px: number;
  centroid: [number, number];
  polygon: [number, number][];
}

export interface VisionSegmentCanvasPayload {
  chart_type: "vision_segmentation";
  model_used: string;
  prompts: string[];
  class_colors: Record<string, string>;
  total_instances: number;
  class_counts: Record<string, number>;
  total_coverage_pct: number;
  box_threshold: number;
  image_width: number;
  image_height: number;
  source_image_uri: string;
  mask_rgba_uri: string;
  overlay_png_uri: string;
  instances_parquet_uri?: string | null;
  instances: SegmentedCanvasInstance[];
}

export interface Measurement3DPointItem {
  label: string;
  pixel: [number, number];
  xyz_m: [number, number, number];
  depth_m: number;
  normal: number[];
}

export interface PairMeasurement3DItem {
  point_a: Measurement3DPointItem;
  point_b: Measurement3DPointItem;
  distance_3d_m: number;
  delta_xyz_m: [number, number, number];
  surface_angle_deg?: number | null;
}

export interface Geometry3DCanvasPayload {
  chart_type: "geometry_3d";
  model_used: string;
  fov_x_deg: number;
  fov_y_deg: number;
  intrinsics?: number[][];
  depth_min_m: number;
  depth_median_m: number;
  depth_p95_m?: number;
  depth_max_m: number;
  valid_mask_pct: number;
  image_width: number;
  image_height: number;
  grid_width: number;
  grid_height: number;
  source_image_uri: string;
  depth_png_uri: string;
  normal_png_uri: string;
  points_parquet_uri?: string | null;
  points_grid: ([number, number, number] | null)[][];
  normals_grid: ([number, number, number] | null)[][];
  depth_histogram: { bin_start_m: number; bin_end_m: number; pct_pixels: number }[];
  orientation_breakdown?: { horizontal_pct?: number; vertical_pct?: number; sloped_pct?: number };
  measurements: PairMeasurement3DItem[];
}

export interface SensorRootCauseCanvasItem {
  sensor: string;
  rank_by_onset: number;
  onset_step: number;
  onset_timestamp: string;
  lead_steps: number;
  peak_step: number;
  peak_timestamp: string;
  peak_anomaly_prob: number;
  peak_surprise: number;
  observed_at_peak: number;
  expected_p50_at_peak: number;
}

export interface TelemetrySensorTrack {
  sensor: string;
  peak_anomaly_prob: number;
  peak_surprise: number;
  observed: number[];
  toto_p50: number[];
  toto_p05: number[];
  toto_p95: number[];
  anomaly_prob: number[];
  surprise_log10: number[];
  future_p50: number[];
  future_p05: number[];
  future_p95: number[];
}

export interface TelemetryCanvasPayload {
  chart_type: "telemetry_anomalies";
  model_used: string;
  num_sensors: number;
  num_timesteps: number;
  causal_warmup_step?: number;
  horizon: number;
  prob_threshold: number;
  anomalous_sensors_count: number;
  primary_root_cause_sensor?: string | null;
  incident_start_timestamp?: string | null;
  peak_anomaly_prob: number;
  peak_surprise_score: number;
  timestamps: string[];
  step_indices: number[];
  future_timestamps: string[];
  anomalies_parquet_uri?: string | null;
  root_cause_ranking: SensorRootCauseCanvasItem[];
  sensor_tracks: TelemetrySensorTrack[];
}

export interface RelationalEdgeItem {
  child_table: string;
  fk_column: string;
  parent_table: string;
  pk_column: string;
  hop_depth: number;
  coverage_pct: number;
  mean_fanout: number;
}

export interface RelationalTableAttributionItem {
  table_name: string;
  hop_depth: number;
  row_count: number;
  column_count: number;
  attribution_share_pct: number;
  top_signal: string;
}

export interface RelationalCanvasPayload {
  chart_type: "relational_graph";
  model_used: string;
  target_table: string;
  target_pk: string;
  target_column: string;
  problem_type: string;
  tables_count: number;
  total_rows_across_tables: number;
  max_hop_depth: number;
  metric_name: string;
  single_table_score: number;
  relicl_score: number;
  relative_lift_pct: number;
  scored_entities_count: number;
  scored_split_tag?: string;
  predictions_parquet_uri?: string | null;
  edges: RelationalEdgeItem[];
  table_attributions: RelationalTableAttributionItem[];
  top_signals: { feature: string; importance: number }[];
  preview_columns: string[];
  preview_rows: Record<string, unknown>[];
}

export interface SpectralBandShiftItem {
  band_code: string;
  band_name: string;
  wavelength_nm: number;
  mean_divergence_sigma: number;
  hotspot_observed_refl: number;
  hotspot_predicted_refl: number;
}

export interface EoSpectralCanvasPayload {
  chart_type: "eo_spectral";
  model_used: string;
  inference_mode: string;
  num_bands: number;
  num_timestamps: number;
  image_width: number;
  image_height: number;
  spatial_resolution_m: number;
  total_scene_ha: number;
  divergence_threshold: number;
  peak_divergence_sigma: number;
  changed_area_pct: number;
  changed_area_ha: number;
  dominant_divergent_band: string;
  true_color_png_uri: string;
  false_color_swir_png_uri: string;
  counterfactual_rgb_png_uri: string;
  divergence_png_uri?: string | null;
  patches_parquet_uri?: string | null;
  divergence_grid: number[][];
  band_shifts: SpectralBandShiftItem[];
}

export interface BatchContactTileItem {
  item_idx: number;
  filename: string;
  status: string;
  execution_time_ms: number;
  primary_metric_label?: string;
  secondary_metric_label?: string;
  primary_score?: number;
  flagged?: boolean;
  badge_map?: Record<string, number>;
  thumbnail_uri?: string | null;
  source_uri?: string | null;
  canvas_payload_uri?: string | null;
  output_artifact_uri?: string | null;
}

export interface BatchContactSheetCanvasPayload {
  chart_type: "batch_contact_sheet";
  job_id: string;
  job_name: string;
  target_service_id: string;
  target_domain: string;
  model_used: string;
  staging_mode: string;
  nvme_cache_hit: boolean;
  nvme_staging_ms: number;
  execution_engine: string;
  vram_evicted_services: string[];
  total_items: number;
  completed_items: number;
  failed_items: number;
  throughput_items_per_sec: number;
  batch_parquet_uri?: string | null;
  aggregate_metrics: Record<string, number | string>;
  items: BatchContactTileItem[];
}

export interface AudioTimelinePoint {
  window_idx: number;
  start_s: number;
  end_s: number;
  mid_s: number;
  anomaly_prob: number;
  speech_prob: number;
  top_anomaly_candidate: string;
  display_label: string;
  is_anomalous: boolean;
  rms_db: number;
}

export interface AudioSegmentCanvasItem {
  segment_id: number;
  record_type: "speech" | "acoustic_event";
  start_s: number;
  end_s: number;
  speaker: string;
  transcript: string;
  acoustic_label: string;
  anomaly_prob: number;
  is_anomalous: boolean;
}

export interface AudioIntelligenceCanvasPayload {
  chart_type: "audio_intelligence";
  model_used: string;
  asr_model: string;
  acoustic_model: string;
  duration_s: number;
  sample_rate_hz: number;
  num_channels: number;
  detected_language: string;
  num_speakers: number;
  speaker_seconds: Record<string, number>;
  utterance_count: number;
  word_count: number;
  anomaly_threshold: number;
  anomalous_window_count: number;
  peak_anomaly_prob: number;
  dominant_acoustic_anomaly: string;
  audio_wav_uri: string;
  events_parquet_uri?: string | null;
  waveform_peaks: { time_s: number; amplitude: number }[];
  acoustic_timeline: AudioTimelinePoint[];
  segments: AudioSegmentCanvasItem[];
}

export interface VideoOccupancyPoint {
  frame_idx: number;
  time_s: number;
  active_objects: number;
  zone_occupancy: number;
  cumulative_crossings: number;
}

export interface TrackedObjectCanvasItem {
  track_id: number;
  label: string;
  frames_seen: number;
  first_seen_s: number;
  last_seen_s: number;
  duration_s: number;
  crossed_line: boolean;
  crossing_direction: string;
  crossing_time_s?: number | null;
  zone_dwell_s: number;
  is_high_dwell: boolean;
  avg_speed_px_s: number;
  mean_confidence: number;
  mean_area_pct: number;
}

export interface VideoTrackingCanvasPayload {
  chart_type: "video_tracking";
  model_used: string;
  prompts: string[];
  duration_s: number;
  fps: number;
  total_frames: number;
  analyzed_frames: number;
  frame_width: number;
  frame_height: number;
  line_orientation: string;
  line_position: number;
  dwell_zone: number[];
  dwell_alert_s: number;
  unique_tracks_total: number;
  class_track_counts: Record<string, number>;
  line_crossings_total: number;
  line_crossings_by_direction: Record<string, number>;
  high_dwell_track_count: number;
  max_zone_dwell_s: number;
  peak_concurrent_objects: number;
  annotated_video_uri: string;
  keyframe_png_uri?: string | null;
  tracks_parquet_uri?: string | null;
  occupancy_timeline: VideoOccupancyPoint[];
  tracks: TrackedObjectCanvasItem[];
}

export interface OptimizationConstraintCanvasItem {
  name: string;
  used: number;
  limit: number;
  utilization_pct: number;
  is_binding: boolean;
  marginal_shadow_value: number;
}

export interface OptimizationSensitivityPoint {
  budget_multiplier_pct: number;
  budget_limit: number;
  budget_used: number;
  optimal_objective: number;
}

export interface OptimizationDecisionCanvasItem {
  item_id: string;
  label: string;
  category: string;
  min_bound: number;
  max_bound: number;
  recommended_units: number;
  unit_cost: number;
  unit_net_benefit: number;
  allocated_cost: number;
  expected_net_benefit: number;
  fulfillment_pct: number;
  allocation_status: string;
}

export interface PrescriptiveOptimizationCanvasPayload {
  chart_type: "prescriptive_optimization";
  model_used: string;
  solver_status: string;
  objective_sense: "maximize" | "minimize";
  integer_decisions: boolean;
  num_decision_items: number;
  funded_items_count: number;
  full_demand_items_count: number;
  optimal_objective_value: number;
  baseline_objective_value: number;
  net_gain_vs_baseline: number;
  improvement_vs_baseline_pct: number;
  total_budget_used: number;
  total_budget_limit: number;
  optimality_gap_pct: number;
  plan_parquet_uri?: string | null;
  constraints: OptimizationConstraintCanvasItem[];
  sensitivity_curve: OptimizationSensitivityPoint[];
  decisions: OptimizationDecisionCanvasItem[];
}

export interface CausalSegmentCanvasItem {
  segment: string;
  count: number;
  share_pct: number;
  mean_uplift: number;
  mean_baseline_outcome: number;
  net_profit_impact: number;
  recommended_action: string;
}

export interface CausalPolicyCurvePoint {
  targeted_pct: number;
  causal_policy_profit: number;
  random_policy_profit: number;
}

export interface CausalCustomerCanvasItem {
  entity_id: string;
  uplift_segment: string;
  recommended_action: string;
  baseline_control_outcome: number;
  treated_expected_outcome: number;
  cate_uplift: number;
  cate_ci_low: number;
  cate_ci_high: number;
  expected_net_profit_lift: number;
}

export interface CausalUpliftCanvasPayload {
  chart_type: "causal_uplift";
  model_used: string;
  treatment_column: string;
  outcome_column: string;
  outcome_kind: "binary" | "continuous";
  historical_rows_used: number;
  rows_scored: number;
  treated_rate_pct: number;
  ate_estimate: number;
  naive_diff_in_means: number;
  confounding_bias_detected: boolean;
  value_per_outcome_unit: number;
  treatment_cost_per_unit: number;
  persuadables_count: number;
  sure_things_count: number;
  lost_causes_count: number;
  do_not_disturb_count: number;
  optimal_policy_net_gain: number;
  treat_all_net_gain: number;
  savings_vs_treat_all: number;
  budget_saved_pct: number;
  qini_auc_score: number;
  uplift_parquet_uri?: string | null;
  y0_high_cutoff?: number;
  backfire_thresh?: number;
  sim_points?: [number, number][];
  segments: CausalSegmentCanvasItem[];
  policy_curve: CausalPolicyCurvePoint[];
  uplift_drivers: { feature: string; correlation_with_uplift: number; abs_importance: number }[];
  customers: CausalCustomerCanvasItem[];
}

export interface RagCitationCanvasItem {
  citation_tag: string;
  rank: number;
  doc_name: string;
  source_modality: string;
  section_title: string;
  location_label: string;
  bm25_score: number;
  dense_score: number;
  rrf_score: number;
  rerank_score: number;
  verbatim_quote: string;
  quote_start_char: number;
  quote_end_char: number;
  chunk_text: string;
}

export interface RagKnowledgeCanvasPayload {
  chart_type: "rag_citations";
  model_used: string;
  embedding_model: string;
  reranker_model: string;
  generator_used: string;
  query: string;
  synthesized_answer: string;
  abstained_unanswerable: boolean;
  groundedness_score: number;
  top_rerank_score: number;
  documents_indexed: number;
  total_chunks_indexed: number;
  hybrid_candidates_evaluated: number;
  index_cache_hit: boolean;
  citations_parquet_uri?: string | null;
  citations: RagCitationCanvasItem[];
}

export interface CodeStudioFileItem {
  file_path: string;
  language: string;
  change_type: "modified" | "added" | "unchanged";
  lines_added: number;
  lines_removed: number;
  syntax_valid: boolean;
  symbols_touched: string[];
  unified_diff: string;
  updated_content: string;
}

export interface CodeStudioCanvasPayload {
  chart_type: "code_studio";
  model_used: string;
  hardware_profile: string;
  offloaded_peers?: number[];
  task_prompt: string;
  solution_overview: string;
  repo_files_indexed: number;
  context_files_selected: number;
  files_changed_count: number;
  total_lines_added: number;
  total_lines_removed: number;
  syntax_checks_passed: boolean;
  verification_status: "tests_passed" | "syntax_verified" | "tests_failed";
  initial_tests_passed: number;
  initial_tests_failed: number;
  sandbox_tests_passed: number;
  sandbox_tests_failed: number;
  self_repair_attempts: number;
  generation_tok_per_s: number;
  baseline_terminal_output?: string;
  sandbox_terminal_output?: string;
  patched_archive_uri?: string | null;
  changes_parquet_uri?: string | null;
  files: CodeStudioFileItem[];
}

export type CanvasPayload =
  | ForecastCanvasPayload
  | TabularCanvasPayload
  | DocumentCanvasPayload
  | VisionCanvasPayload
  | VisionSegmentCanvasPayload
  | Geometry3DCanvasPayload
  | TelemetryCanvasPayload
  | RelationalCanvasPayload
  | EoSpectralCanvasPayload
  | BatchContactSheetCanvasPayload
  | AudioIntelligenceCanvasPayload
  | VideoTrackingCanvasPayload
  | PrescriptiveOptimizationCanvasPayload
  | CausalUpliftCanvasPayload
  | RagKnowledgeCanvasPayload
  | CodeStudioCanvasPayload;

export const GATEWAY_URL = process.env.NEXT_PUBLIC_GATEWAY_URL || "http://localhost:8080";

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

export function getRawArtifactUrl(uri: string): string {
  return `${GATEWAY_URL}/v1/artifacts/raw?uri=${encodeURIComponent(uri)}`;
}

export async function createSampleVisionUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-vision`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample vision upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function createSampleSegmentUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-segment`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample segmentation upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function createSampleGeometryUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-geometry`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample 3D geometry upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function createSampleTelemetryUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-telemetry`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample telemetry upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function createSampleRelationalUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-relational`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample relational upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function createSampleEoUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-eo`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample EO multispectral upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

// --- Phase 6: Cloud-Agnostic Data Hub & Semantic Catalog API ---

export interface StorageBackendInfo {
  provider_id: string;
  display_name: string;
  zero_egress: boolean;
  endpoint_url: string;
  bucket: string;
  region: string;
  dataset_count: number;
  total_bytes: number;
}

export interface DatasetVersionItem {
  version_id: string;
  dataset_id: string;
  version_num: number;
  artifact_uri: string;
  filename: string;
  byte_size: number;
  content_sha256: string;
  row_count: number;
  column_count: number;
  notes: string;
  created_at: string;
}

export interface CatalogDataset {
  dataset_id: string;
  slug: string;
  display_name: string;
  modality: string;
  active_version: number;
  active_uri: string;
  filename: string;
  byte_size: number;
  content_sha256: string;
  storage_provider: string;
  description: string;
  business_rules: string;
  default_target?: string | null;
  column_glossary: Record<string, string>;
  tags: string[];
  profile: DatasetProfile | null;
  created_at: string;
  updated_at: string;
  versions?: DatasetVersionItem[];
}

export async function fetchStorageInfo(): Promise<StorageBackendInfo> {
  const res = await fetch(`${GATEWAY_URL}/v1/datasets/storage-info`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Storage info failed (${res.status})`);
  return res.json();
}

export async function fetchCatalogDatasets(search?: string, modality?: string): Promise<CatalogDataset[]> {
  const params = new URLSearchParams();
  if (search) params.set("search", search);
  if (modality && modality !== "ALL") params.set("modality", modality);
  const qs = params.toString() ? `?${params.toString()}` : "";
  const res = await fetch(`${GATEWAY_URL}/v1/datasets${qs}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch datasets (${res.status})`);
  const data = await res.json();
  return data.datasets || [];
}

export async function fetchCatalogDatasetDetail(datasetId: string): Promise<CatalogDataset> {
  const res = await fetch(`${GATEWAY_URL}/v1/datasets/${encodeURIComponent(datasetId)}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Dataset detail failed (${res.status})`);
  return res.json();
}

export async function uploadCatalogDataset(formData: FormData): Promise<CatalogDataset> {
  const res = await fetch(`${GATEWAY_URL}/v1/datasets/upload`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(`Dataset upload failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function uploadCatalogDatasetVersion(
  datasetId: string,
  file: File,
  notes: string,
): Promise<CatalogDataset> {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("notes", notes);
  const res = await fetch(`${GATEWAY_URL}/v1/datasets/${encodeURIComponent(datasetId)}/versions`, {
    method: "POST",
    body: fd,
  });
  if (!res.ok) throw new Error(`Version upload failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function patchCatalogDatasetMetadata(
  datasetId: string,
  patch: Partial<{
    display_name: string;
    slug: string;
    description: string;
    business_rules: string;
    default_target: string | null;
    column_glossary: Record<string, string>;
    tags: string[];
    active_version: number;
  }>,
): Promise<CatalogDataset> {
  const res = await fetch(`${GATEWAY_URL}/v1/datasets/${encodeURIComponent(datasetId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) throw new Error(`Metadata update failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function deleteCatalogDataset(datasetId: string): Promise<void> {
  const res = await fetch(`${GATEWAY_URL}/v1/datasets/${encodeURIComponent(datasetId)}?purge_storage=true`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(`Delete failed (${res.status})`);
}

export async function fetchCatalogDatasetPreview(datasetId: string): Promise<any> {
  const res = await fetch(`${GATEWAY_URL}/v1/datasets/${encodeURIComponent(datasetId)}/preview`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(`Preview failed (${res.status})`);
  return res.json();
}

export async function seedSampleCatalogDatasets(): Promise<CatalogDataset[]> {
  const res = await fetch(`${GATEWAY_URL}/v1/datasets/seed-samples`, { method: "POST" });
  if (!res.ok) throw new Error(`Sample seed failed (${res.status})`);
  const data = await res.json();
  return data.datasets || [];
}

// --- Phase 7: GPU VRAM Lifecycle & Distributed Batch Jobs API ---

export interface PhysicalGpuTelemetry {
  gpu_index: number;
  role: string;
  name: string;
  used_mb: number;
  total_mb: number;
  free_mb: number;
  used_pct: number;
  utilization_pct: number;
  temperature_c: number;
}

export interface ServiceResidencyStatus {
  service_id: string;
  display_name: string;
  domain: string;
  url: string;
  online: boolean;
  residency_state: string;
  active_requests: number;
  total_predictions: number;
  offload_count: number;
  last_active_epoch_s: number;
  torch_allocated_mb: number;
  torch_reserved_mb: number;
}

export interface ClusterVramSnapshot {
  gpus: PhysicalGpuTelemetry[];
  services: ServiceResidencyStatus[];
  resident_specialists_count: number;
  specialist_reserved_mb: number;
  timestamp_s: number;
}

export interface BatchJobRecord {
  job_id: string;
  job_name: string;
  service_id: string;
  target_domain: string;
  status: string;
  staging_mode: string;
  nvme_cache_hit: boolean;
  nvme_staging_ms: number;
  execution_engine: string;
  vram_evicted_services: string[];
  input_uri: string;
  parameters: Record<string, any>;
  total_items: number;
  completed_items: number;
  failed_items: number;
  throughput_items_per_sec: number;
  output_parquet_uri?: string | null;
  canvas_payload_uri?: string | null;
  summary?: any;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
}

export async function fetchClusterVram(): Promise<ClusterVramSnapshot> {
  const res = await fetch(`${GATEWAY_URL}/v1/mlops/vram`, { cache: "no-store" });
  if (!res.ok) throw new Error(`VRAM snapshot failed (${res.status})`);
  return res.json();
}

export async function offloadServiceVram(serviceId: string): Promise<any> {
  const res = await fetch(`${GATEWAY_URL}/v1/mlops/vram/offload/${encodeURIComponent(serviceId)}`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(`Offload failed (${res.status})`);
  return res.json();
}

export async function reclaimAllIdleVram(): Promise<any> {
  const res = await fetch(`${GATEWAY_URL}/v1/mlops/vram/reclaim`, { method: "POST" });
  if (!res.ok) throw new Error(`Reclaim failed (${res.status})`);
  return res.json();
}

export async function fetchBatchJobs(): Promise<BatchJobRecord[]> {
  const res = await fetch(`${GATEWAY_URL}/v1/jobs`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Jobs fetch failed (${res.status})`);
  const data = await res.json();
  return data.jobs || [];
}

export async function launchBatchJob(payload: {
  input_uri: string;
  service_id: string;
  job_name?: string;
  staging_mode?: string;
  parameters?: Record<string, any>;
  max_concurrency?: number;
  prefer_ray?: boolean;
}): Promise<BatchJobRecord> {
  const res = await fetch(`${GATEWAY_URL}/v1/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Launch batch job failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function createSampleConveyorBatchDataset(): Promise<CatalogDataset> {
  const res = await fetch(`${GATEWAY_URL}/v1/jobs/sample-conveyor-zip`, { method: "POST" });
  if (!res.ok) throw new Error(`Sample batch ZIP creation failed (${res.status})`);
  return res.json();
}

// --- Phase 8: 2-Tab Model Hub (Saved In-Context Predictors + Fine-Tuned Models + Safe Workspace Reset) ---

export interface SavedPredictorRecord {
  predictor_id: string;
  slug: string;
  display_name: string;
  predictor_kind: "in_context_tabular" | "in_context_relational" | "in_context_forecast" | "zero_shot_task";
  service_id: string;
  target_domain: string;
  active_version: number;
  source_dataset_uri?: string | null;
  frozen_context_uri?: string | null;
  context_row_count: number;
  target_table?: string | null;
  target_column?: string | null;
  feature_schema: string[];
  parameters: Record<string, any>;
  validation_metric_name?: string | null;
  validation_metric_value?: number | null;
  description: string;
  total_batches_scored: number;
  last_scored_output_uri?: string | null;
  last_scored_canvas_uri?: string | null;
  last_scored_at?: string | null;
  created_at: string;
  updated_at: string;
}

export interface FinetunedModelRecord {
  model_id: string;
  slug: string;
  display_name: string;
  base_architecture: string;
  task_domain: string;
  status: string;
  epochs: number;
  metric_name?: string | null;
  metric_value?: number | null;
  baseline_zero_shot_value?: number | null;
  latency_ms?: number | null;
  notes: string;
  created_at: string;
}

export async function fetchAllPredictors(): Promise<{
  predictors: SavedPredictorRecord[];
  finetuned_models: FinetunedModelRecord[];
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/predictors`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Predictors fetch failed (${res.status})`);
  return res.json();
}

export async function createSavedPredictor(payload: {
  display_name: string;
  service_id: string;
  slug?: string;
  source_dataset_uri?: string;
  target_table?: string;
  target_column?: string;
  parameters?: Record<string, any>;
  validation_metric_name?: string;
  validation_metric_value?: number;
  description?: string;
}): Promise<SavedPredictorRecord> {
  const res = await fetch(`${GATEWAY_URL}/v1/predictors`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Save predictor failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function seedDemoPredictors(): Promise<SavedPredictorRecord[]> {
  const res = await fetch(`${GATEWAY_URL}/v1/predictors/seed-demos`, { method: "POST" });
  if (!res.ok) throw new Error(`Seed predictors failed (${res.status})`);
  const data = await res.json();
  return data.predictors || [];
}

export async function scoreUploadWithPredictor(predictorId: string, file: File): Promise<any> {
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch(`${GATEWAY_URL}/v1/predictors/${encodeURIComponent(predictorId)}/score-upload`, {
    method: "POST",
    body: fd,
  });
  if (!res.ok) throw new Error(`Scoring upload failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function scoreDatasetUriWithPredictor(predictorId: string, inputUri: string): Promise<any> {
  const res = await fetch(`${GATEWAY_URL}/v1/predictors/${encodeURIComponent(predictorId)}/score-uri`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input_uri: inputUri }),
  });
  if (!res.ok) throw new Error(`Scoring URI failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function scoreSampleUnlabeledFintechBatch(predictorId: string): Promise<any> {
  const res = await fetch(
    `${GATEWAY_URL}/v1/predictors/${encodeURIComponent(predictorId)}/score-sample-unlabeled`,
    { method: "POST" },
  );
  if (!res.ok) throw new Error(`Sample unlabeled batch failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function deleteSavedPredictorApi(predictorId: string): Promise<void> {
  const res = await fetch(`${GATEWAY_URL}/v1/predictors/${encodeURIComponent(predictorId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(`Delete predictor failed (${res.status})`);
}

export async function resetAllWorkspacesApi(): Promise<any> {
  const res = await fetch(`${GATEWAY_URL}/v1/mlops/reset`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      chats: true,
      datasets: true,
      jobs: true,
      models: true,
      pipelines: true,
      reclaim_vram: true,
    }),
  });
  if (!res.ok) throw new Error(`Workspace reset failed (${res.status})`);
  return res.json();
}

// --- Commercial Solutions & Zero-Jargon Business Advisor API ---

export interface AdvisorChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface AdvisorChatResponse {
  reply: string;
  suggested_workbench_prompt?: string | null;
}

export async function sendAdvisorChat(
  message: string,
  history: AdvisorChatTurn[],
): Promise<AdvisorChatResponse> {
  const res = await fetch(`${GATEWAY_URL}/v1/advisor/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history }),
  });
  if (!res.ok) {
    throw new Error(`Advisor request failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function createSampleAudioUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-audio`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample audio upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function createSampleVideoUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-video`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample video upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function createSampleOptimizationUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-optimization`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample optimization upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

// --- Phase 10a: Automations (/pipelines), 1-Click Live APIs (/v1/serve/{slug}) & Data Drift Shield ---

export interface PipelineStepSpec {
  step_type: "specialist" | "saved_predictor" | "sql_transform" | "drift_check";
  name: string;
  service_id?: string;
  predictor_slug?: string;
  sql_query?: string;
  baseline_uri?: string;
  parameters?: Record<string, any>;
}

export interface PipelineRecord {
  pipeline_id: string;
  slug: string;
  display_name: string;
  description: string;
  schedule_label: string;
  default_input_uri?: string | null;
  steps: PipelineStepSpec[];
  total_runs: number;
  last_run_status?: string | null;
  last_output_uri?: string | null;
  last_canvas_uri?: string | null;
  last_drift_status?: string | null;
  last_run_at?: string | null;
  created_at: string;
  updated_at: string;
}

export interface DriftReport {
  event_id?: string;
  status: "healthy" | "moderate_shift" | "drift_detected";
  max_psi: number;
  baseline_rows: number;
  incoming_rows: number;
  checked_columns_count: number;
  missing_columns: string[];
  null_spike_columns: string[];
  drifted_columns: string[];
  headline: string;
  columns: {
    column: string;
    kind: string;
    psi: number;
    baseline_mean?: number | null;
    incoming_mean?: number | null;
    null_rate_increase: number;
    status: string;
  }[];
}

export interface ApiDeploymentRecord {
  deployment_id: string;
  slug: string;
  display_name: string;
  endpoint_path: string;
  target_type: "predictor" | "pipeline";
  target_id: string;
  target_slug: string;
  api_key_prefix: string;
  api_key?: string;
  is_active: boolean;
  total_requests: number;
  error_count: number;
  drift_alert_count: number;
  avg_latency_ms: number;
  last_drift_status?: string | null;
  last_called_at?: string | null;
  created_at: string;
}

export interface DriftEventRecord {
  event_id: string;
  source_type: string;
  source_slug: string;
  status: "healthy" | "moderate_shift" | "drift_detected";
  max_psi: number;
  drifted_columns: string[];
  headline: string;
  report: DriftReport;
  created_at: string;
}

export async function fetchPipelinesBundle(): Promise<{
  pipelines: PipelineRecord[];
  recent_runs: any[];
  deployments: ApiDeploymentRecord[];
  drift_events: DriftEventRecord[];
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/pipelines`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Pipelines fetch failed (${res.status})`);
  return res.json();
}

export async function seedDemoPipelines(): Promise<PipelineRecord[]> {
  const res = await fetch(`${GATEWAY_URL}/v1/pipelines/seed-demos`, { method: "POST" });
  if (!res.ok) throw new Error(`Seed automations failed (${res.status})`);
  const data = await res.json();
  return data.pipelines || [];
}

export async function createPipelineApi(payload: {
  display_name: string;
  description?: string;
  schedule_label?: string;
  default_input_uri?: string;
  steps: PipelineStepSpec[];
}): Promise<PipelineRecord> {
  const res = await fetch(`${GATEWAY_URL}/v1/pipelines`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Create automation failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function runPipelineApi(pipelineId: string, inputUri?: string): Promise<any> {
  const res = await fetch(`${GATEWAY_URL}/v1/pipelines/${encodeURIComponent(pipelineId)}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input_uri: inputUri || null }),
  });
  if (!res.ok) throw new Error(`Run automation failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function runPipelineUploadApi(pipelineId: string, file: File): Promise<any> {
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch(
    `${GATEWAY_URL}/v1/pipelines/${encodeURIComponent(pipelineId)}/run-upload`,
    { method: "POST", body: fd },
  );
  if (!res.ok) throw new Error(`Upload run failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function deletePipelineApi(pipelineId: string): Promise<void> {
  await fetch(`${GATEWAY_URL}/v1/pipelines/${encodeURIComponent(pipelineId)}`, {
    method: "DELETE",
  });
}

export async function createApiDeployment(payload: {
  target_type: "predictor" | "pipeline";
  target_id_or_slug: string;
  display_name?: string;
  slug?: string;
}): Promise<ApiDeploymentRecord> {
  const res = await fetch(`${GATEWAY_URL}/v1/deployments`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Publish API failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function rotateDeploymentKeyApi(deploymentId: string): Promise<ApiDeploymentRecord> {
  const res = await fetch(
    `${GATEWAY_URL}/v1/deployments/${encodeURIComponent(deploymentId)}/rotate-key`,
    { method: "POST" },
  );
  if (!res.ok) throw new Error(`Key rotation failed (${res.status})`);
  return res.json();
}

export async function deleteDeploymentApi(deploymentId: string): Promise<void> {
  await fetch(`${GATEWAY_URL}/v1/deployments/${encodeURIComponent(deploymentId)}`, {
    method: "DELETE",
  });
}

export async function invokeLiveServeRows(
  slug: string,
  apiKey: string,
  rows: Record<string, any>[],
): Promise<any> {
  const res = await fetch(`${GATEWAY_URL}/v1/serve/${encodeURIComponent(slug)}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Rampage-Key": apiKey,
    },
    body: JSON.stringify({ rows }),
  });
  if (!res.ok) throw new Error(`Live API call failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function createSampleCausalUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-causal`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample causal upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function createSampleRagUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-rag`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample RAG knowledge pack upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export async function createSampleCoderUpload(): Promise<{
  artifact_uri: string;
  filename: string;
  profile: DatasetProfile | null;
}> {
  const res = await fetch(`${GATEWAY_URL}/v1/uploads/sample-coder`, { method: "POST" });
  if (!res.ok) {
    throw new Error(`Sample coder repo upload failed (${res.status}): ${await res.text()}`);
  }
  return res.json();
}

export function getArchiveDownloadUrl(s3Uri: string): string {
  return `${GATEWAY_URL}/v1/uploads/download-archive?uri=${encodeURIComponent(s3Uri)}`;
}
