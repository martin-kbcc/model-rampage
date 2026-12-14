"use client";

import React from "react";
import { AlertTriangle, Cpu, FileText, Layers, RotateCcw, ScanEye, Sparkles } from "lucide-react";
import { CanvasPayload } from "@/lib/api";
import { AudioIntelligenceViewer } from "./AudioIntelligenceViewer";
import { CausalUpliftCanvas } from "./CausalUpliftCanvas";
import { CodeStudioCanvas } from "./CodeStudioCanvas";
import { KnowledgeCitationCanvas } from "./KnowledgeCitationCanvas";
import { OptimizerCanvas } from "./OptimizerCanvas";
import { VideoTrackingViewer } from "./VideoTrackingViewer";
import { BatchContactSheetViewer } from "./BatchContactSheetViewer";
import { DocumentExplorer } from "./DocumentExplorer";
import { EoSpectralViewer } from "./EoSpectralViewer";
import { ForecastFanChart } from "./ForecastFanChart";
import { RelationalExplorer } from "./RelationalExplorer";
import { TabularExplorer } from "./TabularExplorer";
import { TelemetryExplorer } from "./TelemetryExplorer";
import { VisionAnomalyViewer } from "./VisionAnomalyViewer";
import { Geometry3DViewer } from "./Geometry3DViewer";
import { VisionSegmentViewer } from "./VisionSegmentViewer";

class CanvasErrorBoundary extends React.Component<
  { resetKey: string; children: React.ReactNode },
  { error: Error | null }
> {
  constructor(props: { resetKey: string; children: React.ReactNode }) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidUpdate(prevProps: { resetKey: string }) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: null });
    }
  }

  render() {
    if (this.state.error) {
      return (
        <div className="flex h-full flex-col items-center justify-center gap-3 p-8 text-center">
          <AlertTriangle className="h-8 w-8 text-amber-400" />
          <div className="text-sm font-semibold text-slate-200">
            Canvas artifact could not be rendered
          </div>
          <p className="max-w-md text-xs text-slate-400">{this.state.error.message}</p>
          <button
            type="button"
            onClick={() => this.setState({ error: null })}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200 hover:border-slate-500"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Retry Render
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

function renderNormalizedCanvas(payload: CanvasPayload, outputUri?: string | null) {
  if (payload.chart_type === "forecast_fan") {
    const series = Array.isArray(payload.series) ? payload.series : [];
    if (series.length === 0 || !payload.backtest) {
      return (
        <div className="flex h-full items-center justify-center p-8 text-xs text-slate-400">
          Incomplete forecast canvas artifact (no time-series points present).
        </div>
      );
    }
    return <ForecastFanChart payload={{ ...payload, series }} outputUri={outputUri} />;
  }

  if (payload.chart_type === "document_extraction") {
    const tables = Array.isArray(payload.tables) ? payload.tables : [];
    return (
      <DocumentExplorer
        payload={{
          ...payload,
          tables,
          markdown_preview: payload.markdown_preview ?? "",
        }}
      />
    );
  }

  if (payload.chart_type === "code_studio") {
    return (
      <CodeStudioCanvas
        payload={{
          ...payload,
          repo_files_indexed: Number(payload.repo_files_indexed ?? 0),
          context_files_selected: Number(payload.context_files_selected ?? 0),
          files_changed_count: Number(payload.files_changed_count ?? 0),
          total_lines_added: Number(payload.total_lines_added ?? 0),
          total_lines_removed: Number(payload.total_lines_removed ?? 0),
          initial_tests_passed: Number(payload.initial_tests_passed ?? 0),
          initial_tests_failed: Number(payload.initial_tests_failed ?? 0),
          sandbox_tests_passed: Number(payload.sandbox_tests_passed ?? 0),
          sandbox_tests_failed: Number(payload.sandbox_tests_failed ?? 0),
          self_repair_attempts: Number(payload.self_repair_attempts ?? 0),
          generation_tok_per_s: Number(payload.generation_tok_per_s ?? 0),
          files: Array.isArray(payload.files) ? payload.files : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "rag_citations") {
    return (
      <KnowledgeCitationCanvas
        payload={{
          ...payload,
          groundedness_score: Number(payload.groundedness_score ?? 1),
          top_rerank_score: Number(payload.top_rerank_score ?? 0),
          documents_indexed: Number(payload.documents_indexed ?? 1),
          total_chunks_indexed: Number(payload.total_chunks_indexed ?? 1),
          hybrid_candidates_evaluated: Number(payload.hybrid_candidates_evaluated ?? 1),
          citations: Array.isArray(payload.citations) ? payload.citations : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "causal_uplift") {
    return (
      <CausalUpliftCanvas
        payload={{
          ...payload,
          historical_rows_used: Number(payload.historical_rows_used ?? 0),
          rows_scored: Number(payload.rows_scored ?? 0),
          treated_rate_pct: Number(payload.treated_rate_pct ?? 50),
          ate_estimate: Number(payload.ate_estimate ?? 0),
          naive_diff_in_means: Number(payload.naive_diff_in_means ?? 0),
          value_per_outcome_unit: Number(payload.value_per_outcome_unit ?? 250),
          treatment_cost_per_unit: Number(payload.treatment_cost_per_unit ?? 25),
          persuadables_count: Number(payload.persuadables_count ?? 0),
          sure_things_count: Number(payload.sure_things_count ?? 0),
          lost_causes_count: Number(payload.lost_causes_count ?? 0),
          do_not_disturb_count: Number(payload.do_not_disturb_count ?? 0),
          optimal_policy_net_gain: Number(payload.optimal_policy_net_gain ?? 0),
          treat_all_net_gain: Number(payload.treat_all_net_gain ?? 0),
          savings_vs_treat_all: Number(payload.savings_vs_treat_all ?? 0),
          budget_saved_pct: Number(payload.budget_saved_pct ?? 0),
          qini_auc_score: Number(payload.qini_auc_score ?? 0),
          segments: Array.isArray(payload.segments) ? payload.segments : [],
          policy_curve: Array.isArray(payload.policy_curve) ? payload.policy_curve : [],
          uplift_drivers: Array.isArray(payload.uplift_drivers) ? payload.uplift_drivers : [],
          customers: Array.isArray(payload.customers) ? payload.customers : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "prescriptive_optimization") {
    return (
      <OptimizerCanvas
        payload={{
          ...payload,
          num_decision_items: Number(payload.num_decision_items ?? 0),
          funded_items_count: Number(payload.funded_items_count ?? 0),
          full_demand_items_count: Number(payload.full_demand_items_count ?? 0),
          optimal_objective_value: Number(payload.optimal_objective_value ?? 0),
          baseline_objective_value: Number(payload.baseline_objective_value ?? 0),
          net_gain_vs_baseline: Number(payload.net_gain_vs_baseline ?? 0),
          improvement_vs_baseline_pct: Number(payload.improvement_vs_baseline_pct ?? 0),
          total_budget_used: Number(payload.total_budget_used ?? 0),
          total_budget_limit: Number(payload.total_budget_limit ?? 0),
          optimality_gap_pct: Number(payload.optimality_gap_pct ?? 0),
          constraints: Array.isArray(payload.constraints) ? payload.constraints : [],
          sensitivity_curve: Array.isArray(payload.sensitivity_curve) ? payload.sensitivity_curve : [],
          decisions: Array.isArray(payload.decisions) ? payload.decisions : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "video_tracking") {
    return (
      <VideoTrackingViewer
        payload={{
          ...payload,
          duration_s: Number(payload.duration_s ?? 0),
          fps: Number(payload.fps ?? 12),
          total_frames: Number(payload.total_frames ?? 0),
          analyzed_frames: Number(payload.analyzed_frames ?? 0),
          frame_width: Number(payload.frame_width ?? 480),
          frame_height: Number(payload.frame_height ?? 360),
          line_position: Number(payload.line_position ?? 0.5),
          dwell_alert_s: Number(payload.dwell_alert_s ?? 2.2),
          unique_tracks_total: Number(payload.unique_tracks_total ?? 0),
          line_crossings_total: Number(payload.line_crossings_total ?? 0),
          high_dwell_track_count: Number(payload.high_dwell_track_count ?? 0),
          max_zone_dwell_s: Number(payload.max_zone_dwell_s ?? 0),
          peak_concurrent_objects: Number(payload.peak_concurrent_objects ?? 0),
          prompts: Array.isArray(payload.prompts) ? payload.prompts : [],
          dwell_zone: Array.isArray(payload.dwell_zone) ? payload.dwell_zone : [0.32, 0.08, 0.68, 0.92],
          class_track_counts: payload.class_track_counts ?? {},
          line_crossings_by_direction: payload.line_crossings_by_direction ?? {},
          occupancy_timeline: Array.isArray(payload.occupancy_timeline) ? payload.occupancy_timeline : [],
          tracks: Array.isArray(payload.tracks) ? payload.tracks : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "audio_intelligence") {
    return (
      <AudioIntelligenceViewer
        payload={{
          ...payload,
          duration_s: Number(payload.duration_s ?? 0),
          sample_rate_hz: Number(payload.sample_rate_hz ?? 16000),
          num_channels: Number(payload.num_channels ?? 1),
          num_speakers: Number(payload.num_speakers ?? 1),
          utterance_count: Number(payload.utterance_count ?? 0),
          word_count: Number(payload.word_count ?? 0),
          anomaly_threshold: Number(payload.anomaly_threshold ?? 0.55),
          anomalous_window_count: Number(payload.anomalous_window_count ?? 0),
          peak_anomaly_prob: Number(payload.peak_anomaly_prob ?? 0),
          speaker_seconds: payload.speaker_seconds ?? {},
          waveform_peaks: Array.isArray(payload.waveform_peaks) ? payload.waveform_peaks : [],
          acoustic_timeline: Array.isArray(payload.acoustic_timeline) ? payload.acoustic_timeline : [],
          segments: Array.isArray(payload.segments) ? payload.segments : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "batch_contact_sheet") {
    return (
      <BatchContactSheetViewer
        payload={{
          ...payload,
          nvme_cache_hit: Boolean(payload.nvme_cache_hit),
          nvme_staging_ms: Number(payload.nvme_staging_ms ?? 0),
          total_items: Number(payload.total_items ?? 0),
          completed_items: Number(payload.completed_items ?? 0),
          failed_items: Number(payload.failed_items ?? 0),
          throughput_items_per_sec: Number(payload.throughput_items_per_sec ?? 0),
          vram_evicted_services: Array.isArray(payload.vram_evicted_services) ? payload.vram_evicted_services : [],
          aggregate_metrics: payload.aggregate_metrics ?? {},
          items: Array.isArray(payload.items) ? payload.items : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "eo_spectral") {
    if (!payload.false_color_swir_png_uri || !payload.true_color_png_uri) {
      return (
        <div className="flex h-full items-center justify-center p-8 text-xs text-slate-400">
          Incomplete multispectral Earth Observation artifact.
        </div>
      );
    }
    return (
      <EoSpectralViewer
        payload={{
          ...payload,
          num_bands: Number(payload.num_bands ?? 6),
          num_timestamps: Number(payload.num_timestamps ?? 1),
          image_width: Number(payload.image_width ?? 224),
          image_height: Number(payload.image_height ?? 224),
          spatial_resolution_m: Number(payload.spatial_resolution_m ?? 30),
          total_scene_ha: Number(payload.total_scene_ha ?? 4515.8),
          divergence_threshold: Number(payload.divergence_threshold ?? 0.65),
          peak_divergence_sigma: Number(payload.peak_divergence_sigma ?? 1.0),
          changed_area_pct: Number(payload.changed_area_pct ?? 0),
          changed_area_ha: Number(payload.changed_area_ha ?? 0),
          counterfactual_rgb_png_uri: payload.counterfactual_rgb_png_uri || payload.true_color_png_uri,
          divergence_grid: Array.isArray(payload.divergence_grid) ? payload.divergence_grid : [],
          band_shifts: Array.isArray(payload.band_shifts) ? payload.band_shifts : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "relational_graph") {
    return (
      <RelationalExplorer
        payload={{
          ...payload,
          tables_count: Number(payload.tables_count ?? 1),
          total_rows_across_tables: Number(payload.total_rows_across_tables ?? 0),
          max_hop_depth: Number(payload.max_hop_depth ?? 0),
          single_table_score: Number(payload.single_table_score ?? 0),
          relicl_score: Number(payload.relicl_score ?? 0),
          relative_lift_pct: Number(payload.relative_lift_pct ?? 0),
          scored_entities_count: Number(payload.scored_entities_count ?? 0),
          edges: Array.isArray(payload.edges) ? payload.edges : [],
          table_attributions: Array.isArray(payload.table_attributions) ? payload.table_attributions : [],
          top_signals: Array.isArray(payload.top_signals) ? payload.top_signals : [],
          preview_columns: Array.isArray(payload.preview_columns) ? payload.preview_columns : [],
          preview_rows: Array.isArray(payload.preview_rows) ? payload.preview_rows : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "telemetry_anomalies") {
    return (
      <TelemetryExplorer
        payload={{
          ...payload,
          num_sensors: Number(payload.num_sensors ?? 0),
          num_timesteps: Number(payload.num_timesteps ?? 0),
          horizon: Number(payload.horizon ?? 0),
          prob_threshold: Number(payload.prob_threshold ?? 0.999),
          anomalous_sensors_count: Number(payload.anomalous_sensors_count ?? 0),
          peak_anomaly_prob: Number(payload.peak_anomaly_prob ?? 0),
          peak_surprise_score: Number(payload.peak_surprise_score ?? 0),
          timestamps: Array.isArray(payload.timestamps) ? payload.timestamps : [],
          step_indices: Array.isArray(payload.step_indices) ? payload.step_indices : [],
          future_timestamps: Array.isArray(payload.future_timestamps) ? payload.future_timestamps : [],
          root_cause_ranking: Array.isArray(payload.root_cause_ranking) ? payload.root_cause_ranking : [],
          sensor_tracks: Array.isArray(payload.sensor_tracks) ? payload.sensor_tracks : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "geometry_3d") {
    if (!payload.source_image_uri || !payload.depth_png_uri) {
      return (
        <div className="flex h-full items-center justify-center p-8 text-xs text-slate-400">
          Incomplete 3D geometry artifact (missing depth or source image URIs).
        </div>
      );
    }
    return (
      <Geometry3DViewer
        payload={{
          ...payload,
          fov_x_deg: Number(payload.fov_x_deg ?? 60),
          fov_y_deg: Number(payload.fov_y_deg ?? 45),
          depth_min_m: Number(payload.depth_min_m ?? 0),
          depth_median_m: Number(payload.depth_median_m ?? 0),
          depth_max_m: Number(payload.depth_max_m ?? 0),
          valid_mask_pct: Number(payload.valid_mask_pct ?? 100),
          image_width: Number(payload.image_width ?? 640),
          image_height: Number(payload.image_height ?? 480),
          grid_width: Number(payload.grid_width ?? 0),
          grid_height: Number(payload.grid_height ?? 0),
          normal_png_uri: payload.normal_png_uri || payload.depth_png_uri,
          points_grid: Array.isArray(payload.points_grid) ? payload.points_grid : [],
          normals_grid: Array.isArray(payload.normals_grid) ? payload.normals_grid : [],
          depth_histogram: Array.isArray(payload.depth_histogram) ? payload.depth_histogram : [],
          measurements: Array.isArray(payload.measurements) ? payload.measurements : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "vision_segmentation") {
    if (!payload.source_image_uri || !payload.mask_rgba_uri) {
      return (
        <div className="flex h-full items-center justify-center p-8 text-xs text-slate-400">
          Incomplete segmentation artifact (missing image layer URIs).
        </div>
      );
    }
    return (
      <VisionSegmentViewer
        payload={{
          ...payload,
          prompts: Array.isArray(payload.prompts) ? payload.prompts : [],
          class_colors: payload.class_colors ?? {},
          class_counts: payload.class_counts ?? {},
          total_instances: Number(payload.total_instances ?? 0),
          total_coverage_pct: Number(payload.total_coverage_pct ?? 0),
          box_threshold: Number(payload.box_threshold ?? 0.28),
          image_width: Number(payload.image_width ?? 640),
          image_height: Number(payload.image_height ?? 640),
          overlay_png_uri: payload.overlay_png_uri || payload.source_image_uri,
          instances: Array.isArray(payload.instances) ? payload.instances : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (payload.chart_type === "vision_anomaly") {
    if (!payload.source_image_uri || !payload.heatmap_rgba_uri) {
      return (
        <div className="flex h-full items-center justify-center p-8 text-xs text-slate-400">
          Incomplete vision anomaly artifact (missing image layer URIs).
        </div>
      );
    }
    return (
      <VisionAnomalyViewer
        payload={{
          ...payload,
          anomaly_score: Number(payload.anomaly_score ?? 0),
          threshold: Number(payload.threshold ?? 0.5),
          defect_coverage_pct: Number(payload.defect_coverage_pct ?? 0),
          image_width: Number(payload.image_width ?? 512),
          image_height: Number(payload.image_height ?? 512),
          heatmap_full_uri: payload.heatmap_full_uri || payload.heatmap_rgba_uri,
          overlay_png_uri: payload.overlay_png_uri || payload.source_image_uri,
          regions: Array.isArray(payload.regions) ? payload.regions : [],
          score_histogram: Array.isArray(payload.score_histogram) ? payload.score_histogram : [],
        }}
        outputUri={outputUri}
      />
    );
  }

  if (!payload.validation_metric) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-xs text-slate-400">
        Incomplete tabular insights artifact.
      </div>
    );
  }

  return (
    <TabularExplorer
      payload={{
        ...payload,
        leakage_columns_dropped: Array.isArray(payload.leakage_columns_dropped)
          ? payload.leakage_columns_dropped
          : [],
        top_drivers: Array.isArray(payload.top_drivers) ? payload.top_drivers : [],
        prediction_distribution: payload.prediction_distribution ?? {},
        preview_rows: Array.isArray(payload.preview_rows) ? payload.preview_rows : [],
      }}
      outputUri={outputUri}
    />
  );
}

export function SpecialistCanvas({
  payload,
  outputUri,
  loading,
}: {
  payload: CanvasPayload | null;
  outputUri?: string | null;
  loading: boolean;
}) {
  if (loading) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-sm text-slate-400">
        Loading specialist artifact from RustFS...
      </div>
    );
  }

  if (!payload) {
    return (
      <div className="flex h-full flex-col items-center justify-center p-10 text-center">
        <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-slate-800 bg-slate-900 text-emerald-400">
          <Layers className="h-7 w-7" />
        </div>
        <h3 className="mt-4 text-base font-semibold text-slate-200">
          Specialist Visual Canvas
        </h3>
        <p className="mt-2 max-w-lg text-xs leading-relaxed text-slate-400">
          Attach any CSV, Parquet, PDF, or inspection image—or load a 1-click sample in the chat—to
          orchestrate <span className="text-emerald-400">Chronos-3</span>,{" "}
          <span className="text-sky-400">TabICLv2</span>,{" "}
          <span className="text-amber-400">IBM Docling</span>,{" "}
          <span className="text-rose-400">Anomalib WinCLIP</span>, and{" "}
          <span className="text-slate-200">DuckDB SQL</span>.
        </p>
        <div className="mt-6 grid max-w-2xl grid-cols-2 gap-3 text-left text-xs">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="flex items-center gap-1.5 font-medium text-emerald-400">
              <Sparkles className="h-3.5 w-3.5" /> Chronos-3 Forecasting
            </div>
            <p className="mt-1 text-[11px] text-slate-400">
              Probabilistic P10–P90 fan charts, rolling MASE backtests, and promo steering.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="flex items-center gap-1.5 font-medium text-sky-400">
              <Cpu className="h-3.5 w-3.5" /> TabICLv2 Tabular
            </div>
            <p className="mt-1 text-[11px] text-slate-400">
              In-context churn, risk & pricing prediction with automatic leakage blocking.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="flex items-center gap-1.5 font-medium text-amber-400">
              <FileText className="h-3.5 w-3.5" /> Docling PDF-to-Parquet
            </div>
            <p className="mt-1 text-[11px] text-slate-400">
              Recovers typed Parquet tables from messy PDFs and invoices for instant SQL & forecasting.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="flex items-center gap-1.5 font-medium text-rose-400">
              <ScanEye className="h-3.5 w-3.5" /> Anomalib Visual Defects
            </div>
            <p className="mt-1 text-[11px] text-slate-400">
              Pure WinCLIP defect localization with live 60fps threshold & opacity sliders.
            </p>
          </div>
        </div>
      </div>
    );
  }

  const resetKey = `${payload.chart_type}-${outputUri ?? ""}`;
  return (
    <CanvasErrorBoundary resetKey={resetKey}>
      {renderNormalizedCanvas(payload, outputUri)}
    </CanvasErrorBoundary>
  );
}
