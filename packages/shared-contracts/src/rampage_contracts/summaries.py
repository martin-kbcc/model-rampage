from __future__ import annotations

from typing import Annotated, Any, Literal
from pydantic import BaseModel, Field


class BacktestMetrics(BaseModel):
    metric_name: str = Field(..., description="Primary metric, e.g., MASE, WQL, ROC_AUC, RMSE")
    specialist_score: float
    baseline_name: str = Field(..., description="Comparison baseline, e.g., SeasonalNaive")
    baseline_score: float
    relative_improvement_pct: float


class ForecastSummary(BaseModel):
    domain: Literal["forecasting"] = "forecasting"
    model_used: str
    series_count: int
    horizon: int
    frequency: str
    context_note_applied: str | None = None
    backtest: BacktestMetrics
    peak_timestamp: str | None = None
    peak_median_value: float | None = None
    avg_p10_p90_band_width: float | None = None


class FeatureDriver(BaseModel):
    feature: str
    importance: float


class TabularSummary(BaseModel):
    domain: Literal["tabular"] = "tabular"
    model_used: str
    problem_type: Literal["binary", "multiclass", "regression"]
    target_column: str
    rows_scored: int
    leakage_columns_dropped: list[str] = Field(default_factory=list)
    validation_metric: BacktestMetrics
    top_drivers: list[FeatureDriver] = Field(default_factory=list)
    prediction_distribution: dict[str, float] = Field(default_factory=dict)


class ExtractedTableInfo(BaseModel):
    table_index: int
    page_number: int = 1
    row_count: int
    column_count: int
    columns: list[str] = []
    parquet_uri: str


class DocumentSummary(BaseModel):
    domain: Literal["documents"] = "documents"
    model_used: str
    page_count: int
    tables_extracted: int
    primary_table_uri: str | None = None
    primary_table_rows: int = 0
    primary_table_columns: list[str] = []
    markdown_uri: str | None = None
    tables: list[ExtractedTableInfo] = []


class DefectRegion(BaseModel):
    region_id: int
    bbox: list[int]
    peak_score: float
    mean_score: float = 0.0
    area_pct: float
    centroid: list[int]


class VisionAnomalySummary(BaseModel):
    domain: Literal["vision"] = "vision"
    model_used: str
    object_name: str
    k_shot: int = 0
    anomaly_score: float
    map_min: float = 0.0
    map_max: float = 1.0
    threshold: float = 0.5
    is_anomalous: bool
    defect_coverage_pct: float = 0.0
    defect_regions_count: int = 0
    regions: list[DefectRegion] = []
    source_image_uri: str | None = None
    heatmap_rgba_uri: str | None = None
    overlay_png_uri: str | None = None


class SegmentedInstanceSummary(BaseModel):
    instance_id: int
    label: str
    confidence: float
    sam_iou: float = 0.0
    bbox: list[int]
    area_px: int
    area_pct: float
    centroid: list[int]


class VisionSegmentationSummary(BaseModel):
    domain: Literal["segmentation"] = "segmentation"
    model_used: str
    prompts: list[str] = []
    total_instances: int
    class_counts: dict[str, int] = {}
    total_coverage_pct: float = 0.0
    box_threshold: float = 0.28
    instances_parquet_uri: str | None = None
    source_image_uri: str | None = None
    mask_rgba_uri: str | None = None
    overlay_png_uri: str | None = None
    top_instances: list[SegmentedInstanceSummary] = []


class Measurement3DPoint(BaseModel):
    label: str
    pixel: list[int]
    xyz_m: list[float]
    depth_m: float
    normal: list[float] = []


class PairMeasurement3D(BaseModel):
    point_a: Measurement3DPoint
    point_b: Measurement3DPoint
    distance_3d_m: float
    delta_xyz_m: list[float]
    surface_angle_deg: float | None = None


class Geometry3DSummary(BaseModel):
    domain: Literal["geometry_3d"] = "geometry_3d"
    model_used: str
    fov_x_deg: float
    fov_y_deg: float
    depth_min_m: float
    depth_median_m: float
    depth_max_m: float
    valid_mask_pct: float = 100.0
    points_parquet_uri: str | None = None
    source_image_uri: str | None = None
    depth_png_uri: str | None = None
    normal_png_uri: str | None = None
    measurements: list[PairMeasurement3D] = []


class SensorRootCauseItem(BaseModel):
    sensor: str
    rank_by_onset: int
    onset_step: int
    onset_timestamp: str
    lead_steps: int = 0
    peak_step: int
    peak_timestamp: str
    peak_anomaly_prob: float = 0.0
    peak_surprise: float
    toto_peak_surprise: float = 0.0
    moment_peak_error: float = 0.0
    observed_at_peak: float
    expected_p50_at_peak: float


class TelemetrySummary(BaseModel):
    domain: Literal["telemetry"] = "telemetry"
    model_used: str
    num_sensors: int
    num_timesteps: int
    horizon: int = 0
    prob_threshold: float = 0.999
    threshold_sigma: float = 4.5
    peak_anomaly_prob: float = 0.0
    anomalous_sensors_count: int
    primary_root_cause_sensor: str | None = None
    incident_start_timestamp: str | None = None
    peak_surprise_score: float = 0.0
    anomalies_parquet_uri: str | None = None
    root_cause_ranking: list[SensorRootCauseItem] = []


class RelationalEdgeInfo(BaseModel):
    child_table: str
    fk_column: str
    parent_table: str
    pk_column: str
    hop_depth: int = 1
    coverage_pct: float = 100.0
    mean_fanout: float = 1.0


class RelationalTableAttribution(BaseModel):
    table_name: str
    hop_depth: int
    row_count: int
    column_count: int
    attribution_share_pct: float
    top_signal: str


class RelationalSummary(BaseModel):
    domain: Literal["relational"] = "relational"
    model_used: str
    target_table: str
    target_column: str
    problem_type: str
    tables_count: int
    total_rows_across_tables: int
    max_hop_depth: int
    metric_name: str
    single_table_score: float
    relicl_score: float
    relative_lift_pct: float
    scored_entities_count: int
    predictions_parquet_uri: str | None = None
    edges: list[RelationalEdgeInfo] = []
    table_attributions: list[RelationalTableAttribution] = []


class SpectralBandShift(BaseModel):
    band_code: str
    band_name: str
    wavelength_nm: int
    mean_divergence_sigma: float
    hotspot_observed_refl: float
    hotspot_predicted_refl: float


class EoSpectralSummary(BaseModel):
    domain: Literal["eo_spectral"] = "eo_spectral"
    model_used: str
    inference_mode: str
    num_bands: int
    num_timestamps: int
    image_width: int
    image_height: int
    spatial_resolution_m: float = 30.0
    divergence_threshold: float = 0.65
    peak_divergence_sigma: float
    changed_area_pct: float
    changed_area_ha: float
    dominant_divergent_band: str
    patches_parquet_uri: str | None = None
    true_color_png_uri: str | None = None
    false_color_swir_png_uri: str | None = None
    counterfactual_rgb_png_uri: str | None = None
    band_shifts: list[SpectralBandShift] = []


class BatchInferenceSummary(BaseModel):
    domain: Literal["batch"] = "batch"
    job_id: str
    target_service_id: str
    target_domain: str
    model_used: str
    staging_mode: str
    nvme_cache_hit: bool = False
    nvme_staging_ms: float = 0.0
    execution_engine: str = 'ray_data'
    total_items: int
    completed_items: int
    failed_items: int = 0
    throughput_items_per_sec: float = 0.0
    vram_evicted_services: list[str] = []
    batch_parquet_uri: str | None = None
    aggregate_metrics: dict[str, float | int | str] = {}


class AudioSegmentItem(BaseModel):
    segment_id: int
    record_type: Literal["speech", "acoustic_event"] = "speech"
    start_s: float
    end_s: float
    speaker: str
    transcript: str = ""
    acoustic_label: str = ""
    anomaly_prob: float = 0.0
    is_anomalous: bool = False


class AudioIntelligenceSummary(BaseModel):
    domain: Literal["audio"] = "audio"
    model_used: str
    asr_model: str
    acoustic_model: str
    duration_s: float
    sample_rate_hz: int
    num_channels: int
    detected_language: str
    num_speakers: int
    utterance_count: int
    word_count: int
    anomalous_window_count: int
    peak_anomaly_prob: float
    dominant_acoustic_anomaly: str
    full_transcript_preview: str
    events_parquet_uri: str | None = None
    audio_wav_uri: str | None = None
    top_segments: list[AudioSegmentItem] = []


class TrackedObjectItem(BaseModel):
    track_id: int
    label: str
    frames_seen: int
    first_seen_s: float
    last_seen_s: float
    duration_s: float
    crossed_line: bool = False
    crossing_direction: str = "none"
    crossing_time_s: float | None = None
    zone_dwell_s: float = 0.0
    is_high_dwell: bool = False
    avg_speed_px_s: float = 0.0
    mean_confidence: float = 0.0
    mean_area_pct: float = 0.0


class VideoTrackingSummary(BaseModel):
    domain: Literal["video"] = "video"
    model_used: str
    prompts: list[str]
    duration_s: float
    fps: float
    total_frames: int
    analyzed_frames: int
    frame_width: int
    frame_height: int
    unique_tracks_total: int
    class_track_counts: dict[str, int]
    line_crossings_total: int
    line_crossings_by_direction: dict[str, int]
    high_dwell_track_count: int
    max_zone_dwell_s: float
    peak_concurrent_objects: int
    annotated_video_uri: str | None = None
    keyframe_png_uri: str | None = None
    tracks_parquet_uri: str | None = None
    top_tracks: list[TrackedObjectItem] = []


class OptimizationConstraintStatus(BaseModel):
    name: str
    used: float
    limit: float
    utilization_pct: float
    is_binding: bool = False
    marginal_shadow_value: float = 0.0


class OptimizationDecisionItem(BaseModel):
    item_id: str
    label: str
    category: str = "General"
    min_bound: float
    max_bound: float
    recommended_units: float
    unit_cost: float
    unit_net_benefit: float
    allocated_cost: float
    expected_net_benefit: float
    fulfillment_pct: float
    allocation_status: str


class PrescriptiveOptimizationSummary(BaseModel):
    domain: Literal["optimization"] = "optimization"
    model_used: str
    solver_status: str
    objective_sense: Literal["maximize", "minimize"] = "maximize"
    integer_decisions: bool = True
    num_decision_items: int
    funded_items_count: int
    full_demand_items_count: int
    optimal_objective_value: float
    baseline_objective_value: float
    net_gain_vs_baseline: float
    improvement_vs_baseline_pct: float
    total_budget_used: float
    total_budget_limit: float
    optimality_gap_pct: float = 0.0
    constraints: list[OptimizationConstraintStatus] = []
    plan_parquet_uri: str | None = None
    top_decisions: list[OptimizationDecisionItem] = []


class CausalSegmentBreakdown(BaseModel):
    segment: str
    count: int
    share_pct: float
    mean_uplift: float
    mean_baseline_outcome: float
    net_profit_impact: float
    recommended_action: str


class CausalCustomerItem(BaseModel):
    entity_id: str
    uplift_segment: str
    recommended_action: str
    baseline_control_outcome: float
    treated_expected_outcome: float
    cate_uplift: float
    cate_ci_low: float
    cate_ci_high: float
    expected_net_profit_lift: float


class CausalUpliftSummary(BaseModel):
    domain: Literal["causal"] = "causal"
    model_used: str
    treatment_column: str
    outcome_column: str
    outcome_kind: Literal["binary", "continuous"] = "binary"
    historical_rows_used: int
    rows_scored: int
    treated_rate_pct: float
    ate_estimate: float
    naive_diff_in_means: float
    confounding_bias_detected: bool = False
    value_per_outcome_unit: float
    treatment_cost_per_unit: float
    persuadables_count: int
    sure_things_count: int
    lost_causes_count: int
    do_not_disturb_count: int
    optimal_policy_net_gain: float
    treat_all_net_gain: float
    savings_vs_treat_all: float
    budget_saved_pct: float
    qini_auc_score: float
    uplift_parquet_uri: str | None = None
    segments: list[CausalSegmentBreakdown] = []
    top_persuadables: list[CausalCustomerItem] = []


class RagCitationItem(BaseModel):
    citation_tag: str
    rank: int
    doc_name: str
    source_modality: str = "document"
    section_title: str
    location_label: str
    bm25_score: float
    dense_score: float
    rrf_score: float
    rerank_score: float
    verbatim_quote: str
    quote_start_char: int = 0
    quote_end_char: int = 0
    chunk_text: str


class RagKnowledgeSummary(BaseModel):
    domain: Literal["rag"] = "rag"
    model_used: str
    embedding_model: str
    reranker_model: str
    generator_used: str
    query: str
    synthesized_answer: str
    abstained_unanswerable: bool = False
    groundedness_score: float
    top_rerank_score: float
    documents_indexed: int
    total_chunks_indexed: int
    hybrid_candidates_evaluated: int
    index_cache_hit: bool = False
    citations_parquet_uri: str | None = None
    citations: list[RagCitationItem] = []


class CodeFileChangeItem(BaseModel):
    file_path: str
    language: str
    change_type: Literal["modified", "added", "unchanged"] = "modified"
    lines_added: int = 0
    lines_removed: int = 0
    syntax_valid: bool = True
    symbols_touched: list[str] = []
    unified_diff: str = ""


class CodeEngineeringSummary(BaseModel):
    domain: Literal["coding"] = "coding"
    model_used: str
    hardware_profile: str
    task_prompt: str
    solution_overview: str
    repo_files_indexed: int
    context_files_selected: int
    files_changed_count: int
    total_lines_added: int
    total_lines_removed: int
    syntax_checks_passed: bool = True
    verification_status: Literal["tests_passed", "syntax_verified", "tests_failed"] = "syntax_verified"
    initial_tests_passed: int = 0
    initial_tests_failed: int = 0
    sandbox_tests_passed: int = 0
    sandbox_tests_failed: int = 0
    self_repair_attempts: int = 0
    generation_tok_per_s: float = 0.0
    patched_archive_uri: str | None = None
    changes_parquet_uri: str | None = None
    file_changes: list[CodeFileChangeItem] = []


class VerticalSummary(BaseModel):
    domain: Literal["vertical"] = "vertical"
    vertical_name: str
    model_used: str
    license_spdx: str = "Apache-2.0"
    items_processed: int
    headline_findings: dict[str, Any] = Field(default_factory=dict)
    confidence_summary: dict[str, float] = Field(default_factory=dict)


DomainSummary = Annotated[
    ForecastSummary | TabularSummary | DocumentSummary | VisionAnomalySummary | VisionSegmentationSummary | Geometry3DSummary | TelemetrySummary | RelationalSummary | EoSpectralSummary | BatchInferenceSummary | AudioIntelligenceSummary | VideoTrackingSummary | PrescriptiveOptimizationSummary | CausalUpliftSummary | RagKnowledgeSummary | CodeEngineeringSummary | VerticalSummary,
    Field(discriminator="domain"),
]
