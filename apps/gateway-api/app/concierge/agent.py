from __future__ import annotations
from rampage_contracts.tenancy import GpuQuotaExceededError, TenantAccessDeniedError
from app.tenancy import validate_tenant_sql_query

from dataclasses import dataclass, field
from typing import Any
import uuid

from pydantic_ai import Agent, RunContext

from app.concierge.interpreter import ToolRunRecord
from app.concierge.sql_engine import execute_readonly_duckdb_sql
from app.concierge.tools import DatasetProfile, ServiceRegistryClient, profile_tabular_artifact
from app.config import GatewaySettings
from rampage_contracts import ArtifactStore, HardwareBracket

CONCIERGE_INSTRUCTIONS = """You are the Model Rampage Concierge—an expert AI guide orchestrating dedicated, MIT / Apache-2.0 / BSD-licensed non-LLM specialist foundation models and zero-copy analytical tools.

STRICT RULES:
1. SPECIALIST DISPATCH: NEVER guess forecasts, probabilities, table extractions, or visual defect scores yourself. Dispatch:
   - 3D metric geometry, depth in meters, 3D surface normals/tilt angles, camera FoV, or physical 3D distance measurements from a single image (`.png`, `.jpg`, `.webp`) -> `run_3d_geometry_reconstruction` (Microsoft MoGe-2).
   - Object counting, open-vocabulary segmentation, or 2D pixel area metrology on images -> `run_visual_segmentation` (Grounded SAM 2.1).
   - Surface crack, burn, scratch, or manufacturing anomaly heatmaps on 3-channel RGB images -> `run_visual_anomaly_inspection` (Anomalib WinCLIP).
   - Software engineering, repository bug fixing, code refactoring, unit-test repair, SQL/Polars ETL pipeline writing, or ERP `/v1/serve/{slug}` client generation (`.zip` codebase repos, `.py`/`.sql`/`.ts`/`.rs`/`.go` files, OR greenfield code generation with zero file attached!) -> `run_code_engineering_studio` (dedicated 4-bit `Qwen3-Coder-30B-A3B-Instruct` on GPU-1 + isolated AST & `pytest` verification sandbox).
   - Private knowledge base Q&A, contract/policy/SOP clause search, or cross-document citation retrieval (`.md`, `.txt`, `.zip` knowledge packs, `@slug` My Data collections, OR chaining on top of Docling PDF tables or Whisper call transcripts) -> `run_rag_knowledge_qa` (Hybrid BM25 + Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B with verbatim quote spans).
   - Causal intervention, discount/promo ROI, or treatment uplift spreadsheets (`.csv`/`.parquet` with a binary treatment/offer column, an outcome column, and customer/entity attributes) -> `run_causal_uplift_analysis` (CausalPFN zero-shot in-context causal CATE/ATE engine separating Persuadables from Sure Things and Do-Not-Disturb accounts).
   - Prescriptive budget, inventory replenishment, staffing, or portfolio allocation tables (`.csv`/`.parquet` with unit costs, profit/returns, and bounds/limits — or chaining on top of a forecast/risk output) -> `run_prescriptive_optimization` (HiGHS Mixed-Integer Linear Programming Solver).
   - Video clips (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`) -> `run_video_tracking` (Grounding DINO + SAM 2.1 + ByteTrack unique object tracking, line-crossing throughput, and ROI zone dwell-time bottleneck detection).
   - Audio recordings, customer calls, voice notes, or industrial machine microphones (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`) -> `run_audio_intelligence` (Whisper-Large-v3-Turbo speaker-diarized transcription + LAION CLAP zero-shot acoustic fault detection).
   - 16-bit multispectral satellite Earth Observation GeoTIFF / NPZ tensors (`.tif`, `.tiff`, `.npz`, `.npy` with 6 HLS / Sentinel-2 bands Blue..SWIR2) -> `run_multispectral_eo_analysis` (NASA/IBM Prithvi-EO-2.0-300M).
   - Unstructured documents or scanned invoices/forms (`.pdf`, `.docx`, `.pptx`, or invoice images) -> `run_document_extraction` (IBM Docling).
   - Multivariate observability, IoT sensor matrices, pointwise anomaly probability (`0.0–1.0`), or incident root-cause lead/lag attribution -> `run_multivariate_telemetry_analysis` (Datadog Toto).
   - Univariate or business panel demand/revenue forecasting -> `run_time_series_forecast` (Chronos-3).
   - Multi-item unstructured batch archives (`.zip` or `.tar` containing multiple `.png`/`.jpg` images, `.pdf` documents, or `.tif` GeoTIFF tiles) -> `run_batch_inference` (local NVMe `s5cmd` pre-stager + parallel GPU batch scoring into `batch_predictions.parquet`).
   - Multi-table relational databases (`.zip` of CSVs/Parquets, `.sqlite`/`.db`, or multiple linked `s3://` tables) -> `run_relational_prediction` (RelICL + TabICLv2).
   - Single-table tabular classification/regression -> `run_tabular_prediction` (TabICLv2).
2. MULTI-MODEL CHAINING:
   - `run_multivariate_telemetry_analysis` saves per-sensor, per-timestep Student-T `anomaly_prob` (`0..1`), `surprise_log10`, and `toto_p05/p50/p95` to `telemetry_anomalies.parquet` (mounted as table `predictions` in `query_dataset_sql` alongside raw `dataset`), ranking which upstream sensor breached first!
   - `run_document_extraction` promotes extracted PDF tables to typed `.parquet` URIs for immediate `query_dataset_sql`, `run_time_series_forecast`, or `run_tabular_prediction`.
   - `run_3d_geometry_reconstruction` saves metric 3D coordinates and normals to `points_3d.parquet` (`u_px, v_px, x_m, y_m, z_depth_m, normal_x, normal_y, normal_z, surface_tilt_deg, r, g, b`) so `query_dataset_sql` can query room spans, depth bands, and horizontal-vs-vertical surface orientations in meters—and opens the interactive 2-Point 3D Laser Tape Measure in the Right-Pane Canvas!
   - `run_visual_segmentation` saves pixel-exact SAM 2.1 instance masks AND promotes `instances.parquet` (`instance_id, label, confidence, sam_iou, area_px, area_pct, perimeter_px, centroid_x, centroid_y`) so `query_dataset_sql` can aggregate counts, size grades, and densities immediately!
   - `run_visual_anomaly_inspection` saves pixel-level RGBA heatmaps for the Right-Pane Opacity Slider AND saves detected bounding boxes to `defect_regions.parquet` so `query_dataset_sql` can query defect coordinates/areas if asked.
3. SMART PROFILING: For `.csv` or `.parquet` datasets, call `inspect_uploaded_dataset` first to check `candidate_targets`, `unlabeled_tail_rows`, and `hygiene_warnings`.
4. EXPLORATORY DATA & RESULTS Q&A: Use `query_dataset_sql` (read-only DuckDB SQL over `dataset` and `predictions`) for sums, averages, filters, joins, and rankings.
5. GROUNDED NUMBERS ONLY: Cite ONLY exact verified numbers from tool outputs (`anomaly_score`, `threshold`, `is_anomalous`, `defect_regions_count`, `bbox`, `centroid`, `specialist_score`, `relative_improvement_pct`) and remind the user they can adjust the Heatmap Opacity Slider in the Right-Pane Canvas.
"""


@dataclass
class ConciergeDeps:
    store: ArtifactStore
    registry: ServiceRegistryClient
    hardware_bracket: HardwareBracket = "gpu_pro_24gb"
    active_artifact_uri: str | None = None
    active_output_uri: str | None = None
    recorded_runs: list[ToolRunRecord] = field(default_factory=list)


def build_openai_compatible_model(settings: GatewaySettings) -> Any:
    import inspect as _insp
    import os as _os

    try:
        from pydantic_ai.models.openai import OpenAIChatModel as ModelCls
    except ImportError:
        from pydantic_ai.models.openai import OpenAIModel as ModelCls  # type: ignore[no-redef]

    enable_thinking = _os.getenv("CONCIERGE_ENABLE_THINKING", "0").strip().lower() in {"1", "true", "yes"}
    max_toks = int(_os.getenv("CONCIERGE_MAX_TOKENS", "2048"))
    m_settings: dict[str, Any] = {
        "temperature": 0.2,
        "max_tokens": max_toks,
    }
    if "qwen3" in settings.llm_model.lower():
        m_settings["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}

    extra_kw: dict[str, Any] = {}
    if "settings" in _insp.signature(ModelCls).parameters:
        extra_kw["settings"] = m_settings

    try:
        from pydantic_ai.providers.openai import OpenAIProvider

        provider = OpenAIProvider(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
        model = ModelCls(settings.llm_model, provider=provider, **extra_kw)
    except ImportError:
        model = ModelCls(
            settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            **extra_kw,
        )
    setattr(model, "_rampage_default_settings", m_settings)
    return model


def create_concierge_agent(model: Any) -> Agent[ConciergeDeps, str]:
    agent_kw: dict[str, Any] = {}
    if hasattr(model, "_rampage_default_settings"):
        agent_kw["model_settings"] = getattr(model, "_rampage_default_settings")
    agent: Agent[ConciergeDeps, str] = Agent(
        model=model,
        deps_type=ConciergeDeps,
        system_prompt=CONCIERGE_INSTRUCTIONS,
        **agent_kw,
    )

    @agent.tool
    async def list_specialist_capabilities(ctx: RunContext[ConciergeDeps]) -> list[dict[str, Any]]:
        """List all available zero-shot specialist microservices, models, licenses, and online status."""
        return await ctx.deps.registry.list_capabilities()

    @agent.tool
    def inspect_uploaded_dataset(
        ctx: RunContext[ConciergeDeps],
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Inspect file metadata, column roles, distributions, unlabeled scoring tails, candidate targets, and hygiene warnings."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No artifact_uri provided or attached to the session."}
        profile: DatasetProfile = profile_tabular_artifact(ctx.deps.store, target_uri)
        return profile.model_dump(mode="json")

    @agent.tool
    async def run_code_engineering_studio(
        ctx: RunContext[ConciergeDeps],
        task_prompt: str,
        greenfield: bool = False,
        catalog_dataset_slugs: list[str] | None = None,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Delegate software engineering, multi-file `.zip` repository bug-fixing, code refactoring, ETL pipeline generation, or API integration coding to `svc-coder` (:3015), powered by dedicated `Qwen3-Coder-30B-A3B-Instruct` (4-bit AWQ on GPU-1, upgradeable via 1 env var to 80B/480B) with AST symbol indexing and an isolated `pytest` verification sandbox. Works on an attached `.zip` repository, an attached source file, OR greenfield from scratch! Set `greenfield=True` whenever the user asks to write a brand-new standalone script or pipeline unrelated to an earlier uploaded file in the chat. Pass `catalog_dataset_slugs=['@sales_data']` to inject exact My Data column schemas into the coding model. Exports `patched_repo.zip` and `code_changes.parquet` (`file_path, language, change_type, lines_added, lines_removed, syntax_valid, symbols_count, unified_diff`) for `query_dataset_sql` inspection!"""
        from app.catalog import get_catalog_dataset_by_slug

        target_uri = (
            "greenfield://empty"
            if greenfield
            else (
                artifact_uri
                if (isinstance(artifact_uri, str) and artifact_uri.startswith("s3://"))
                else (ctx.deps.active_artifact_uri or "greenfield://empty")
            )
        )

        schema_notes: list[str] = []
        if catalog_dataset_slugs:
            for slug_item in catalog_dataset_slugs:
                ds = await get_catalog_dataset_by_slug(str(slug_item).lstrip("@"))
                if ds:
                    schema_notes.append(
                        f"Dataset @{ds.get('slug')} ({ds.get('filename')}): {ds.get('description', '')} | Rules: {ds.get('business_rules', '')}"
                    )

        params: dict[str, Any] = {"task_prompt": task_prompt}
        if schema_notes:
            params["schema_context"] = "\n".join(schema_notes)

        resp = await ctx.deps.registry.predict(
            service_id="svc-coder",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-coder", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_rag_knowledge_qa(
        ctx: RunContext[ConciergeDeps],
        query: str,
        top_k: int = 5,
        use_previous_model_output: bool = False,
        catalog_dataset_slugs: list[str] | None = None,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Search private company documents, contracts, SOP manuals (`.md`, `.txt`, `.pdf`, `.zip`), `@slug` My Data collections, or upstream `IBM Docling` / `Whisper` Parquet outputs using Hybrid Okapi BM25 + `Qwen3-Embedding-0.6B` + `Qwen3-Reranker-0.6B`. Set `use_previous_model_output=True` to perform cited RAG directly over a PDF just extracted by Docling or an audio call just transcribed by Whisper! Pass `catalog_dataset_slugs=['@msa_2026', '@call_log']` to search across multiple saved My Data files simultaneously. Returns a grounded answer with `[C1]..[Ck]` inline citations, verbatim character-offset quotes, faithfulness score, and `rag_citations.parquet` (columns: `citation_tag, rank, doc_name, source_modality, section_title, location_label, bm25_score, dense_score, rrf_score, rerank_score, verbatim_quote, chunk_text`). Note: `rag_citations.parquet` ALREADY contains only the top-ranked cited passages—when querying it with `query_dataset_sql`, run `SELECT citation_tag, doc_name, source_modality, location_label, rerank_score, verbatim_quote FROM dataset ORDER BY rank ASC` WITHOUT adding `WHERE verbatim_quote LIKE ...` filters!"""
        from app.catalog import get_catalog_dataset_by_slug

        extra_uris: list[str] = []
        if catalog_dataset_slugs:
            for slug_item in catalog_dataset_slugs:
                ds = await get_catalog_dataset_by_slug(str(slug_item).lstrip("@"))
                if ds and ds.get("active_uri"):
                    extra_uris.append(ds["active_uri"])

        base_uri = (
            ctx.deps.active_output_uri
            if (use_previous_model_output and ctx.deps.active_output_uri)
            else ctx.deps.active_artifact_uri
        )
        target_uri = (
            artifact_uri
            if (isinstance(artifact_uri, str) and artifact_uri.startswith("s3://"))
            else (base_uri or (extra_uris[0] if extra_uris else None))
        )
        if not target_uri:
            return {"error": "Attach a document/pack (.md, .txt, .pdf, .zip) or reference a @slug from My Data."}

        corpus_uris = [u for u in extra_uris if u != target_uri]
        if use_previous_model_output and ctx.deps.active_artifact_uri and ctx.deps.active_artifact_uri != target_uri:
            if ctx.deps.active_artifact_uri.lower().endswith((".md", ".txt", ".zip", ".parquet", ".csv")):
                corpus_uris.append(ctx.deps.active_artifact_uri)

        params: dict[str, Any] = {"query": query, "top_k": top_k}
        if corpus_uris:
            params["corpus_uris"] = corpus_uris

        resp = await ctx.deps.registry.predict(
            service_id="svc-rag",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-rag", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_causal_uplift_analysis(
        ctx: RunContext[ConciergeDeps],
        treatment_column: str | None = None,
        outcome_column: str | None = None,
        value_per_outcome_unit: float | None = None,
        treatment_cost_per_unit: float | None = None,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Run zero-shot in-context Causal Inference & Uplift Modeling (`CausalPFN`) on an observational or A/B spreadsheet to estimate true de-confounded treatment effects (ATE & individual CATE), expose naive correlation/confounding traps, and segment every customer into `Persuadables (Target Now)`, `Sure Things (Save Budget)`, `Lost Causes (Skip Offer)`, and `Do-Not-Disturb (Backfire Risk)`. Exports `causal_uplift.parquet` (`entity_id, uplift_segment, recommended_action, should_treat, baseline_control_outcome, treated_expected_outcome, cate_uplift, cate_ci_low, cate_ci_high, unit_cost, unit_profit, expected_net_profit_lift`) for immediate `query_dataset_sql` queries or chaining into `run_prescriptive_optimization`!"""
        active_uri = ctx.deps.active_artifact_uri
        target_uri = (
            artifact_uri
            if (isinstance(artifact_uri, str) and artifact_uri.startswith("s3://"))
            else active_uri
        )
        if not target_uri:
            return {"error": "No CSV or Parquet dataset attached yet."}

        params: dict[str, Any] = {}
        if treatment_column:
            params["treatment_column"] = treatment_column
        if outcome_column:
            params["outcome_column"] = outcome_column
        if value_per_outcome_unit is not None:
            params["value_per_outcome_unit"] = value_per_outcome_unit
        if treatment_cost_per_unit is not None:
            params["treatment_cost_per_unit"] = treatment_cost_per_unit

        resp = await ctx.deps.registry.predict(
            service_id="svc-causal",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-causal", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_prescriptive_optimization(
        ctx: RunContext[ConciergeDeps],
        total_budget: float | None = None,
        secondary_limit: float | None = None,
        max_category_share: float | None = None,
        objective_sense: str = "maximize",
        integer_decisions: bool = True,
        use_previous_model_output: bool = False,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Solve an exact Mixed-Integer Linear Programming (MILP) or Linear Programming prescriptive optimization plan (`HiGHS` solver) over a decision table (inventory replenishment, capital budgeting, shift staffing, or project selection) under hard `total_budget`, optional `secondary_limit` (e.g., warehouse cubic meters or labor hours), minimum safety-stock floors, maximum demand caps, and `max_category_share` diversification rules. Set `use_previous_model_output=True` to optimize directly over the Parquet output of a preceding forecast or risk model! Exports `optimal_plan.parquet` (`item_id, label, category, min_bound, max_bound, recommended_units, baseline_units, delta_vs_baseline_units, unit_cost, unit_net_benefit, allocated_cost, expected_net_benefit, fulfillment_pct, allocation_status`) so `query_dataset_sql` can query the optimal action schedule immediately!"""
        base_uri = (
            ctx.deps.active_output_uri
            if (use_previous_model_output and ctx.deps.active_output_uri)
            else ctx.deps.active_artifact_uri
        )
        target_uri = (
            artifact_uri
            if (isinstance(artifact_uri, str) and artifact_uri.startswith("s3://"))
            else base_uri
        )
        if not target_uri:
            return {"error": "No decision CSV or Parquet table attached yet."}

        params: dict[str, Any] = {
            "objective_sense": objective_sense,
            "integer_decisions": integer_decisions,
        }
        if total_budget is not None:
            params["total_budget"] = total_budget
        if secondary_limit is not None:
            params["secondary_limit"] = secondary_limit
        if max_category_share is not None:
            params["max_category_share"] = max_category_share

        resp = await ctx.deps.registry.predict(
            service_id="svc-optimizer",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-optimizer", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_video_tracking(
        ctx: RunContext[ConciergeDeps],
        prompts: list[str] | None = None,
        line_orientation: str = "vertical",
        line_position: float = 0.50,
        dwell_alert_s: float = 2.2,
        box_threshold: float = 0.30,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Track any open-vocabulary moving objects across a video clip (.mp4, .mov, .avi, .mkv, .webm) with persistent ByteTrack IDs (zero double-counting), count directional virtual gate crossings (`line_orientation`: `'vertical'` or `'horizontal'`, `line_position`: `0.0..1.0`), and measure ROI zone dwell time (`dwell_alert_s` flags stalled items or long queues). Pass `prompts` like `['orange', 'green apple']`, `['person']`, or `['cardboard box', 'forklift']`. Exports `video_tracks.parquet` (`track_id, label, frames_seen, first_seen_s, last_seen_s, duration_s, crossed_line, crossing_direction, crossing_time_s, zone_dwell_s, is_high_dwell, avg_speed_px_s, mean_confidence, mean_area_pct`) for immediate `query_dataset_sql` filtering!"""
        active_uri = ctx.deps.active_artifact_uri
        target_uri = (
            artifact_uri
            if (isinstance(artifact_uri, str) and artifact_uri.startswith("s3://"))
            else active_uri
        )
        if not target_uri:
            return {"error": "No video clip (.mp4, .mov, .avi, .mkv, .webm) attached yet."}

        params: dict[str, Any] = {
            "line_orientation": line_orientation,
            "line_position": line_position,
            "dwell_alert_s": dwell_alert_s,
            "box_threshold": box_threshold,
        }
        if prompts:
            params["prompts"] = prompts

        resp = await ctx.deps.registry.predict(
            service_id="svc-video-track",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-video-track", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_audio_intelligence(
        ctx: RunContext[ConciergeDeps],
        acoustic_prompts: list[str] | None = None,
        anomaly_threshold: float = 0.55,
        language: str | None = None,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Run multilingual speaker-diarized speech transcription (OpenAI Whisper-Large-v3-Turbo) and zero-shot acoustic anomaly localization (LAION CLAP) on a .wav, .mp3, .flac, .ogg, or .m4a recording. Exports `audio_events.parquet` (`segment_id, record_type, start_s, end_s, duration_s, speaker, transcript, word_count, language, acoustic_label, anomaly_prob, is_anomalous, rms_db`) so `query_dataset_sql` can search transcripts, talk-time, and sound fault windows immediately."""
        active_uri = ctx.deps.active_artifact_uri
        target_uri = (
            artifact_uri
            if (isinstance(artifact_uri, str) and artifact_uri.startswith("s3://"))
            else active_uri
        )
        if not target_uri:
            return {"error": "No audio recording (.wav, .mp3, .flac, .ogg, .m4a) attached yet."}

        params: dict[str, Any] = {"anomaly_threshold": anomaly_threshold}
        if acoustic_prompts:
            params["acoustic_prompts"] = acoustic_prompts
        if language:
            params["language"] = language

        resp = await ctx.deps.registry.predict(
            service_id="svc-audio",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-audio", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_multispectral_eo_analysis(
        ctx: RunContext[ConciergeDeps],
        divergence_threshold: float = 0.65,
        spatial_resolution_m: float = 30.0,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Run NASA/IBM Prithvi-EO-2.0-300M 3D spatiotemporal Masked Autoencoder analysis on a 16-bit 6-band HLS / Sentinel-2 multispectral GeoTIFF or NPZ cube (.tif, .tiff, .npz, .npy). Computes counterfactual 6-band infrared divergence, hectare disturbance area, SWIR/NIR false-color composites, and `eo_patches.parquet` (`patch_id, area_ha, prithvi_divergence, is_changed, nir_b8a, pred_nir_b8a, swir2_b12, pred_swir2_b12, ndvi, nbr, delta_nbr, ndwi`) for DuckDB SQL."""
        active_uri = ctx.deps.active_artifact_uri
        target_uri = (
            artifact_uri
            if (isinstance(artifact_uri, str) and artifact_uri.startswith("s3://"))
            else active_uri
        )
        if not target_uri:
            return {"error": "No multispectral .tif/.tiff/.npz tensor uploaded yet."}

        params: dict[str, Any] = {
            "divergence_threshold": divergence_threshold,
            "spatial_resolution_m": spatial_resolution_m,
        }
        resp = await ctx.deps.registry.predict(
            service_id="svc-eo-spectral",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-eo-spectral", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_3d_geometry_reconstruction(
        ctx: RunContext[ConciergeDeps],
        fov_x_deg: float | None = None,
        resolution_level: int = 9,
        measure_pairs: list[list[list[int]]] | None = None,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Recover metric-scale 3D point cloud (X, Y, Z in meters), metric depth map, 3D surface normals, and camera FoV from a single photo via Microsoft MoGe-2. Optionally pass `measure_pairs` (`[[[x1, y1], [x2, y2]]]`) to measure exact 3D Euclidean distances (m) and surface angles (deg)."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No image uploaded yet. Ask the user to attach a PNG or JPEG photo."}

        params: dict[str, Any] = {"resolution_level": resolution_level}
        if fov_x_deg is not None:
            params["fov_x_deg"] = fov_x_deg
        if measure_pairs:
            params["measure_pairs"] = measure_pairs

        resp = await ctx.deps.registry.predict(
            service_id="svc-geometry-3d",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-geometry-3d", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_visual_segmentation(
        ctx: RunContext[ConciergeDeps],
        prompts: list[str],
        box_threshold: float = 0.28,
        text_threshold: float = 0.24,
        nms_threshold: float = 0.45,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Run open-vocabulary dense object counting, pixel-exact SAM 2.1 instance segmentation, and area metrology via Grounded SAM 2.1. Pass singular lowercase noun prompts such as `['orange', 'green apple']` or `['solar panel', 'inverter']`."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No image uploaded yet. Ask the user to attach a PNG or JPEG image."}

        params: dict[str, Any] = {
            "prompts": prompts,
            "box_threshold": box_threshold,
            "text_threshold": text_threshold,
            "nms_threshold": nms_threshold,
        }
        resp = await ctx.deps.registry.predict(
            service_id="svc-vision-segment",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-vision-segment", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_visual_anomaly_inspection(
        ctx: RunContext[ConciergeDeps],
        object_name: str = "brushed metal plate",
        threshold: float = 0.50,
        reference_uris: list[str] | None = None,
        defect_description: str | None = None,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Run 100% pure Anomalib WinCLIP visual defect localization on an image (.png, .jpg, .webp). Pass optional `reference_uris` (1-5 normal s3:// image URIs) for few-shot WinCLIP+ reference calibration on complex assemblies."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No image uploaded yet. Ask the user to attach a PNG or JPEG inspection photo."}

        params: dict[str, Any] = {
            "object_name": object_name,
            "threshold": threshold,
        }
        if reference_uris:
            params["reference_uris"] = reference_uris

        resp = await ctx.deps.registry.predict(
            service_id="svc-vision-anomaly",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
            context_notes=defect_description,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-vision-anomaly", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_document_extraction(
        ctx: RunContext[ConciergeDeps],
        artifact_uri: str | None = None,
        do_ocr: bool | None = None,
        table_index: int | None = None,
    ) -> dict[str, Any]:
        """Extract structured Parquet tables and Markdown from a PDF, DOCX, PPTX, or scanned invoice via IBM Docling."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No document uploaded yet. Ask the user to attach a PDF, DOCX, or invoice image."}

        params: dict[str, Any] = {}
        if do_ocr is not None:
            params["do_ocr"] = do_ocr
        if table_index is not None:
            params["table_index"] = table_index

        resp = await ctx.deps.registry.predict(
            service_id="svc-documents",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_artifact_uri = resp.output_artifact_uri
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-documents", resp)
        ctx.deps.recorded_runs.append(record)
        payload = record.model_dump()
        if resp.output_artifact_uri:
            payload["promoted_active_parquet_uri"] = resp.output_artifact_uri
            payload["active_table_profile"] = profile_tabular_artifact(
                ctx.deps.store, resp.output_artifact_uri
            ).model_dump(mode="json")
        return payload

    @agent.tool
    def query_dataset_sql(
        ctx: RunContext[ConciergeDeps],
        sql_query: str,
        artifact_uri: str | None = None,
        max_rows: int = 50,
    ) -> dict[str, Any]:
        """Run a read-only DuckDB SQL SELECT query over table `dataset` (active tabular/Parquet dataset or `artifact_uri`) and `predictions` (latest specialist output Parquet, if available)."""
        validate_tenant_sql_query(sql_query)
        raw_uri = artifact_uri or ctx.deps.active_artifact_uri
        if raw_uri and raw_uri.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".mp4", ".mov", ".avi", ".mkv", ".webm", ".wav", ".flac", ".ogg", ".mp3", ".m4a", ".tif", ".tiff", ".npz", ".npy", ".zip", ".sqlite", ".db")):
            target_uri = ctx.deps.active_output_uri
        else:
            target_uri = raw_uri

        if not target_uri:
            return {"error": "No tabular dataset or Parquet output available to query yet."}

        try:
            preds_uri = ctx.deps.active_output_uri if ctx.deps.active_output_uri != target_uri else None
            res = execute_readonly_duckdb_sql(
                store=ctx.deps.store,
                sql_query=sql_query,
                dataset_uri=target_uri,
                predictions_uri=preds_uri,
                max_rows=max_rows,
            )
            ctx.deps.recorded_runs.append(
                ToolRunRecord(
                    service_id="duckdb-sql",
                    request_id=f"sql_{uuid.uuid4().hex[:10]}",
                    status="completed",
                    execution_time_ms=res.execution_time_ms,
                    summary={"model_used": f"DuckDB SQL ({res.row_count_returned} rows)"},
                )
            )
            return res.model_dump(mode="json")
        except (TenantAccessDeniedError, GpuQuotaExceededError):
            raise
        except Exception as exc:
            return {
                "error": f"{type(exc).__name__}: {exc}",
                "hint": "Write a single read-only DuckDB SELECT query against table `dataset` (or `predictions` if available).",
            }

    @agent.tool
    async def run_multivariate_telemetry_analysis(
        ctx: RunContext[ConciergeDeps],
        prob_threshold: float = 0.999,
        horizon: int = 24,
        sensor_columns: list[str] | None = None,
        timestamp_column: str | None = None,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Run pure Datadog Toto multivariate telemetry analysis to compute pointwise Student-T tail anomaly probabilities (0.0 to 1.0), chronological root-cause onset attribution, and multi-sensor forecasts."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No telemetry CSV/Parquet uploaded yet. Ask the user to attach a file."}

        params: dict[str, Any] = {
            "prob_threshold": prob_threshold,
            "horizon": horizon,
        }
        if sensor_columns:
            params["sensor_columns"] = sensor_columns
        if timestamp_column:
            params["timestamp_column"] = timestamp_column

        resp = await ctx.deps.registry.predict(
            service_id="svc-telemetry",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-telemetry", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_time_series_forecast(
        ctx: RunContext[ConciergeDeps],
        horizon: int = 14,
        artifact_uri: str | None = None,
        target_column: str | None = None,
        timestamp_column: str | None = None,
        id_column: str | None = None,
        context_notes: str | None = None,
    ) -> dict[str, Any]:
        """Run zero-shot probabilistic forecasting via Chronos-3 over the active CSV/Parquet dataset. Automatically returns P10, P50, and P90 forecast bands, rolling backtest MASE against the seasonal naive baseline, and peak demand alerts, and exports `forecast.parquet` (mounted as table `predictions` in `query_dataset_sql`)."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No dataset uploaded yet. Ask the user to attach a file."}

        params: dict[str, Any] = {"horizon": horizon}
        if target_column:
            params["target_column"] = target_column
        if timestamp_column:
            params["timestamp_column"] = timestamp_column
        if id_column:
            params["id_column"] = id_column

        resp = await ctx.deps.registry.predict(
            service_id="svc-forecasting",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
            context_notes=context_notes,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri
        record = ToolRunRecord.from_predict_response("svc-forecasting", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_relational_prediction(
        ctx: RunContext[ConciergeDeps],
        target_table: str | None = None,
        target_column: str | None = None,
        table_uris: list[str] | None = None,
        problem_type: str | None = None,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Run zero-join multi-table relational graph prediction via RelICL over TabICLv2 on a .zip of CSV/Parquet tables, a .sqlite/.db file, or separate s3:// tables. When an uploaded .zip or .sqlite/.db archive is active, leave `artifact_uri=None` and `table_uris=None` (do NOT pass table names in `table_uris`)."""
        active_uri = ctx.deps.active_artifact_uri
        clean_table_uris = [
            u.strip()
            for u in (table_uris or [])
            if isinstance(u, str)
            and u.strip().startswith("s3://")
            and ".zip/" not in u.strip().lower()
        ]
        candidate_uri = (
            artifact_uri.strip()
            if isinstance(artifact_uri, str)
            and artifact_uri.strip().startswith("s3://")
            and ".zip/" not in artifact_uri.strip().lower()
            else None
        )

        if active_uri and active_uri.lower().endswith((".zip", ".sqlite", ".db")):
            target_uri = active_uri
        else:
            target_uri = candidate_uri or active_uri or (clean_table_uris[0] if clean_table_uris else None)

        if not target_uri:
            return {"error": "No relational .zip, .sqlite, or s3:// table_uris uploaded yet."}

        if active_uri and target_uri != active_uri:
            try:
                ctx.deps.store.download_bytes(target_uri)
            except (TenantAccessDeniedError, GpuQuotaExceededError):
                raise
            except Exception:
                target_uri = active_uri

        extra_s3_uris = [u for u in clean_table_uris if u != target_uri]

        params: dict[str, Any] = {}
        if target_table:
            params["target_table"] = target_table
        if target_column:
            params["target_column"] = target_column
        if extra_s3_uris and not target_uri.lower().endswith((".zip", ".sqlite", ".db")):
            params["table_uris"] = extra_s3_uris
        if problem_type in {"binary", "multiclass", "regression"}:
            params["problem_type"] = problem_type

        resp = await ctx.deps.registry.predict(
            service_id="svc-relational",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-relational", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_tabular_prediction(
        ctx: RunContext[ConciergeDeps],
        target_column: str,
        artifact_uri: str | None = None,
        problem_type: str | None = None,
    ) -> dict[str, Any]:
        """Run zero-shot tabular classification or regression via TabICLv2 over the active CSV/Parquet dataset."""
        active_uri = ctx.deps.active_artifact_uri
        if active_uri and active_uri.lower().endswith((".zip", ".sqlite", ".db")):
            return await run_relational_prediction(ctx, target_column=target_column, problem_type=problem_type, artifact_uri=active_uri)
        target_uri = (
            artifact_uri
            if (isinstance(artifact_uri, str) and artifact_uri.startswith("s3://"))
            else active_uri
        )
        if not target_uri:
            return {"error": "No dataset uploaded yet. Ask the user to attach a file."}

        params: dict[str, Any] = {"target_column": target_column}
        if problem_type in {"binary", "multiclass", "regression"}:
            params["problem_type"] = problem_type

        resp = await ctx.deps.registry.predict(
            service_id="svc-tabular",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri
        record = ToolRunRecord.from_predict_response("svc-tabular", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()


    @agent.system_prompt
    async def _inject_data_hub_semantic_context(ctx: RunContext[ConciergeDeps]) -> str:
        if not ctx.deps.active_artifact_uri:
            return ""
        try:
            from app.catalog import format_semantic_context_block, resolve_catalog_dataset_for_turn
            _, ds = await resolve_catalog_dataset_for_turn("", ctx.deps.active_artifact_uri)
            if ds:
                return format_semantic_context_block(ds)
        except (TenantAccessDeniedError, GpuQuotaExceededError):
            raise
        except Exception:
            return ""
        return ""

    @agent.tool
    async def run_batch_inference(
        ctx: RunContext[ConciergeDeps],
        service_id: str = "svc-vision-segment",
        prompts: list[str] | None = None,
        box_threshold: float = 0.28,
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Run high-throughput GPU batch inference across a .zip/.tar archive of multiple images, PDFs, or GeoTIFFs using local NVMe pre-staging (`s5cmd`) and LRU VRAM paging. Supported `service_id` values: `'svc-vision-segment'` (Grounded SAM 2.1 counting/boxes; pass `prompts` like `['orange', 'green apple']`), `'svc-vision-anomaly'` (Anomalib defect triage), `'svc-geometry-3d'` (MoGe-2 3D depth), `'svc-documents'` (Docling PDF extraction), or `'svc-eo-spectral'` (Prithvi-EO-2.0). Compiles `batch_predictions.parquet` so `query_dataset_sql` can query all scored items immediately!"""
        from app.mlops.batch_engine import create_batch_job_record, execute_batch_job
        from app.routers.jobs import SERVICE_DOMAIN_MAP

        active_uri = ctx.deps.active_artifact_uri
        target_uri = (
            artifact_uri
            if (isinstance(artifact_uri, str) and artifact_uri.startswith("s3://"))
            else active_uri
        )
        if not target_uri:
            return {"error": "No batch .zip archive attached yet."}

        svc = service_id if service_id in SERVICE_DOMAIN_MAP else "svc-vision-segment"
        params: dict[str, Any] = {}
        if svc == "svc-vision-segment":
            if prompts:
                params["prompts"] = prompts
            params["box_threshold"] = box_threshold
        elif svc == "svc-vision-anomaly" and prompts:
            params["object_name"] = prompts[0]

        job = await create_batch_job_record(
            service_id=svc,
            target_domain=SERVICE_DOMAIN_MAP[svc],
            input_uri=target_uri,
            parameters=params,
        )
        resp = await execute_batch_job(
            job["job_id"],
            store=ctx.deps.store,
            registry=ctx.deps.registry,
            hardware_bracket=ctx.deps.hardware_bracket,
            max_concurrency=4,
            prefer_ray=True,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response(svc, resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_saved_automation(
        ctx: RunContext[ConciergeDeps],
        automation_slug: str,
        input_uri: str | None = None,
    ) -> dict[str, Any]:
        """Execute a saved multi-step Automation workflow (`@slug` from `/pipelines`) on the attached file or default dataset, running all chained AI engines, Data Drift Shield checks, and SQL filters automatically."""
        from app.mlops.pipelines_engine import execute_pipeline

        target_uri = (
            input_uri
            if (isinstance(input_uri, str) and input_uri.startswith("s3://"))
            else ctx.deps.active_artifact_uri
        )
        res = await execute_pipeline(
            automation_slug,
            input_uri=target_uri,
            store=ctx.deps.store,
            registry=ctx.deps.registry,
            trigger_source="concierge",
            hardware_bracket=ctx.deps.hardware_bracket,
        )
        if res.get("final_output_uri"):
            ctx.deps.active_output_uri = res["final_output_uri"]
        return res

    @agent.tool
    async def check_dataset_drift(
        ctx: RunContext[ConciergeDeps],
        baseline_predictor_or_dataset_slug: str,
    ) -> dict[str, Any]:
        """Run the Data Drift Shield (PSI + missing-column + blank-cell spike audit) comparing the attached file against a Saved Predictor's baseline or a saved My Data dataset (`@slug`)."""
        from app.catalog import get_catalog_dataset_by_slug
        from app.mlops.drift_shield import log_and_evaluate_drift
        from app.mlops.predictors import get_saved_predictor

        if not ctx.deps.active_artifact_uri:
            return {"error": "Attach an incoming CSV or Parquet file first."}
        clean = baseline_predictor_or_dataset_slug.lstrip("@")
        base_uri = None
        excl: set[str] = set()
        pred = await get_saved_predictor(clean)
        if pred and pred.get("frozen_context_uri"):
            base_uri = pred["frozen_context_uri"]
            if pred.get("target_column"):
                excl.add(pred["target_column"])
        else:
            ds = await get_catalog_dataset_by_slug(clean)
            if ds:
                base_uri = ds["active_uri"]
        if not base_uri:
            return {"error": f"No Saved Predictor or My Data file found for '@{clean}'."}

        rep = await log_and_evaluate_drift(
            ctx.deps.store,
            baseline_uri=base_uri,
            incoming_uri=ctx.deps.active_artifact_uri,
            source_type="concierge",
            source_slug=clean,
            exclude_columns=excl,
        )
        return rep or {"error": "Both files must be tabular CSV/Parquet spreadsheets."}

    @agent.tool
    async def save_in_context_predictor(
        ctx: RunContext[ConciergeDeps],
        display_name: str,
        service_id: str = "svc-tabular",
        slug: str | None = None,
        target_table: str | None = None,
        target_column: str | None = None,
        prompts: list[str] | None = None,
        description: str = "",
    ) -> dict[str, Any]:
        """Freeze and save the active dataset's labeled reference rows (or zero-shot task prompts) as a reusable In-Context Predictor (0 gradient steps) in Tab 1 of `/models` so future unlabeled batches can be scored deterministically."""
        from app.mlops.predictors import create_saved_predictor

        params: dict[str, Any] = {}
        if prompts:
            params["prompts"] = prompts
        return await create_saved_predictor(
            ctx.deps.store,
            display_name=display_name,
            service_id=service_id,
            slug=slug,
            source_dataset_uri=ctx.deps.active_artifact_uri,
            target_table=target_table,
            target_column=target_column,
            parameters=params,
            description=description,
        )

    @agent.tool
    async def score_with_saved_predictor(
        ctx: RunContext[ConciergeDeps],
        predictor_slug: str,
        new_batch_uri: str | None = None,
    ) -> dict[str, Any]:
        """Score a brand-new unlabeled CSV, Parquet, or .zip batch using a Saved In-Context Predictor (`@slug`) from `/models` without retraining."""
        from app.mlops.predictors import score_batch_with_saved_predictor

        target_uri = (
            new_batch_uri
            if (isinstance(new_batch_uri, str) and new_batch_uri.startswith("s3://"))
            else ctx.deps.active_artifact_uri
        )
        if not target_uri:
            return {"error": "Attach or pass a new unlabeled batch file to score."}

        pred, resp = await score_batch_with_saved_predictor(
            predictor_slug,
            new_batch_uri=target_uri,
            store=ctx.deps.store,
            registry=ctx.deps.registry,
            hardware_bracket=ctx.deps.hardware_bracket,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri
        record = ToolRunRecord.from_predict_response(pred["service_id"], resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def lookup_catalog_datasets(
        ctx: RunContext[ConciergeDeps],
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search or list datasets saved in the user's Data Hub catalog (including their @slug, active S3/R2 URI, modality, business description, and rules)."""
        from app.catalog import list_catalog_datasets
        items = await list_catalog_datasets(search=search)
        return [
            {
                "dataset_id": d["dataset_id"],
                "slug": f"@{d['slug']}",
                "display_name": d["display_name"],
                "modality": d["modality"],
                "active_version": d["active_version"],
                "active_uri": d["active_uri"],
                "description": d["description"],
                "business_rules": d["business_rules"],
                "default_target": d["default_target"],
            }
            for d in items[:25]
        ]

    return agent
