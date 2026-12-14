from __future__ import annotations

import importlib.util
import inspect
import io
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import polars as pl
from scipy.special import stdtr, stdtrit
import torch

import toto
from rampage_contracts import (
    ArtifactStore,
    PredictRequest,
    PredictResponse,
    SensorRootCauseItem,
    TelemetrySummary,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
)

_TOTO_DIR = str(Path(toto.__file__).resolve().parent)
if _TOTO_DIR not in sys.path:
    sys.path.insert(0, _TOTO_DIR)

from toto.data.util.dataset import MaskedTimeseries  # noqa: E402
from toto.inference.forecaster import TotoForecaster  # noqa: E402
from toto.model.toto import Toto  # noqa: E402

SUPPORTED_EXTENSIONS = {".csv", ".parquet"}
TOTO_REPO_ID = "Datadog/Toto-Open-Base-1.0"

_ENGINE_CACHE: dict[str, dict[str, Any]] = {}


def _ext_from_uri(uri: str) -> str:
    return Path(uri.split("?", 1)[0]).suffix.lower()


def _load_dataframe(store: ArtifactStore, uri: str) -> pl.DataFrame:
    raw = store.download_bytes(uri)
    if _ext_from_uri(uri) == ".parquet":
        return pl.read_parquet(io.BytesIO(raw))
    return pl.read_csv(io.BytesIO(raw), try_parse_dates=True)


def _detect_timestamp_and_sensors(
    df: pl.DataFrame,
    requested_sensors: list[str] | None = None,
    requested_ts_col: str | None = None,
) -> tuple[list[str], np.ndarray, int, list[str], np.ndarray, list[str]]:
    warnings: list[str] = []
    ts_col: str | None = None

    if requested_ts_col and requested_ts_col in df.columns:
        ts_col = requested_ts_col
    else:
        for col in df.columns:
            if df[col].dtype.is_temporal():
                ts_col = col
                break
        if ts_col is None:
            for col in df.columns:
                if col.lower() in {"timestamp", "time", "datetime", "date", "dt", "ts"}:
                    ts_col = col
                    break

    n_rows = df.height
    if ts_col is not None:
        s = df[ts_col]
        ts_labels = [str(v) if v is not None else f"step_{i}" for i, v in enumerate(s.to_list())]
        parsed_dt = None
        if s.dtype.is_temporal():
            parsed_dt = s.cast(pl.Datetime("ms"))
        elif s.dtype == pl.String:
            parsed_dt = s.str.to_datetime(strict=False, time_unit="ms")

        if parsed_dt is not None and parsed_dt.null_count() < n_rows // 2:
            epoch_s = (
                (parsed_dt.dt.epoch(time_unit="ms") // 1000)
                .fill_null(strategy="forward")
                .fill_null(0)
                .to_numpy()
            )
            diffs = np.diff(epoch_s)
            pos_diffs = diffs[diffs > 0]
            interval_sec = int(np.median(pos_diffs)) if len(pos_diffs) > 0 else 60
            ts_sec = epoch_s.astype(np.int64)
        else:
            interval_sec = 60
            ts_sec = np.arange(n_rows, dtype=np.int64) * interval_sec
    else:
        ts_labels = [f"step_{i}" for i in range(n_rows)]
        interval_sec = 60
        ts_sec = np.arange(n_rows, dtype=np.int64) * interval_sec

    id_like = {"id", "index", "row_id", "step", "step_idx"}
    if requested_sensors:
        candidate_cols = [c for c in requested_sensors if c in df.columns and c != ts_col]
    else:
        candidate_cols = [
            col
            for col in df.columns
            if col != ts_col and col.lower() not in id_like and df[col].dtype.is_numeric()
        ]

    sensor_names: list[str] = []
    series_rows: list[np.ndarray] = []
    for col in candidate_cols:
        arr = (
            df[col]
            .cast(pl.Float64)
            .fill_nan(None)
            .fill_null(strategy="forward")
            .fill_null(strategy="backward")
            .fill_null(0.0)
            .to_numpy()
        )
        if float(np.std(arr)) < 1e-12:
            warnings.append(f"Skipped constant zero-variance column '{col}'.")
            continue
        sensor_names.append(col)
        series_rows.append(arr.astype(np.float32))

    if not sensor_names:
        raise ValueError("No non-constant numeric telemetry sensor columns found in dataset.")

    return ts_labels, ts_sec, max(1, interval_sec), sensor_names, np.stack(series_rows, axis=0), warnings


def _load_toto_engine(device: str) -> dict[str, Any]:
    if device in _ENGINE_CACHE:
        return _ENGINE_CACHE[device]

    has_xformers = importlib.util.find_spec("xformers") is not None
    toto_model = Toto.from_pretrained(TOTO_REPO_ID)
    if not has_xformers:
        for mod in toto_model.modules():
            if hasattr(mod, "use_memory_efficient_attention"):
                mod.use_memory_efficient_attention = False

    toto_model.to(device)
    toto_model.eval()
    forecaster = TotoForecaster(toto_model.model)

    patch_stride = 64
    if hasattr(toto_model.model, "patch_embed") and hasattr(toto_model.model.patch_embed, "stride"):
        s_val = toto_model.model.patch_embed.stride
        patch_stride = int(s_val[0] if isinstance(s_val, (tuple, list)) else s_val)

    engine = {
        "toto_model": toto_model,
        "forecaster": forecaster,
        "patch_stride": patch_stride,
        "device": device,
    }
    _ENGINE_CACHE[device] = engine
    return engine


def _build_masked_timeseries(
    series_t: torch.Tensor,
    pad_t: torch.Tensor,
    id_t: torch.Tensor,
    ts_t: torch.Tensor,
    int_t: torch.Tensor,
) -> MaskedTimeseries:
    kwargs: dict[str, Any] = {
        "series": series_t,
        "padding_mask": pad_t,
        "id_mask": id_t,
        "timestamp_seconds": ts_t,
        "time_interval_seconds": int_t,
    }
    sig = inspect.signature(MaskedTimeseries)
    for name, param in sig.parameters.items():
        if name not in kwargs and param.default is inspect.Parameter.empty:
            if "num_exogenous" in name:
                kwargs[name] = 0
    return MaskedTimeseries(**kwargs)


def _forecast_toto_quantiles(
    forecaster: TotoForecaster,
    sub_x: np.ndarray,
    sub_ts_sec: np.ndarray,
    interval_sec: int,
    prediction_length: int,
    num_samples: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs pure Datadog TotoForecaster with cross-variate space-time attention (id_mask=0 across all C sensors)
    and extracts [P05, P25, P50, P75, P95] directly from Toto's Student-T Mixture predictive distribution.
    """
    c_dim, seq_l = sub_x.shape
    eff_samples = max(int(num_samples), c_dim + 2, prediction_length + 2)

    series_2d = torch.from_numpy(sub_x).to(device=device, dtype=torch.float32)
    pad_2d = torch.ones((c_dim, seq_l), dtype=torch.bool, device=device)
    id_2d = torch.zeros((c_dim, seq_l), dtype=torch.long, device=device)
    ts_2d = (
        torch.from_numpy(sub_ts_sec)
        .to(device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(c_dim, seq_l)
        .contiguous()
    )
    int_1d = torch.full((c_dim,), int(interval_sec), dtype=torch.long, device=device)

    try:
        mts = _build_masked_timeseries(series_2d, pad_2d, id_2d, ts_2d, int_1d)
        with torch.no_grad():
            fc = forecaster.forecast(
                mts,
                prediction_length=prediction_length,
                num_samples=eff_samples,
                samples_per_batch=eff_samples,
            )
    except Exception:
        mts_3d = _build_masked_timeseries(
            series_2d.unsqueeze(0),
            pad_2d.unsqueeze(0),
            id_2d.unsqueeze(0),
            ts_2d.unsqueeze(0),
            int_1d.unsqueeze(0),
        )
        with torch.no_grad():
            fc = forecaster.forecast(
                mts_3d,
                prediction_length=prediction_length,
                num_samples=eff_samples,
                samples_per_batch=eff_samples,
            )

    raw_s = fc.samples.detach().cpu().numpy()
    if raw_s.ndim == 4 and raw_s.shape[0] == 1:
        raw_s = raw_s[0]

    sample_axis = list(raw_s.shape).index(eff_samples)
    s_np = np.moveaxis(raw_s, sample_axis, -1).reshape(c_dim, prediction_length, eff_samples)
    qs = np.quantile(s_np, [0.05, 0.25, 0.50, 0.75, 0.95], axis=-1).astype(np.float32)
    return qs[0], qs[1], qs[2], qs[3], qs[4]


def _student_t_anomaly_probability(
    obs: np.ndarray,
    p05: np.ndarray,
    p25: np.ndarray,
    p50: np.ndarray,
    p75: np.ndarray,
    p95: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluates exact two-sided tail anomaly probability P_anomaly = 1 - p_tail in [0, 1]
    and log10 tail surprise -log10(p_tail) directly from Toto's Student-T predictive quantiles.
    """
    w90 = np.maximum(p95 - p05, 1e-6).astype(np.float64)
    w50 = np.maximum(p75 - p25, 1e-6).astype(np.float64)
    tail_ratio = w90 / w50

    # Estimate heavy-tail degrees of freedom nu directly from Toto's quantile ratio w90 / w50
    df_nu = np.clip(1.90 / np.maximum(tail_ratio - 2.4387, 0.03), 5.0, 50.0)
    t_crit_95 = stdtrit(df_nu, 0.95)

    # Asymmetric Student-T half-scales anchored strictly so P(X <= P05) = 0.05 and P(X >= P95) = 0.05
    half_span = np.where(obs >= p50, np.maximum(p95 - p50, 1e-6), np.maximum(p50 - p05, 1e-6)).astype(np.float64)
    scale = np.maximum(half_span / t_crit_95, 1e-6)

    abs_t = np.abs(obs.astype(np.float64) - p50.astype(np.float64)) / scale
    p_tail = np.clip(2.0 * stdtr(df_nu, -abs_t), 1e-16, 1.0)
    p_anomaly = np.clip(1.0 - p_tail, 0.0, 1.0).astype(np.float32)
    surprise_log10 = (-np.log10(p_tail)).astype(np.float32)
    return p_anomaly, surprise_log10


def validate_telemetry_input(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
    ext = _ext_from_uri(req.input_uri)
    if ext not in SUPPORTED_EXTENSIONS:
        return ValidateResponse(
            valid=False,
            issues=[
                ValidationIssue(
                    severity="error",
                    code="UNSUPPORTED_TELEMETRY_FORMAT",
                    message=f"Extension '{ext}' is not supported. Expected CSV or Parquet.",
                )
            ],
        )

    try:
        df = _load_dataframe(store, req.input_uri)
        _, _, _, sensors, matrix, warnings = _detect_timestamp_and_sensors(df)
    except Exception as exc:
        return ValidateResponse(
            valid=False,
            issues=[ValidationIssue(severity="error", code="TELEMETRY_PARSE_ERROR", message=str(exc))],
        )

    issues = [ValidationIssue(severity="warning", code="COLUMN_NOTE", message=w) for w in warnings]
    if matrix.shape[1] < 24:
        issues.append(
            ValidationIssue(
                severity="error",
                code="TOO_FEW_TIMESTAMPS",
                message=f"Telemetry matrix has {matrix.shape[1]} rows; at least 24 timestamps are required.",
            )
        )
        return ValidateResponse(valid=False, row_count=df.height, issues=issues)

    return ValidateResponse(
        valid=True,
        inferred_schema={s: "float32_sensor" for s in sensors},
        row_count=df.height,
        issues=issues,
    )


def run_telemetry_analysis(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        df = _load_dataframe(store, req.input_uri)
        req_sensors = req.parameters.get("sensor_columns")
        req_ts_col = req.parameters.get("timestamp_column")
        prob_threshold = float(
            req.parameters.get("prob_threshold") if req.parameters.get("prob_threshold") is not None else 0.999
        )
        prob_threshold = float(np.clip(prob_threshold, 0.50, 0.999999))
        horizon = int(req.parameters.get("horizon") if req.parameters.get("horizon") is not None else 24)
        num_samples = int(req.parameters.get("num_samples") if req.parameters.get("num_samples") is not None else 256)

        ts_labels, ts_sec, interval_sec, sensors, matrix, warnings = _detect_timestamp_and_sensors(
            df,
            requested_sensors=req_sensors if isinstance(req_sensors, list) else None,
            requested_ts_col=str(req_ts_col) if req_ts_col else None,
        )
        c_dim, total_t = matrix.shape
        if total_t < 24:
            raise ValueError(f"Expected at least 24 timestamps, got {total_t}.")

        device = "cpu" if req.hardware_bracket == "cpu" or not torch.cuda.is_available() else "cuda"
        engine = _load_toto_engine(device)
        forecaster: TotoForecaster = engine["forecaster"]
        patch_stride: int = engine["patch_stride"]

        # 1. Causal rolling cross-variate Datadog Toto evaluation across [ctx_start .. total_t]
        ctx_start = min(max(patch_stride, 128), max(16, total_t // 3))
        toto_p05 = matrix.copy()
        toto_p50 = matrix.copy()
        toto_p95 = matrix.copy()
        anomaly_prob = np.zeros((c_dim, total_t), dtype=np.float32)
        surprise_log10 = np.zeros((c_dim, total_t), dtype=np.float32)

        eval_chunk = min(patch_stride, 32)
        cursor = ctx_start
        while cursor < total_t:
            step_len = min(eval_chunk, total_t - cursor)
            p05_c, p25_c, p50_c, p75_c, p95_c = _forecast_toto_quantiles(
                forecaster=forecaster,
                sub_x=matrix[:, :cursor],
                sub_ts_sec=ts_sec[:cursor],
                interval_sec=interval_sec,
                prediction_length=step_len,
                num_samples=num_samples,
                device=device,
            )
            toto_p05[:, cursor : cursor + step_len] = p05_c
            toto_p50[:, cursor : cursor + step_len] = p50_c
            toto_p95[:, cursor : cursor + step_len] = p95_c

            obs_c = matrix[:, cursor : cursor + step_len]
            prob_c, surp_c = _student_t_anomaly_probability(obs_c, p05_c, p25_c, p50_c, p75_c, p95_c)
            anomaly_prob[:, cursor : cursor + step_len] = prob_c
            surprise_log10[:, cursor : cursor + step_len] = surp_c
            cursor += step_len

        # 2. Multivariate Future Forecast Horizon [T .. T + horizon] via Datadog Toto
        future_timestamps: list[str] = []
        future_p05 = np.zeros((c_dim, 0), dtype=np.float32)
        future_p50 = np.zeros((c_dim, 0), dtype=np.float32)
        future_p95 = np.zeros((c_dim, 0), dtype=np.float32)
        if horizon > 0:
            future_p05, _, future_p50, _, future_p95 = _forecast_toto_quantiles(
                forecaster=forecaster,
                sub_x=matrix,
                sub_ts_sec=ts_sec,
                interval_sec=interval_sec,
                prediction_length=horizon,
                num_samples=num_samples,
                device=device,
            )
            try:
                from datetime import datetime, timedelta

                base_dt = datetime.fromisoformat(ts_labels[-1].replace("Z", "+00:00"))
                future_timestamps = [
                    (base_dt + timedelta(seconds=interval_sec * (k + 1))).isoformat()
                    for k in range(horizon)
                ]
            except Exception:
                future_timestamps = [f"forecast_{k + 1}" for k in range(horizon)]

        # 3. Chronological Root-Cause Onset Ordering (strictly where P_anomaly >= prob_threshold)
        raw_breaches: list[dict[str, Any]] = []
        for s_idx, s_name in enumerate(sensors):
            p_curve = anomaly_prob[s_idx]
            s_curve = surprise_log10[s_idx]
            breach_indices = np.nonzero(p_curve >= prob_threshold)[0]
            if len(breach_indices) == 0:
                continue
            onset_i = int(breach_indices[0])
            peak_i = int(np.argmax(s_curve))
            raw_breaches.append(
                {
                    "sensor": s_name,
                    "onset_step": onset_i,
                    "onset_timestamp": ts_labels[onset_i],
                    "peak_step": peak_i,
                    "peak_timestamp": ts_labels[peak_i],
                    "peak_anomaly_prob": round(float(p_curve[peak_i]), 6),
                    "peak_surprise": round(float(s_curve[peak_i]), 3),
                    "observed_at_peak": round(float(matrix[s_idx, peak_i]), 4),
                    "expected_p50_at_peak": round(float(toto_p50[s_idx, peak_i]), 4),
                }
            )

        raw_breaches.sort(key=lambda item: (item["onset_step"], -item["peak_surprise"]))
        latest_onset = max((b["onset_step"] for b in raw_breaches), default=0)

        ranking: list[SensorRootCauseItem] = []
        for rank_idx, b in enumerate(raw_breaches, start=1):
            ranking.append(
                SensorRootCauseItem(
                    sensor=b["sensor"],
                    rank_by_onset=rank_idx,
                    onset_step=b["onset_step"],
                    onset_timestamp=b["onset_timestamp"],
                    lead_steps=int(latest_onset - b["onset_step"]),
                    peak_step=b["peak_step"],
                    peak_timestamp=b["peak_timestamp"],
                    peak_anomaly_prob=b["peak_anomaly_prob"],
                    peak_surprise=b["peak_surprise"],
                    toto_peak_surprise=b["peak_surprise"],
                    observed_at_peak=b["observed_at_peak"],
                    expected_p50_at_peak=b["expected_p50_at_peak"],
                )
            )

        # 4. Write long-format telemetry_anomalies.parquet to RustFS for DuckDB SQL & CSV Export
        step_grid = np.tile(np.arange(total_t, dtype=np.int64), c_dim)
        ts_grid = ts_labels * c_dim
        sensor_grid = np.repeat(np.array(sensors, dtype=object), total_t)

        pq_df = pl.DataFrame(
            {
                "step_idx": step_grid,
                "timestamp": ts_grid,
                "sensor": sensor_grid.tolist(),
                "observed": np.round(matrix.reshape(-1).astype(np.float64), 4),
                "toto_p50": np.round(toto_p50.reshape(-1).astype(np.float64), 4),
                "toto_p05": np.round(toto_p05.reshape(-1).astype(np.float64), 4),
                "toto_p95": np.round(toto_p95.reshape(-1).astype(np.float64), 4),
                "anomaly_prob": np.round(anomaly_prob.reshape(-1).astype(np.float64), 6),
                "surprise_log10": np.round(surprise_log10.reshape(-1).astype(np.float64), 3),
                "is_anomaly": (anomaly_prob.reshape(-1) >= prob_threshold).tolist(),
            }
        )

        prefix = req.output_prefix.strip("/")
        pq_buf = io.BytesIO()
        pq_df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(
            pq_buf.getvalue(),
            f"{prefix}/telemetry_anomalies.parquet",
            content_type="application/octet-stream",
        )

        ui_stride = max(1, total_t // 400)
        ui_idx = list(range(0, total_t, ui_stride))
        if ui_idx[-1] != total_t - 1:
            ui_idx.append(total_t - 1)

        sensor_tracks: list[dict[str, Any]] = []
        for s_idx, s_name in enumerate(sensors):
            sensor_tracks.append(
                {
                    "sensor": s_name,
                    "peak_anomaly_prob": round(float(anomaly_prob[s_idx].max()), 6),
                    "peak_surprise": round(float(surprise_log10[s_idx].max()), 3),
                    "observed": [round(float(matrix[s_idx, i]), 4) for i in ui_idx],
                    "toto_p50": [round(float(toto_p50[s_idx, i]), 4) for i in ui_idx],
                    "toto_p05": [round(float(toto_p05[s_idx, i]), 4) for i in ui_idx],
                    "toto_p95": [round(float(toto_p95[s_idx, i]), 4) for i in ui_idx],
                    "anomaly_prob": [round(float(anomaly_prob[s_idx, i]), 6) for i in ui_idx],
                    "surprise_log10": [round(float(surprise_log10[s_idx, i]), 3) for i in ui_idx],
                    "future_p50": [round(float(v), 4) for v in future_p50[s_idx].tolist()],
                    "future_p05": [round(float(v), 4) for v in future_p05[s_idx].tolist()],
                    "future_p95": [round(float(v), 4) for v in future_p95[s_idx].tolist()],
                }
            )

        sensor_tracks.sort(key=lambda tr: (tr["peak_anomaly_prob"], tr["peak_surprise"]), reverse=True)
        model_label = "Datadog Toto-Open-Base-1.0 (Cross-Variate Student-T)"
        peak_prob_global = round(float(anomaly_prob.max()), 6)
        peak_surp_global = round(float(surprise_log10.max()), 3)
        primary_rc = ranking[0].sensor if ranking else None
        inc_start = ranking[0].onset_timestamp if ranking else None

        canvas_uri = store.put_json(
            {
                "chart_type": "telemetry_anomalies",
                "model_used": model_label,
                "num_sensors": c_dim,
                "num_timesteps": total_t,
                "causal_warmup_step": ctx_start,
                "horizon": horizon,
                "prob_threshold": prob_threshold,
                "anomalous_sensors_count": len(ranking),
                "primary_root_cause_sensor": primary_rc,
                "incident_start_timestamp": inc_start,
                "peak_anomaly_prob": peak_prob_global,
                "peak_surprise_score": peak_surp_global,
                "timestamps": [ts_labels[i] for i in ui_idx],
                "step_indices": ui_idx,
                "future_timestamps": future_timestamps,
                "anomalies_parquet_uri": pq_uri,
                "root_cause_ranking": [r.model_dump() for r in ranking],
                "sensor_tracks": sensor_tracks,
            },
            f"{prefix}/canvas.json",
        )

        summary = TelemetrySummary(
            model_used=model_label,
            num_sensors=c_dim,
            num_timesteps=total_t,
            horizon=horizon,
            prob_threshold=prob_threshold,
            threshold_sigma=round(float(-np.log10(max(1.0 - prob_threshold, 1e-12))), 3),
            peak_anomaly_prob=peak_prob_global,
            anomalous_sensors_count=len(ranking),
            primary_root_cause_sensor=primary_rc,
            incident_start_timestamp=inc_start,
            peak_surprise_score=peak_surp_global,
            anomalies_parquet_uri=pq_uri,
            root_cause_ranking=ranking,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=canvas_uri,
            execution_time_ms=elapsed_ms,
            summary=summary,
            warnings=warnings,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=req.request_id,
            status="failed",
            execution_time_ms=elapsed_ms,
            error_message=f"{type(exc).__name__}: {exc}",
        )
