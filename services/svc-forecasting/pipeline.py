from __future__ import annotations

import io
import json
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline

from rampage_contracts import (
    ArtifactStore,
    BacktestMetrics,
    ForecastSummary,
    HardwareBracket,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
)

BRACKET_TO_MODEL: dict[HardwareBracket, str] = {
    "cpu": "amazon/chronos-3-tiny",
    "gpu_entry_4gb": "amazon/chronos-3-small",
    "gpu_mid_12gb": "amazon/chronos-3-base",
    "gpu_pro_24gb": "amazon/chronos-3-base",
}

SEASONAL_PERIODS: dict[str, int] = {
    "h": 24,
    "H": 24,
    "D": 7,
    "B": 5,
    "W": 52,
    "M": 12,
    "MS": 12,
    "ME": 12,
}

_PIPELINE_CACHE: dict[tuple[str, str], Chronos3Pipeline] = {}


def get_chronos_pipeline(model_id: str, device: str | None = None) -> Chronos3Pipeline:
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if model_id.endswith("-tiny") and device is None and not torch.cuda.is_available():
        target_device = "cpu"
    key = (model_id, target_device)
    if key not in _PIPELINE_CACHE:
        _PIPELINE_CACHE[key] = Chronos3Pipeline.from_pretrained(
            model_id,
            device_map=target_device,
        )
    return _PIPELINE_CACHE[key]


def _load_dataframe(store: ArtifactStore, input_uri: str) -> pd.DataFrame:
    raw = store.download_bytes(input_uri)
    lower = input_uri.lower()
    if lower.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(raw))
    if lower.endswith(".csv"):
        return pd.read_csv(io.BytesIO(raw))
    raise ValueError(f"Unsupported file format for {input_uri}. Expected .csv or .parquet")


def _detect_columns(
    df: pd.DataFrame, params: dict[str, Any]
) -> tuple[str | None, str | None, str | None]:
    ts_col = params.get("timestamp_column")
    target_col = params.get("target_column")
    id_col = params.get("id_column")

    cols_lower = {c.lower(): c for c in df.columns}
    if not ts_col:
        for cand in ("timestamp", "date", "ds", "datetime", "time", "observed_at"):
            if cand in cols_lower:
                ts_col = cols_lower[cand]
                break
        if not ts_col:
            for col in df.columns:
                if pd.api.types.is_datetime64_any_dtype(df[col]):
                    ts_col = col
                    break

    if not target_col:
        for cand in ("target", "y", "value", "sales", "demand", "revenue", "count"):
            if cand in cols_lower and cols_lower[cand] != ts_col:
                target_col = cols_lower[cand]
                break
        if not target_col:
            num_cols = [
                c for c in df.select_dtypes(include=[np.number]).columns if c != ts_col
            ]
            if num_cols:
                target_col = num_cols[-1]

    if not id_col:
        for cand in ("id", "item_id", "series_id", "unique_id", "sku", "store_id"):
            if cand in cols_lower and cols_lower[cand] not in {ts_col, target_col}:
                id_col = cols_lower[cand]
                break

    return id_col, ts_col, target_col


def _regularize_panel(
    df: pd.DataFrame, id_col: str, ts_col: str, target_col: str
) -> tuple[pd.DataFrame, str, list[str]]:
    warnings: list[str] = []
    work = df[[id_col, ts_col, target_col]].copy()
    work[id_col] = work[id_col].astype(str)
    work[ts_col] = pd.to_datetime(work[ts_col], errors="coerce")
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=[ts_col, target_col]).sort_values([id_col, ts_col])

    dup_count = int(work.duplicated(subset=[id_col, ts_col]).sum())
    if dup_count > 0:
        warnings.append(f"Aggregated {dup_count} duplicate timestamp rows by mean.")
        work = work.groupby([id_col, ts_col], as_index=False)[target_col].mean()

    first_id = work[id_col].iloc[0]
    first_ts = work.loc[work[id_col] == first_id, ts_col]
    inferred_freq = pd.infer_freq(first_ts) if len(first_ts) >= 3 else None
    if not inferred_freq:
        diffs = first_ts.diff().dropna()
        median_delta = diffs.median() if not diffs.empty else pd.Timedelta(days=1)
        inferred_freq = pd.tseries.frequencies.to_offset(median_delta).freqstr

    repaired_frames: list[pd.DataFrame] = []
    gaps_filled = 0
    for sid, grp in work.groupby(id_col, sort=False):
        grp = grp.set_index(ts_col).sort_index()
        full_idx = pd.date_range(grp.index.min(), grp.index.max(), freq=inferred_freq)
        if len(full_idx) != len(grp):
            gaps_filled += abs(len(full_idx) - len(grp))
        reindexed = grp[[target_col]].reindex(full_idx)
        reindexed[target_col] = reindexed[target_col].interpolate(method="linear").ffill().bfill()
        reindexed[id_col] = sid
        reindexed[ts_col] = reindexed.index
        repaired_frames.append(reindexed[[id_col, ts_col, target_col]].reset_index(drop=True))

    if gaps_filled > 0:
        warnings.append(f"Regularized {gaps_filled} irregular/missing timestamps onto '{inferred_freq}' grid.")

    return pd.concat(repaired_frames, ignore_index=True), str(inferred_freq), warnings


def _seasonal_period_from_freq(freq: str) -> int:
    base = "".join(ch for ch in freq if ch.isalpha())
    return SEASONAL_PERIODS.get(base, 1)


def _compute_rolling_backtest(
    pipeline: Chronos3Pipeline,
    panel: pd.DataFrame,
    id_col: str,
    ts_col: str,
    target_col: str,
    horizon: int,
    seasonal_m: int,
) -> BacktestMetrics:
    min_len = int(panel.groupby(id_col).size().min())
    bt_h = min(horizon, max(2, min_len // 5))

    train_parts, actual_parts = [], []
    for _, grp in panel.groupby(id_col, sort=False):
        train_parts.append(grp.iloc[:-bt_h])
        actual_parts.append(grp.iloc[-bt_h:])

    bt_train = pd.concat(train_parts, ignore_index=True)
    bt_actual = pd.concat(actual_parts, ignore_index=True)

    bt_pred = pipeline.predict_df(
        bt_train,
        prediction_length=bt_h,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column=id_col,
        timestamp_column=ts_col,
        target=target_col,
    )

    merged = bt_actual.merge(
        bt_pred[[id_col, ts_col, "0.5"]],
        on=[id_col, ts_col],
        how="inner",
    )

    chronos_mases: list[float] = []
    naive_mases: list[float] = []
    for sid, train_grp in bt_train.groupby(id_col, sort=False):
        y_train = train_grp[target_col].to_numpy(dtype=float)
        m = seasonal_m if len(y_train) > seasonal_m else 1
        scale = float(np.mean(np.abs(y_train[m:] - y_train[:-m])))
        if scale < 1e-8:
            scale = max(float(np.std(y_train)), 1.0)

        eval_grp = merged[merged[id_col] == sid]
        if eval_grp.empty:
            continue
        y_true = eval_grp[target_col].to_numpy(dtype=float)
        y_hat = eval_grp["0.5"].to_numpy(dtype=float)

        season_tail = y_train[-m:]
        y_naive = np.resize(season_tail, len(y_true))

        chronos_mases.append(float(np.mean(np.abs(y_true - y_hat)) / scale))
        naive_mases.append(float(np.mean(np.abs(y_true - y_naive)) / scale))

    c_score = round(float(np.mean(chronos_mases)), 4) if chronos_mases else 1.0
    n_score = round(float(np.mean(naive_mases)), 4) if naive_mases else 1.0
    rel_imp = round(((n_score - c_score) / max(n_score, 1e-8)) * 100.0, 2)

    return BacktestMetrics(
        metric_name="MASE",
        specialist_score=c_score,
        baseline_name=f"SeasonalNaive(m={seasonal_m})",
        baseline_score=n_score,
        relative_improvement_pct=rel_imp,
    )


def _try_build_text_steering(
    panel: pd.DataFrame,
    id_col: str,
    ts_col: str,
    freq: str,
    horizon: int,
    context_notes: str | None,
) -> tuple[Any | None, str | None, list[str]]:
    """Builds Chronos-3 ForecastTexts via OpenAI-compatible Concierge LLM if configured."""
    if not context_notes or not context_notes.strip():
        return None, None, []

    warnings: list[str] = []
    if horizon > 1024:
        warnings.append("Chronos-3 text steering requires horizon <= 1024; running numeric-only.")
        return None, None, warnings

    llm_url = os.getenv("CONCIERGE_LLM_BASE_URL")
    if not llm_url:
        warnings.append("CONCIERGE_LLM_BASE_URL unset; skipped text-note translation.")
        return None, None, warnings

    try:
        import httpx
        from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement

        prompt = (
            "Convert this forecasting note into a JSON array of Chronos-3 statements. "
            f"Forecast horizon is {horizon} steps at frequency '{freq}'. "
            "Each item must have keys: 'type' ('level_shift' or 'jump'), "
            "'start_step' (int, 0 to horizon-1), 'end_step' (int, >= start_step), "
            "and 'sentence' (restricted English shock description, e.g. "
            "'a temporary positive level shift, from 2 to 5 steps into the forecast window, "
            "with a magnitude around 0.5 of the context range.'). "
            f"User note: {context_notes!r}. Output ONLY valid JSON list."
        )
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(
                f"{llm_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {os.getenv('CONCIERGE_LLM_API_KEY', 'local')}"},
                json={
                    "model": os.getenv("CONCIERGE_LLM_MODEL", "Qwen/Qwen3-8B-FP8"),
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                },
            )
            resp.raise_for_status()
            raw_content = resp.json()["choices"][0]["message"]["content"]
            start, end = raw_content.find("["), raw_content.rfind("]")
            parsed = json.loads(raw_content[start : end + 1])

        statements = tuple(
            Statement(
                sentence=str(item["sentence"]),
                type=str(item["type"]),
                episodes=((int(item["start_step"]), int(item["end_step"])),),
            )
            for item in parsed
        )
        if not statements:
            return None, None, warnings

        items = {}
        for sid, grp in panel.groupby(id_col, sort=False):
            cutoff_ts = pd.Timestamp(grp[ts_col].max())
            items[str(sid)] = ItemTranslation(cutoff=cutoff_ts, statements=statements)

        ft = ForecastTexts(freq=freq, prediction_length=horizon, items=items)
        return ft, context_notes.strip(), warnings
    except Exception as exc:
        warnings.append(
            f"Text note could not be translated cleanly ({type(exc).__name__}); ran numeric Chronos-3."
        )
        return None, None, warnings


def validate_dataset(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
    issues: list[ValidationIssue] = []
    try:
        df = _load_dataframe(store, req.input_uri)
    except Exception as exc:
        return ValidateResponse(
            valid=False,
            issues=[ValidationIssue(severity="error", code="LOAD_ERROR", message=str(exc))],
        )

    id_col, ts_col, target_col = _detect_columns(df, req.parameters)
    if not ts_col or ts_col not in df.columns:
        issues.append(
            ValidationIssue(
                severity="error",
                code="MISSING_TIMESTAMP",
                message="Could not find a valid timestamp/date column.",
            )
        )
    if not target_col or target_col not in df.columns:
        issues.append(
            ValidationIssue(
                severity="error",
                code="MISSING_TARGET",
                message="Could not find a numeric target column to forecast.",
            )
        )
    if not id_col:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="SINGLE_SERIES_ASSUMED",
                message="No series ID column detected; treating table as a single time series.",
            )
        )

    if len(df) < 12:
        issues.append(
            ValidationIssue(
                severity="error",
                code="INSUFFICIENT_HISTORY",
                message=f"Need at least 12 historical rows for zero-shot forecasting (got {len(df)}).",
            )
        )

    has_errors = any(i.severity == "error" for i in issues)
    schema = {col: str(dtype) for col, dtype in df.dtypes.items()}
    return ValidateResponse(
        valid=not has_errors,
        inferred_schema=schema,
        row_count=len(df),
        issues=issues,
    )


def run_forecast(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        df = _load_dataframe(store, req.input_uri)
        id_col, ts_col, target_col = _detect_columns(df, req.parameters)
        if not ts_col or not target_col:
            raise ValueError("Both timestamp_column and target_column are required.")

        if not id_col:
            id_col = "_series_id"
            df[id_col] = "series_0"

        horizon = int(req.parameters.get("horizon", 14))
        model_id = str(
            req.parameters.get("model_id") or BRACKET_TO_MODEL.get(req.hardware_bracket, "amazon/chronos-3-base")
        )
        device_override = "cpu" if req.hardware_bracket == "cpu" else None

        panel, freq, warnings = _regularize_panel(df, id_col, ts_col, target_col)
        pipeline = get_chronos_pipeline(model_id=model_id, device=device_override)

        seasonal_m = _seasonal_period_from_freq(freq)
        backtest = _compute_rolling_backtest(
            pipeline=pipeline,
            panel=panel,
            id_col=id_col,
            ts_col=ts_col,
            target_col=target_col,
            horizon=horizon,
            seasonal_m=seasonal_m,
        )

        forecast_texts, applied_note, text_warnings = _try_build_text_steering(
            panel=panel,
            id_col=id_col,
            ts_col=ts_col,
            freq=freq,
            horizon=horizon,
            context_notes=req.context_notes,
        )
        warnings.extend(text_warnings)

        predict_kwargs: dict[str, Any] = {
            "prediction_length": horizon,
            "quantile_levels": [0.1, 0.5, 0.9],
            "id_column": id_col,
            "timestamp_column": ts_col,
            "target": target_col,
        }
        if forecast_texts is not None:
            predict_kwargs["text"] = forecast_texts

        pred_df = pipeline.predict_df(panel, **predict_kwargs)
        out_df = pred_df.rename(
            columns={"0.1": "p10", "0.5": "p50", "0.9": "p90", "predictions": "point_forecast"}
        )

        # Write Parquet forecast artifact to S3/RustFS
        buf = io.BytesIO()
        out_df.to_parquet(buf, index=False)
        prefix = req.output_prefix.strip("/")
        parquet_uri = store.upload_bytes(
            buf.getvalue(),
            f"{prefix}/forecast.parquet",
            content_type="application/octet-stream",
        )

        # Build Right-Pane Visual Canvas JSON (last 90 history points + forecast fan per series)
        canvas_series: list[dict[str, Any]] = []
        for sid, hist_grp in panel.groupby(id_col, sort=False):
            tail_hist = hist_grp.tail(90)
            f_grp = out_df[out_df[id_col] == sid]
            canvas_series.append(
                {
                    "series_id": str(sid),
                    "history": [
                        {"timestamp": pd.Timestamp(r[ts_col]).isoformat(), "value": float(r[target_col])}
                        for _, r in tail_hist.iterrows()
                    ],
                    "forecast": [
                        {
                            "timestamp": pd.Timestamp(r[ts_col]).isoformat(),
                            "p10": float(r["p10"]),
                            "p50": float(r["p50"]),
                            "p90": float(r["p90"]),
                        }
                        for _, r in f_grp.iterrows()
                    ],
                }
            )

        canvas_uri = store.put_json(
            {
                "chart_type": "forecast_fan",
                "model_used": model_id,
                "target_column": target_col,
                "frequency": freq,
                "horizon": horizon,
                "backtest": backtest.model_dump(),
                "series": canvas_series,
            },
            f"{prefix}/canvas.json",
        )

        peak_idx = out_df["p50"].idxmax()
        peak_row = out_df.loc[peak_idx]
        avg_band = float((out_df["p90"] - out_df["p10"]).mean())

        summary = ForecastSummary(
            model_used=model_id,
            series_count=int(panel[id_col].nunique()),
            horizon=horizon,
            frequency=freq,
            context_note_applied=applied_note,
            backtest=backtest,
            peak_timestamp=pd.Timestamp(peak_row[ts_col]).isoformat(),
            peak_median_value=round(float(peak_row["p50"]), 4),
            avg_p10_p90_band_width=round(avg_band, 4),
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=parquet_uri,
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
