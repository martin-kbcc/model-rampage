from __future__ import annotations

import io
import json
import math
from typing import Any
import uuid

import asyncpg
import numpy as np
import polars as pl

from app.db import _normalize_dsn
from rampage_contracts import ArtifactStore

_DRIFT_DDL_READY = False

DRIFT_DDL = """
CREATE TABLE IF NOT EXISTS drift_events (
    event_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_slug TEXT NOT NULL,
    status TEXT NOT NULL,
    max_psi DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    drifted_columns_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    headline TEXT NOT NULL DEFAULT '',
    report_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_drift_events_created ON drift_events(created_at DESC);
"""


async def ensure_drift_tables() -> None:
    global _DRIFT_DDL_READY
    if _DRIFT_DDL_READY:
        return
    conn = await asyncpg.connect(_normalize_dsn())
    try:
        await conn.execute(DRIFT_DDL)
        _DRIFT_DDL_READY = True
    finally:
        await conn.close()


def _read_tabular_if_supported(store: ArtifactStore, uri: str | None) -> pl.DataFrame | None:
    if not uri:
        return None
    low = uri.split("?", 1)[0].lower()
    if not low.endswith((".csv", ".parquet")):
        return None
    raw = store.download_bytes(uri)
    if low.endswith(".parquet"):
        return pl.read_parquet(io.BytesIO(raw))
    return pl.read_csv(io.BytesIO(raw), infer_schema_length=5000, try_parse_dates=True)


def _numeric_psi(ref_vals: np.ndarray, cur_vals: np.ndarray) -> float:
    """
    Computes 4-quartile Population Stability Index (PSI) with Laplace smoothing (eps=0.005)
    plus standardized mean-shift sensitivity when incoming values jump completely outside baseline bounds.
    """
    if ref_vals.size < 4 or cur_vals.size < 2:
        return 0.0
    q25, q50, q75 = np.quantile(ref_vals, [0.25, 0.50, 0.75]).tolist()
    raw_edges = sorted({float(q25), float(q50), float(q75)})
    edges = [-np.inf] + raw_edges + [np.inf]
    if len(edges) < 3:
        r_std = max(float(np.std(ref_vals)), 1e-6)
        z_shift = abs(float(np.mean(cur_vals)) - float(np.mean(ref_vals))) / r_std
        return round(0.18 * (z_shift ** 2), 4)

    ref_hist, _ = np.histogram(ref_vals, bins=edges)
    cur_hist, _ = np.histogram(cur_vals, bins=edges)

    eps = 0.005
    ref_p = (ref_hist.astype(np.float64) / float(ref_vals.size)) + eps
    cur_p = (cur_hist.astype(np.float64) / float(cur_vals.size)) + eps
    ref_p /= ref_p.sum()
    cur_p /= cur_p.sum()

    psi = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))

    # Also capture extreme magnitude shifts beyond the 4th quartile (e.g., 10x unit mismatch: cents vs dollars)
    r_iqr = max(float(q75 - q25), float(np.std(ref_vals)), 1e-6)
    mean_z = abs(float(np.mean(cur_vals)) - float(np.mean(ref_vals))) / r_iqr
    if mean_z > 2.2:
        psi = max(psi, round(0.15 * mean_z, 4))
    return round(max(0.0, psi), 4)


def _categorical_psi(ref_series: pl.Series, cur_series: pl.Series) -> float:
    ref_clean = ref_series.drop_nulls().cast(pl.String)
    cur_clean = cur_series.drop_nulls().cast(pl.String)
    if ref_clean.len() < 6 or cur_clean.len() < 3:
        return 0.0
    # Skip high-cardinality ID columns (e.g., lead_id, customer_id)
    if ref_clean.n_unique() > max(12, int(0.65 * ref_clean.len())):
        return 0.0

    ref_counts = ref_clean.value_counts()
    top_cats = set(ref_counts.sort("count", descending=True).head(8)[ref_clean.name].to_list())
    eps = 0.005

    ref_map: dict[str, int] = {k: 0 for k in top_cats}
    ref_other = 0
    for val in ref_clean.to_list():
        if val in ref_map:
            ref_map[val] += 1
        else:
            ref_other += 1

    cur_map: dict[str, int] = {k: 0 for k in top_cats}
    cur_other = 0
    for val in cur_clean.to_list():
        if val in cur_map:
            cur_map[val] += 1
        else:
            cur_other += 1

    keys = sorted(top_cats) + ["__OTHER__"]
    ref_vec = np.asarray([ref_map.get(k, ref_other) for k in keys], dtype=np.float64) / float(ref_clean.len()) + eps
    cur_vec = np.asarray([cur_map.get(k, cur_other) for k in keys], dtype=np.float64) / float(cur_clean.len()) + eps
    ref_vec /= ref_vec.sum()
    cur_vec /= cur_vec.sum()
    return round(max(0.0, float(np.sum((cur_vec - ref_vec) * np.log(cur_vec / ref_vec)))), 4)


def compute_tabular_drift_report(
    ref_df: pl.DataFrame,
    cur_df: pl.DataFrame,
    *,
    exclude_columns: set[str] | None = None,
) -> dict[str, Any]:
    """
    Compares an incoming tabular batch (`cur_df`) against a historical baseline (`ref_df`)
    and produces both rigorous PSI metrics and a plain-English commercial Data Health verdict.
    """
    skip = {c.lower() for c in (exclude_columns or set()) if c}
    skip.update({"predicted_probability", "predicted_class", "prediction", "row_id"})

    ref_features = [c for c in ref_df.columns if c.lower() not in skip]
    cur_cols_set = set(cur_df.columns)

    missing_columns = [c for c in ref_features if c not in cur_cols_set]
    null_spike_columns: list[str] = []
    column_metrics: list[dict[str, Any]] = []
    drifted_columns: list[str] = []

    for col in ref_features:
        if col not in cur_cols_set:
            continue
        r_s = ref_df[col]
        c_s = cur_df[col]
        r_null_rate = r_s.null_count() / float(max(1, ref_df.height))
        c_null_rate = c_s.null_count() / float(max(1, cur_df.height))
        null_delta = round(c_null_rate - r_null_rate, 4)
        if null_delta >= 0.25:
            null_spike_columns.append(col)

        if r_s.dtype.is_numeric():
            r_np = r_s.drop_nulls().cast(pl.Float64, strict=False).drop_nulls().to_numpy()
            c_np = c_s.drop_nulls().cast(pl.Float64, strict=False).drop_nulls().to_numpy()
            r_np = r_np[np.isfinite(r_np)]
            c_np = c_np[np.isfinite(c_np)]
            psi = _numeric_psi(r_np, c_np)
            r_mean = round(float(np.mean(r_np)), 2) if r_np.size else 0.0
            c_mean = round(float(np.mean(c_np)), 2) if c_np.size else 0.0
            col_status = "drift_detected" if psi >= 0.25 else ("moderate_shift" if psi >= 0.15 else "healthy")
            if col_status == "drift_detected" or col in null_spike_columns:
                drifted_columns.append(col)
            column_metrics.append(
                {
                    "column": col,
                    "kind": "numeric",
                    "psi": psi,
                    "baseline_mean": r_mean,
                    "incoming_mean": c_mean,
                    "null_rate_increase": max(0.0, null_delta),
                    "status": "drift_detected" if col in null_spike_columns else col_status,
                }
            )
        else:
            psi = _categorical_psi(r_s, c_s)
            col_status = "drift_detected" if psi >= 0.25 else ("moderate_shift" if psi >= 0.15 else "healthy")
            if col_status == "drift_detected" or col in null_spike_columns:
                drifted_columns.append(col)
            column_metrics.append(
                {
                    "column": col,
                    "kind": "categorical",
                    "psi": psi,
                    "baseline_mean": None,
                    "incoming_mean": None,
                    "null_rate_increase": max(0.0, null_delta),
                    "status": "drift_detected" if col in null_spike_columns else col_status,
                }
            )

    column_metrics.sort(key=lambda m: float(m["psi"]), reverse=True)
    max_psi = round(max((float(m["psi"]) for m in column_metrics), default=0.0), 4)

    if missing_columns or null_spike_columns or max_psi >= 0.25:
        overall = "drift_detected"
    elif max_psi >= 0.15:
        overall = "moderate_shift"
    else:
        overall = "healthy"

    # Plain-English commercial headline
    if overall == "healthy":
        headline = (
            f"Data Health Passed: Incoming batch ({cur_df.height} rows) closely matches your historical "
            f"baseline across {len(column_metrics)} checked columns (max shift score {max_psi:.2f})."
        )
    elif missing_columns:
        headline = (
            f"Data Format Warning: Incoming file is missing expected column(s): {', '.join(missing_columns)}. "
            f"Verify your spreadsheet export headers before relying on automated decisions."
        )
    elif null_spike_columns:
        headline = (
            f"Blank-Cells Warning: Column(s) {', '.join(null_spike_columns)} arrived with a sharp spike in blank values "
            f"compared to your saved baseline."
        )
    else:
        top_m = column_metrics[0]
        mean_note = (
            f" (average changed from {top_m['baseline_mean']} to {top_m['incoming_mean']})"
            if top_m["baseline_mean"] is not None
            else ""
        )
        if overall == "drift_detected":
            headline = (
                f"Data Shift Warning: '{top_m['column']}' shifted significantly from your saved baseline"
                f"{mean_note} (shift score {max_psi:.2f}). Check for unit changes or refresh your Saved Predictor with recent examples."
            )
        else:
            headline = (
                f"Mild Data Shift Notice: '{top_m['column']}' showed a moderate shift{mean_note} (shift score {max_psi:.2f}), "
                f"still within safe operating tolerances."
            )

    return {
        "status": overall,
        "max_psi": max_psi,
        "baseline_rows": ref_df.height,
        "incoming_rows": cur_df.height,
        "checked_columns_count": len(column_metrics),
        "missing_columns": missing_columns,
        "null_spike_columns": null_spike_columns,
        "drifted_columns": drifted_columns,
        "headline": headline,
        "columns": column_metrics,
    }


async def log_and_evaluate_drift(
    store: ArtifactStore,
    *,
    baseline_uri: str | None,
    incoming_uri: str | None,
    source_type: str,
    source_slug: str,
    exclude_columns: set[str] | None = None,
) -> dict[str, Any] | None:
    ref_df = _read_tabular_if_supported(store, baseline_uri)
    cur_df = _read_tabular_if_supported(store, incoming_uri)
    if ref_df is None or cur_df is None or cur_df.height == 0:
        return None

    report = compute_tabular_drift_report(ref_df, cur_df, exclude_columns=exclude_columns)
    await ensure_drift_tables()
    event_id = f"drf_{uuid.uuid4().hex[:10]}"
    report["event_id"] = event_id
    conn = await asyncpg.connect(_normalize_dsn())
    try:
        await conn.execute(
            """
            INSERT INTO drift_events (
                event_id, source_type, source_slug, status, max_psi,
                drifted_columns_json, headline, report_json
            ) VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8::jsonb)
            """,
            event_id,
            source_type,
            source_slug,
            report["status"],
            float(report["max_psi"]),
            json.dumps(report["drifted_columns"]),
            report["headline"],
            json.dumps(report),
        )
    finally:
        await conn.close()
    return report


async def list_recent_drift_events(limit: int = 30) -> list[dict[str, Any]]:
    await ensure_drift_tables()
    conn = await asyncpg.connect(_normalize_dsn())
    try:
        rows = await conn.fetch(
            "SELECT * FROM drift_events ORDER BY created_at DESC LIMIT $1",
            limit,
        )
        return [
            {
                "event_id": r["event_id"],
                "source_type": r["source_type"],
                "source_slug": r["source_slug"],
                "status": r["status"],
                "max_psi": float(r["max_psi"] or 0.0),
                "drifted_columns": json.loads(r["drifted_columns_json"])
                if isinstance(r["drifted_columns_json"], str)
                else (r["drifted_columns_json"] or []),
                "headline": r["headline"] or "",
                "report": json.loads(r["report_json"])
                if isinstance(r["report_json"], str)
                else (r["report_json"] or {}),
                "created_at": r["created_at"].isoformat() if r["created_at"] else "",
            }
            for r in rows
        ]
    finally:
        await conn.close()
