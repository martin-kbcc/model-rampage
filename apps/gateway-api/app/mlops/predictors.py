from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
from typing import Any
import uuid
import zipfile

import asyncpg
import polars as pl

from app.catalog import slugify_dataset_name
from app.concierge.tools import ServiceRegistryClient, profile_tabular_artifact
from app.db import _normalize_dsn
from app.mlops.batch_engine import create_batch_job_record, execute_batch_job
from rampage_contracts import ArtifactStore, PredictResponse

_PREDICTORS_DDL_READY = False

PREDICTORS_DDL = """
CREATE TABLE IF NOT EXISTS saved_predictors (
    predictor_id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    predictor_kind TEXT NOT NULL,
    service_id TEXT NOT NULL,
    target_domain TEXT NOT NULL,
    active_version INT NOT NULL DEFAULT 1,
    source_dataset_uri TEXT,
    frozen_context_uri TEXT,
    context_row_count INT NOT NULL DEFAULT 0,
    target_table TEXT,
    target_column TEXT,
    feature_schema_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    parameters_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    validation_metric_name TEXT,
    validation_metric_value DOUBLE PRECISION,
    description TEXT NOT NULL DEFAULT '',
    total_batches_scored INT NOT NULL DEFAULT 0,
    last_scored_output_uri TEXT,
    last_scored_canvas_uri TEXT,
    last_scored_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS saved_predictor_versions (
    version_id TEXT PRIMARY KEY,
    predictor_id TEXT NOT NULL REFERENCES saved_predictors(predictor_id) ON DELETE CASCADE,
    version_num INT NOT NULL,
    source_dataset_uri TEXT,
    frozen_context_uri TEXT,
    context_row_count INT NOT NULL DEFAULT 0,
    content_sha256 TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(predictor_id, version_num)
);

CREATE TABLE IF NOT EXISTS finetuned_models (
    model_id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    base_architecture TEXT NOT NULL,
    task_domain TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ready',
    training_dataset_uri TEXT,
    checkpoint_uri TEXT,
    epochs INT NOT NULL DEFAULT 0,
    metric_name TEXT,
    metric_value DOUBLE PRECISION,
    baseline_zero_shot_value DOUBLE PRECISION,
    latency_ms DOUBLE PRECISION,
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_saved_predictors_updated ON saved_predictors(updated_at DESC);
"""

BATCH_ARCHIVE_SERVICES = {
    "svc-vision-segment": "segmentation",
    "svc-vision-anomaly": "vision",
    "svc-geometry-3d": "geometry_3d",
    "svc-documents": "documents",
    "svc-eo-spectral": "eo_spectral",
    "svc-audio": "audio",
    "svc-video-track": "video",
    "svc-optimizer": "optimization",
    "svc-causal": "causal",
    "svc-rag": "rag",
    "svc-coder": "coding",
}

SERVICE_TO_DOMAIN = {
    "svc-forecasting": "forecasting",
    "svc-tabular": "tabular",
    "svc-documents": "documents",
    "svc-vision-anomaly": "vision",
    "svc-vision-segment": "segmentation",
    "svc-geometry-3d": "geometry_3d",
    "svc-telemetry": "telemetry",
    "svc-relational": "relational",
    "svc-eo-spectral": "eo_spectral",
    "svc-audio": "audio",
    "svc-video-track": "video",
    "svc-optimizer": "optimization",
    "svc-causal": "causal",
    "svc-rag": "rag",
    "svc-coder": "coding",
}


async def _pg() -> asyncpg.Connection:
    return await asyncpg.connect(_normalize_dsn())


async def ensure_predictor_tables() -> None:
    global _PREDICTORS_DDL_READY
    if _PREDICTORS_DDL_READY:
        return
    conn = await _pg()
    try:
        await conn.execute(PREDICTORS_DDL)
        _PREDICTORS_DDL_READY = True
    finally:
        await conn.close()


def _jloads(val: Any, fallback: Any) -> Any:
    if val is None:
        return fallback
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return fallback
    return fallback


def _row_to_predictor(row: asyncpg.Record) -> dict[str, Any]:
    return {
        "predictor_id": row["predictor_id"],
        "slug": row["slug"],
        "display_name": row["display_name"],
        "predictor_kind": row["predictor_kind"],
        "service_id": row["service_id"],
        "target_domain": row["target_domain"],
        "active_version": int(row["active_version"]),
        "source_dataset_uri": row["source_dataset_uri"],
        "frozen_context_uri": row["frozen_context_uri"],
        "context_row_count": int(row["context_row_count"] or 0),
        "target_table": row["target_table"],
        "target_column": row["target_column"],
        "feature_schema": _jloads(row["feature_schema_json"], []),
        "parameters": _jloads(row["parameters_json"], {}),
        "validation_metric_name": row["validation_metric_name"],
        "validation_metric_value": (
            float(row["validation_metric_value"])
            if row["validation_metric_value"] is not None
            else None
        ),
        "description": row["description"] or "",
        "total_batches_scored": int(row["total_batches_scored"] or 0),
        "last_scored_output_uri": row["last_scored_output_uri"],
        "last_scored_canvas_uri": row["last_scored_canvas_uri"],
        "last_scored_at": row["last_scored_at"].isoformat() if row["last_scored_at"] else None,
        "created_at": row["created_at"].isoformat() if row["created_at"] else "",
        "updated_at": row["updated_at"].isoformat() if row["updated_at"] else "",
    }


async def _unique_predictor_slug(conn: asyncpg.Connection, base: str) -> str:
    cand = slugify_dataset_name(base)
    idx = 1
    while True:
        exists = await conn.fetchval("SELECT 1 FROM saved_predictors WHERE slug = $1", cand)
        if not exists:
            return cand
        idx += 1
        cand = f"{slugify_dataset_name(base)}_{idx}"


def _read_tabular_bytes(raw: bytes, uri_or_name: str) -> pl.DataFrame:
    low = uri_or_name.split("?", 1)[0].lower()
    if low.endswith(".parquet"):
        return pl.read_parquet(io.BytesIO(raw))
    return pl.read_csv(io.BytesIO(raw), infer_schema_length=5000, try_parse_dates=True)


def _extract_relational_tables_from_bytes(raw: bytes, uri_or_name: str) -> dict[str, pl.DataFrame]:
    low = uri_or_name.split("?", 1)[0].lower()
    tables: dict[str, pl.DataFrame] = {}
    if low.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/") or "/__MACOSX" in member or Path(member).name.startswith("."):
                    continue
                ext = Path(member).suffix.lower()
                if ext not in {".csv", ".parquet"}:
                    continue
                mb = zf.read(member)
                df_m = (
                    pl.read_parquet(io.BytesIO(mb))
                    if ext == ".parquet"
                    else pl.read_csv(io.BytesIO(mb), infer_schema_length=5000, try_parse_dates=True)
                )
                tables[Path(member).stem.lower()] = df_m
    elif low.endswith((".sqlite", ".db")):
        import pandas as pd

        ext = "." + low.rsplit(".", 1)[-1]
        with tempfile.NamedTemporaryFile(suffix=ext) as tmp:
            tmp.write(raw)
            tmp.flush()
            conn = sqlite3.connect(tmp.name)
            try:
                names = [
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                    ).fetchall()
                ]
                for tn in names:
                    tables[tn.lower()] = pl.from_pandas(pd.read_sql_query(f'SELECT * FROM "{tn}"', conn))
            finally:
                conn.close()
    return tables


def _infer_relational_target(
    tables: dict[str, pl.DataFrame],
    req_table: str | None,
    req_col: str | None,
) -> tuple[str, str]:
    if req_table and req_table.lower() in tables:
        t_name = req_table.lower()
        df_t = tables[t_name]
        if req_col and req_col in df_t.columns:
            return t_name, req_col
    # Auto-detect table/column with partial nulls (scoring tail) or standard outcome name
    target_tokens = {"account_default", "default", "churn", "fraud", "target", "label", "outcome"}
    for t_name, df_t in tables.items():
        for col in df_t.columns:
            if col.lower() in target_tokens:
                return t_name, col
    for t_name, df_t in tables.items():
        for col in reversed(df_t.columns):
            nc = df_t[col].null_count()
            if 0 < nc < df_t.height:
                return t_name, col
    first_t = next(iter(tables.keys()))
    return first_t, tables[first_t].columns[-1]


def _build_frozen_context_artifact(
    store: ArtifactStore,
    *,
    slug: str,
    version_num: int,
    service_id: str,
    source_dataset_uri: str | None,
    target_table: str | None,
    target_column: str | None,
) -> tuple[str, str | None, int, str | None, str | None, list[str], str]:
    """
    Extracts and freezes the clean labeled reference context (0 gradient steps):
      - `svc-tabular`    -> `in_context_tabular` (`frozen_context.parquet` with non-null target rows)
      - `svc-relational` -> `in_context_relational` (`frozen_context.zip` with non-null root target entities + child tables)
      - `svc-forecasting`-> `in_context_forecast` (`frozen_context.parquet` historical series)
      - All other specs  -> `zero_shot_task` (frozen prompts/thresholds/config; optional baseline URI)
    Returns `(predictor_kind, frozen_uri, context_rows, resolved_table, resolved_col, schema_list, sha256)`.
    """
    if service_id == "svc-tabular":
        if not source_dataset_uri:
            raise ValueError("svc-tabular In-Context Predictor requires a labeled source_dataset_uri.")
        raw = store.download_bytes(source_dataset_uri)
        df = _read_tabular_bytes(raw, source_dataset_uri)
        t_col = target_column
        if not t_col or t_col not in df.columns:
            prof = profile_tabular_artifact(store, source_dataset_uri)
            if getattr(prof, "target_candidates", None):
                t_col = prof.target_candidates[0].column
            else:
                t_col = df.columns[-1]
        ctx_df = df.filter(pl.col(t_col).is_not_null())
        if ctx_df.height < 4:
            raise ValueError(f"Column '{t_col}' only has {ctx_df.height} labeled rows; need at least 4.")
        buf = io.BytesIO()
        ctx_df.write_parquet(buf)
        b_out = buf.getvalue()
        sha = hashlib.sha256(b_out).hexdigest()
        f_uri = store.upload_bytes(
            b_out,
            f"predictors/{slug}/v{version_num}/frozen_context.parquet",
            content_type="application/octet-stream",
        )
        feat_cols = [c for c in ctx_df.columns if c != t_col]
        return "in_context_tabular", f_uri, ctx_df.height, None, t_col, feat_cols, sha

    if service_id == "svc-relational":
        if not source_dataset_uri:
            raise ValueError("svc-relational In-Context Predictor requires a multi-table .zip/.sqlite source_dataset_uri.")
        raw = store.download_bytes(source_dataset_uri)
        tables = _extract_relational_tables_from_bytes(raw, source_dataset_uri)
        if not tables:
            raise ValueError("No relational tables found in source_dataset_uri.")
        t_tbl, t_col = _infer_relational_target(tables, target_table, target_column)
        root_df = tables[t_tbl]
        labeled_root = root_df.filter(pl.col(t_col).is_not_null())
        if labeled_root.height < 4:
            raise ValueError(f"Root table '{t_tbl}.{t_col}' has fewer than 4 labeled entities.")
        tables[t_tbl] = labeled_root

        z_buf = io.BytesIO()
        with zipfile.ZipFile(z_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name_k, df_k in sorted(tables.items()):
                p_buf = io.BytesIO()
                df_k.write_parquet(p_buf)
                zf.writestr(f"{name_k}.parquet", p_buf.getvalue())
        b_out = z_buf.getvalue()
        sha = hashlib.sha256(b_out).hexdigest()
        f_uri = store.upload_bytes(
            b_out,
            f"predictors/{slug}/v{version_num}/frozen_context.zip",
            content_type="application/zip",
        )
        schema_desc = [f"{k} ({v.height} rows x {v.width} cols)" for k, v in sorted(tables.items())]
        return "in_context_relational", f_uri, labeled_root.height, t_tbl, t_col, schema_desc, sha

    if service_id == "svc-forecasting" and source_dataset_uri:
        raw = store.download_bytes(source_dataset_uri)
        df = _read_tabular_bytes(raw, source_dataset_uri)
        buf = io.BytesIO()
        df.write_parquet(buf)
        b_out = buf.getvalue()
        sha = hashlib.sha256(b_out).hexdigest()
        f_uri = store.upload_bytes(
            b_out,
            f"predictors/{slug}/v{version_num}/frozen_context.parquet",
            content_type="application/octet-stream",
        )
        return "in_context_forecast", f_uri, df.height, None, target_column, list(df.columns), sha

    # Zero-shot frozen task profile (SAM 2.1 prompts, WinCLIP defect target, Prithvi-EO threshold, etc.)
    return "zero_shot_task", source_dataset_uri, 0, None, target_column, [], ""


async def create_saved_predictor(
    store: ArtifactStore,
    *,
    display_name: str,
    service_id: str,
    slug: str | None = None,
    source_dataset_uri: str | None = None,
    target_table: str | None = None,
    target_column: str | None = None,
    parameters: dict[str, Any] | None = None,
    validation_metric_name: str | None = None,
    validation_metric_value: float | None = None,
    description: str = "",
) -> dict[str, Any]:
    await ensure_predictor_tables()
    store.ensure_bucket()
    if service_id not in SERVICE_TO_DOMAIN:
        raise ValueError(f"Unknown service_id '{service_id}'.")

    predictor_id = f"icp_{uuid.uuid4().hex[:10]}"
    conn = await _pg()
    try:
        final_slug = await _unique_predictor_slug(conn, slug or display_name)
        kind, frozen_uri, ctx_rows, res_tbl, res_col, feat_schema, sha = _build_frozen_context_artifact(
            store,
            slug=final_slug,
            version_num=1,
            service_id=service_id,
            source_dataset_uri=source_dataset_uri,
            target_table=target_table,
            target_column=target_column,
        )

        await conn.execute(
            """
            INSERT INTO saved_predictors (
                predictor_id, slug, display_name, predictor_kind, service_id, target_domain,
                active_version, source_dataset_uri, frozen_context_uri, context_row_count,
                target_table, target_column, feature_schema_json, parameters_json,
                validation_metric_name, validation_metric_value, description
            ) VALUES (
                $1, $2, $3, $4, $5, $6,
                1, $7, $8, $9,
                $10, $11, $12::jsonb, $13::jsonb,
                $14, $15, $16
            )
            """,
            predictor_id,
            final_slug,
            display_name.strip() or final_slug,
            kind,
            service_id,
            SERVICE_TO_DOMAIN[service_id],
            source_dataset_uri,
            frozen_uri,
            ctx_rows,
            res_tbl,
            res_col,
            json.dumps(feat_schema),
            json.dumps(parameters or {}),
            validation_metric_name,
            validation_metric_value,
            description.strip(),
        )

        await conn.execute(
            """
            INSERT INTO saved_predictor_versions (
                version_id, predictor_id, version_num, source_dataset_uri,
                frozen_context_uri, context_row_count, content_sha256, notes
            ) VALUES ($1, $2, 1, $3, $4, $5, $6, $7)
            """,
            f"icpv_{uuid.uuid4().hex[:10]}",
            predictor_id,
            source_dataset_uri,
            frozen_uri,
            ctx_rows,
            sha,
            "Initial frozen v1 context snapshot (0 gradient steps)",
        )

        row = await conn.fetchrow("SELECT * FROM saved_predictors WHERE predictor_id = $1", predictor_id)
        assert row is not None
        rec = _row_to_predictor(row)
        from app.tenancy import bind_current_tenant_resource
        await bind_current_tenant_resource("predictor", predictor_id, slug=clean_slug)
        return rec
    finally:
        await conn.close()


async def refresh_predictor_context_version(
    store: ArtifactStore,
    *,
    predictor_id: str,
    new_source_dataset_uri: str,
    notes: str = "Updated in-context reference rows",
) -> dict[str, Any]:
    await ensure_predictor_tables()
    conn = await _pg()
    try:
        cur = await conn.fetchrow("SELECT * FROM saved_predictors WHERE predictor_id = $1", predictor_id)
        if not cur:
            raise KeyError(f"Predictor '{predictor_id}' not found.")
        next_v = int(cur["active_version"]) + 1
        kind, frozen_uri, ctx_rows, res_tbl, res_col, feat_schema, sha = _build_frozen_context_artifact(
            store,
            slug=cur["slug"],
            version_num=next_v,
            service_id=cur["service_id"],
            source_dataset_uri=new_source_dataset_uri,
            target_table=cur["target_table"],
            target_column=cur["target_column"],
        )
        await conn.execute(
            """
            INSERT INTO saved_predictor_versions (
                version_id, predictor_id, version_num, source_dataset_uri,
                frozen_context_uri, context_row_count, content_sha256, notes
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            """,
            f"icpv_{uuid.uuid4().hex[:10]}",
            predictor_id,
            next_v,
            new_source_dataset_uri,
            frozen_uri,
            ctx_rows,
            sha,
            notes,
        )
        await conn.execute(
            """
            UPDATE saved_predictors
            SET active_version = $2,
                source_dataset_uri = $3,
                frozen_context_uri = $4,
                context_row_count = $5,
                feature_schema_json = $6::jsonb,
                updated_at = NOW()
            WHERE predictor_id = $1
            """,
            predictor_id,
            next_v,
            new_source_dataset_uri,
            frozen_uri,
            ctx_rows,
            json.dumps(feat_schema),
        )
        updated = await conn.fetchrow("SELECT * FROM saved_predictors WHERE predictor_id = $1", predictor_id)
        assert updated is not None
        return _row_to_predictor(updated)
    finally:
        await conn.close()


async def list_saved_predictors() -> list[dict[str, Any]]:
    await ensure_predictor_tables()
    conn = await _pg()
    try:
        rows = await conn.fetch("SELECT * FROM saved_predictors ORDER BY updated_at DESC")
        return [_row_to_predictor(r) for r in rows]
    finally:
        await conn.close()


async def get_saved_predictor(predictor_id_or_slug: str) -> dict[str, Any] | None:
    await ensure_predictor_tables()
    clean = predictor_id_or_slug.lstrip("@")
    conn = await _pg()
    try:
        row = await conn.fetchrow(
            "SELECT * FROM saved_predictors WHERE predictor_id = $1 OR slug = $1",
            clean,
        )
        return _row_to_predictor(row) if row else None
    finally:
        await conn.close()


async def delete_saved_predictor(store: ArtifactStore, predictor_id: str) -> dict[str, Any]:
    await ensure_predictor_tables()
    conn = await _pg()
    try:
        row = await conn.fetchrow("SELECT * FROM saved_predictors WHERE predictor_id = $1", predictor_id)
        if not row:
            raise KeyError(f"Predictor '{predictor_id}' not found.")
        slug = row["slug"]
        await conn.execute("DELETE FROM saved_predictors WHERE predictor_id = $1", predictor_id)
    finally:
        await conn.close()
    purged = store.delete_prefix(f"predictors/{slug}/")
    return {"deleted_predictor_id": predictor_id, "purged_objects": purged}


async def list_finetuned_models() -> list[dict[str, Any]]:
    await ensure_predictor_tables()
    conn = await _pg()
    try:
        rows = await conn.fetch("SELECT * FROM finetuned_models ORDER BY created_at DESC")
        return [
            {
                "model_id": r["model_id"],
                "slug": r["slug"],
                "display_name": r["display_name"],
                "base_architecture": r["base_architecture"],
                "task_domain": r["task_domain"],
                "status": r["status"],
                "epochs": int(r["epochs"] or 0),
                "metric_name": r["metric_name"],
                "metric_value": float(r["metric_value"]) if r["metric_value"] is not None else None,
                "baseline_zero_shot_value": (
                    float(r["baseline_zero_shot_value"])
                    if r["baseline_zero_shot_value"] is not None
                    else None
                ),
                "latency_ms": float(r["latency_ms"]) if r["latency_ms"] is not None else None,
                "notes": r["notes"] or "",
                "created_at": r["created_at"].isoformat() if r["created_at"] else "",
            }
            for r in rows
        ]
    finally:
        await conn.close()


async def score_batch_with_saved_predictor(
    predictor_id_or_slug: str,
    *,
    new_batch_uri: str,
    store: ArtifactStore,
    registry: ServiceRegistryClient,
    hardware_bracket: str = "gpu_pro_24gb",
) -> tuple[dict[str, Any], PredictResponse]:
    """
    Scores a brand-new unlabeled dataset or batch archive using a Saved In-Context / Zero-Shot Predictor:
      - `in_context_tabular`: Prepends frozen labeled support Parquet (`N_ctx` rows) to new unlabeled rows (`N_new`),
        runs `svc-tabular` (`TabICLv2`) in one frozen forward pass, and slices out the `N_new` scored rows!
      - `in_context_relational`: Merges frozen labeled multi-table graph (`frozen_context.zip`) with the new
        unlabeled entities + child tables, runs `svc-relational` (`RelICL + TabICLv2`), and returns the scored batch!
      - `zero_shot_task` on `.zip`/`.tar`: Runs Phase 7 NVMe `s5cmd` pre-stager + parallel GPU batch engine!
    """
    pred = await get_saved_predictor(predictor_id_or_slug)
    if not pred:
        raise KeyError(f"Saved predictor '{predictor_id_or_slug}' not found.")

    run_tag = f"icp_run_{uuid.uuid4().hex[:10]}"
    kind = pred["predictor_kind"]
    svc_id = pred["service_id"]
    params = dict(pred["parameters"] or {})
    t_col = pred["target_column"]
    t_tbl = pred["target_table"]

    if kind == "in_context_tabular":
        assert pred["frozen_context_uri"] and t_col
        ctx_df = pl.read_parquet(io.BytesIO(store.download_bytes(pred["frozen_context_uri"])))
        query_df = _read_tabular_bytes(store.download_bytes(new_batch_uri), new_batch_uri)
        n_query = query_df.height
        if n_query == 0:
            raise ValueError("Uploaded unlabeled batch contains 0 rows.")

        # Force target_column on the new query batch to None so TabICLv2 treats all N_new rows as the scoring tail
        target_dtype = ctx_df.schema[t_col]
        query_clean = query_df.with_columns(pl.lit(None, dtype=target_dtype).alias(t_col))
        combined_df = pl.concat([ctx_df, query_clean], how="diagonal_relaxed")

        c_buf = io.BytesIO()
        combined_df.write_parquet(c_buf)
        combined_uri = store.upload_bytes(
            c_buf.getvalue(),
            f"runs/{run_tag}/combined_icl_input.parquet",
            content_type="application/octet-stream",
        )
        params["target_column"] = t_col
        resp = await registry.predict(
            service_id="svc-tabular",
            input_uri=combined_uri,
            hardware_bracket=hardware_bracket,
            parameters=params,
        )
        if resp.status == "completed" and resp.output_artifact_uri:
            out_df = pl.read_parquet(io.BytesIO(store.download_bytes(resp.output_artifact_uri)))
            if out_df.height > n_query:
                out_df = out_df.tail(n_query)
            s_buf = io.BytesIO()
            out_df.write_parquet(s_buf)
            sliced_uri = store.upload_bytes(
                s_buf.getvalue(),
                f"runs/{run_tag}/scored_new_batch.parquet",
                content_type="application/octet-stream",
            )
            resp = resp.model_copy(update={"output_artifact_uri": sliced_uri})

    elif kind == "in_context_relational":
        assert pred["frozen_context_uri"] and t_tbl and t_col
        ctx_tables = _extract_relational_tables_from_bytes(
            store.download_bytes(pred["frozen_context_uri"]),
            pred["frozen_context_uri"],
        )
        query_tables = _extract_relational_tables_from_bytes(
            store.download_bytes(new_batch_uri),
            new_batch_uri,
        )
        if t_tbl not in query_tables:
            raise ValueError(
                f"New batch archive is missing target root table '{t_tbl}'. Found: {sorted(query_tables)}"
            )

        ctx_root = ctx_tables[t_tbl]
        q_root = query_tables[t_tbl]
        n_query = q_root.height
        target_dtype = ctx_root.schema[t_col]
        q_root_clean = q_root.with_columns(pl.lit(None, dtype=target_dtype).alias(t_col))

        # Deduplicate root PK if any ID overlaps with historical context
        pk_candidates = [c for c in ctx_root.columns if c.endswith("_id") and c in q_root_clean.columns]
        if pk_candidates:
            pk = pk_candidates[0]
            ctx_root = ctx_root.join(q_root_clean.select(pk), on=pk, how="anti")

        merged_tables: dict[str, pl.DataFrame] = {
            t_tbl: pl.concat([ctx_root, q_root_clean], how="diagonal_relaxed")
        }
        for tbl_name, ctx_child in ctx_tables.items():
            if tbl_name == t_tbl:
                continue
            if tbl_name in query_tables and query_tables[tbl_name].height > 0:
                q_child = query_tables[tbl_name]
                cast_exprs = [
                    pl.col(c).cast(ctx_child.schema[c], strict=False)
                    for c in q_child.columns
                    if c in ctx_child.schema
                ]
                if cast_exprs:
                    q_child = q_child.with_columns(cast_exprs)
                merged_tables[tbl_name] = pl.concat(
                    [ctx_child, q_child], how="diagonal_relaxed"
                )
            else:
                merged_tables[tbl_name] = ctx_child

        z_buf = io.BytesIO()
        with zipfile.ZipFile(z_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name_k, df_k in sorted(merged_tables.items()):
                p_buf = io.BytesIO()
                df_k.write_parquet(p_buf)
                zf.writestr(f"{name_k}.parquet", p_buf.getvalue())

        combined_zip_uri = store.upload_bytes(
            z_buf.getvalue(),
            f"runs/{run_tag}/combined_relicl_input.zip",
            content_type="application/zip",
        )
        params["target_table"] = t_tbl
        params["target_column"] = t_col
        resp = await registry.predict(
            service_id="svc-relational",
            input_uri=combined_zip_uri,
            hardware_bracket=hardware_bracket,
            parameters=params,
        )
        if resp.status == "completed" and resp.output_artifact_uri:
            out_df = pl.read_parquet(io.BytesIO(store.download_bytes(resp.output_artifact_uri)))
            if out_df.height > n_query:
                out_df = out_df.tail(n_query)
            s_buf = io.BytesIO()
            out_df.write_parquet(s_buf)
            sliced_uri = store.upload_bytes(
                s_buf.getvalue(),
                f"runs/{run_tag}/scored_new_relational_batch.parquet",
                content_type="application/octet-stream",
            )
            resp = resp.model_copy(update={"output_artifact_uri": sliced_uri})

    elif new_batch_uri.lower().endswith((".zip", ".tar", ".tgz")) and svc_id in BATCH_ARCHIVE_SERVICES:
        job = await create_batch_job_record(
            service_id=svc_id,
            target_domain=BATCH_ARCHIVE_SERVICES[svc_id],
            input_uri=new_batch_uri,
            job_name=f"@{pred['slug']} batch scoring",
            parameters=params,
        )
        resp = await execute_batch_job(
            job["job_id"],
            store=store,
            registry=registry,
            hardware_bracket=hardware_bracket,
            max_concurrency=4,
            prefer_ray=True,
        )
    else:
        resp = await registry.predict(
            service_id=svc_id,
            input_uri=new_batch_uri,
            hardware_bracket=hardware_bracket,
            parameters=params,
        )

    if resp.status == "completed":
        conn = await _pg()
        try:
            await conn.execute(
                """
                UPDATE saved_predictors
                SET total_batches_scored = total_batches_scored + 1,
                    last_scored_output_uri = $2,
                    last_scored_canvas_uri = $3,
                    last_scored_at = NOW(),
                    updated_at = NOW()
                WHERE predictor_id = $1
                """,
                pred["predictor_id"],
                resp.output_artifact_uri,
                resp.canvas_payload_uri,
            )
        finally:
            await conn.close()

    refreshed = await get_saved_predictor(pred["predictor_id"])
    return (refreshed or pred), resp


def build_unlabeled_15account_fintech_batch_zip(seed: int = 909) -> bytes:
    """
    Generates a brand-new 15-account multi-table FinTech `.zip` batch (`ACC_9000..ACC_9014`)
    with NO `account_default` column at all (100% unlabeled production arrivals!) + their
    `orders.csv`, `order_disputes.csv`, and `support_tickets.csv` rows to test Saved In-Context Predictors.
    """
    repo_root = Path(__file__).resolve().parents[4]
    rel_dir = str(repo_root / "services" / "svc-relational")
    import sys

    if rel_dir not in sys.path:
        sys.path.insert(0, rel_dir)
    from relational_fixtures import build_fintech_relational_zip

    import inspect as _ins
    _sig = _ins.signature(build_fintech_relational_zip).parameters
    raw_sample = build_fintech_relational_zip(**({k: v for k, v in {'seed': seed}.items() if k in _sig}))
    tables = _extract_relational_tables_from_bytes(raw_sample, "sample.zip")

    acc = tables["accounts"].filter(pl.col("account_default").is_null()).drop("account_default").head(15)
    # Re-ID accounts to ACC_9000..ACC_9014 so they are 100% unseen new merchant applications
    old_ids = acc["account_id"].to_list()
    id_map = {old_id: f"ACC_{9000 + i}" for i, old_id in enumerate(old_ids)}

    acc_new = acc.with_columns(
        pl.Series("account_id", [id_map[x] for x in acc["account_id"].to_list()])
    )
    ord_sub = tables["orders"].filter(pl.col("account_id").is_in(old_ids))
    old_order_ids = ord_sub["order_id"].to_list()
    orders_new = ord_sub.with_columns(
        pl.Series("account_id", [id_map[x] for x in ord_sub["account_id"].to_list()]),
        (pl.lit("NEW_") + pl.col("order_id").cast(pl.String)).alias("order_id"),
    )
    disputes_new = (
        tables["order_disputes"]
        .filter(pl.col("order_id").is_in(old_order_ids))
        .with_columns(
            (pl.lit("NEW_") + pl.col("order_id").cast(pl.String)).alias("order_id"),
            (pl.lit("NEW_") + pl.col("dispute_id").cast(pl.String)).alias("dispute_id"),
        )
    )
    tkt_sub = tables["support_tickets"].filter(pl.col("account_id").is_in(old_ids))
    tickets_new = tkt_sub.with_columns(
        pl.Series("account_id", [id_map[x] for x in tkt_sub["account_id"].to_list()]),
        (pl.lit("NEW_") + pl.col("ticket_id").cast(pl.String)).alias("ticket_id"),
    )

    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for t_name, df_t in [
            ("accounts.csv", acc_new),
            ("orders.csv", orders_new),
            ("order_disputes.csv", disputes_new),
            ("support_tickets.csv", tickets_new),
        ]:
            c_buf = io.StringIO()
            df_t.write_csv(c_buf)
            zf.writestr(t_name, c_buf.getvalue().encode("utf-8"))
    return out_buf.getvalue()
