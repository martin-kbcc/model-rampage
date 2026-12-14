from __future__ import annotations

from datetime import date, datetime
import hashlib
import io
import json
import math
import re
import secrets
import tempfile
import time
from typing import Any
import uuid

import asyncpg
import duckdb
import polars as pl

from app.catalog import slugify_dataset_name
from app.concierge.tools import ServiceRegistryClient
from app.db import _normalize_dsn
from app.mlops.batch_engine import create_batch_job_record, execute_batch_job
from app.mlops.drift_shield import ensure_drift_tables, log_and_evaluate_drift
from app.mlops.predictors import (
    BATCH_ARCHIVE_SERVICES,
    create_saved_predictor,
    get_saved_predictor,
    list_saved_predictors,
    score_batch_with_saved_predictor,
)
from rampage_contracts import ArtifactStore

_PIPELINES_DDL_READY = False

PIPELINES_DDL = """
CREATE TABLE IF NOT EXISTS pipelines (
    pipeline_id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    schedule_label TEXT NOT NULL DEFAULT 'On-Demand / API Trigger',
    default_input_uri TEXT,
    steps_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    total_runs INT NOT NULL DEFAULT 0,
    last_run_status TEXT,
    last_output_uri TEXT,
    last_canvas_uri TEXT,
    last_drift_status TEXT,
    last_run_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    pipeline_id TEXT NOT NULL REFERENCES pipelines(pipeline_id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    trigger_source TEXT NOT NULL DEFAULT 'manual',
    input_uri TEXT NOT NULL,
    final_output_uri TEXT,
    final_canvas_uri TEXT,
    step_results_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    drift_report_json JSONB,
    total_execution_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS api_deployments (
    deployment_id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    target_slug TEXT NOT NULL,
    api_key_prefix TEXT NOT NULL,
    api_key_sha256 TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    total_requests INT NOT NULL DEFAULT 0,
    error_count INT NOT NULL DEFAULT 0,
    drift_alert_count INT NOT NULL DEFAULT 0,
    avg_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    last_drift_status TEXT,
    last_called_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_created ON pipeline_runs(created_at DESC);
"""

_FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSTALL|LOAD|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CREATE|DROP|ALTER|INSERT|UPDATE|DELETE|TRUNCATE|CALL|read_csv|read_parquet|read_json|httpfs)\b",
    flags=re.IGNORECASE,
)


async def _pg() -> asyncpg.Connection:
    return await asyncpg.connect(_normalize_dsn())


async def ensure_pipelines_tables() -> None:
    global _PIPELINES_DDL_READY
    await ensure_drift_tables()
    if _PIPELINES_DDL_READY:
        return
    conn = await _pg()
    try:
        await conn.execute(PIPELINES_DDL)
        _PIPELINES_DDL_READY = True
    finally:
        await conn.close()


def _jload(val: Any, fallback: Any) -> Any:
    if val is None:
        return fallback
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return fallback
    return fallback


def json_safe_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean_rows: list[dict[str, Any]] = []
    for r in rows:
        item: dict[str, Any] = {}
        for k, v in r.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                item[k] = None
            elif isinstance(v, (datetime, date)):
                item[k] = v.isoformat()
            elif isinstance(v, bytes):
                item[k] = f"<{len(v)} bytes>"
            else:
                item[k] = v
        clean_rows.append(item)
    return clean_rows


def _row_to_pipeline(row: asyncpg.Record) -> dict[str, Any]:
    return {
        "pipeline_id": row["pipeline_id"],
        "slug": row["slug"],
        "display_name": row["display_name"],
        "description": row["description"] or "",
        "schedule_label": row["schedule_label"] or "On-Demand / API Trigger",
        "default_input_uri": row["default_input_uri"],
        "steps": _jload(row["steps_json"], []),
        "total_runs": int(row["total_runs"] or 0),
        "last_run_status": row["last_run_status"],
        "last_output_uri": row["last_output_uri"],
        "last_canvas_uri": row["last_canvas_uri"],
        "last_drift_status": row["last_drift_status"],
        "last_run_at": row["last_run_at"].isoformat() if row["last_run_at"] else None,
        "created_at": row["created_at"].isoformat() if row["created_at"] else "",
        "updated_at": row["updated_at"].isoformat() if row["updated_at"] else "",
    }


def _row_to_deployment(row: asyncpg.Record) -> dict[str, Any]:
    return {
        "deployment_id": row["deployment_id"],
        "slug": row["slug"],
        "display_name": row["display_name"],
        "endpoint_path": f"/v1/serve/{row['slug']}",
        "target_type": row["target_type"],
        "target_id": row["target_id"],
        "target_slug": row["target_slug"],
        "api_key_prefix": row["api_key_prefix"],
        "is_active": bool(row["is_active"]),
        "total_requests": int(row["total_requests"] or 0),
        "error_count": int(row["error_count"] or 0),
        "drift_alert_count": int(row["drift_alert_count"] or 0),
        "avg_latency_ms": round(float(row["avg_latency_ms"] or 0.0), 2),
        "last_drift_status": row["last_drift_status"],
        "last_called_at": row["last_called_at"].isoformat() if row["last_called_at"] else None,
        "created_at": row["created_at"].isoformat() if row["created_at"] else "",
    }


def _run_readonly_sql_transform(store: ArtifactStore, input_uri: str, sql_query: str) -> pl.DataFrame:
    clean_sql = (sql_query or "").strip().rstrip(";").strip()
    if not clean_sql.lower().startswith(("select", "with")):
        raise ValueError("Pipeline SQL step only allows read-only SELECT or WITH queries.")
    if ";" in clean_sql or _FORBIDDEN_SQL_PATTERN.search(clean_sql):
        raise ValueError("Pipeline SQL query contains forbidden DDL/IO statements.")

    raw = store.download_bytes(input_uri)
    low = input_uri.split("?", 1)[0].lower()
    if low.endswith(".parquet"):
        df_in = pl.read_parquet(io.BytesIO(raw))
    elif low.endswith(".csv"):
        df_in = pl.read_csv(io.BytesIO(raw), infer_schema_length=5000, try_parse_dates=True)
    else:
        raise ValueError(f"SQL step expects a CSV or Parquet table from the previous step, got '{input_uri}'.")

    with tempfile.NamedTemporaryFile(suffix=".parquet") as tmp_pq:
        df_in.write_parquet(tmp_pq.name)
        tmp_pq.flush()
        escaped_path = tmp_pq.name.replace("'", "''")
        con = duckdb.connect(":memory:")
        try:
            con.execute(f"CREATE TEMP TABLE dataset AS SELECT * FROM read_parquet('{escaped_path}')")
            con.execute("CREATE TEMP VIEW predictions AS SELECT * FROM dataset")
            con.execute("CREATE TEMP VIEW step_input AS SELECT * FROM dataset")
            con.execute("SET enable_external_access = false")
            cur = con.execute(clean_sql)
            cols = [str(desc[0]) for desc in (cur.description or [])]
            rows = cur.fetchall()
            return pl.DataFrame(rows, schema=cols, orient="row")
        finally:
            con.close()


async def _unique_slug(conn: asyncpg.Connection, table: str, base: str) -> str:
    cand = slugify_dataset_name(base)
    idx = 1
    while True:
        exists = await conn.fetchval(f"SELECT 1 FROM {table} WHERE slug = $1", cand)
        if not exists:
            return cand
        idx += 1
        cand = f"{slugify_dataset_name(base)}_{idx}"


async def create_pipeline(
    *,
    display_name: str,
    steps: list[dict[str, Any]],
    slug: str | None = None,
    description: str = "",
    schedule_label: str = "On-Demand / API Trigger",
    default_input_uri: str | None = None,
) -> dict[str, Any]:
    await ensure_pipelines_tables()
    if not steps:
        raise ValueError("Automation workflow requires at least 1 step.")

    pipeline_id = f"pip_{uuid.uuid4().hex[:10]}"
    conn = await _pg()
    try:
        final_slug = await _unique_slug(conn, "pipelines", slug or display_name)
        await conn.execute(
            """
            INSERT INTO pipelines (
                pipeline_id, slug, display_name, description,
                schedule_label, default_input_uri, steps_json
            ) VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
            """,
            pipeline_id,
            final_slug,
            display_name.strip() or final_slug,
            description.strip(),
            schedule_label.strip() or "On-Demand / API Trigger",
            default_input_uri,
            json.dumps(steps),
        )
        row = await conn.fetchrow("SELECT * FROM pipelines WHERE pipeline_id = $1", pipeline_id)
        assert row is not None
        return _row_to_pipeline(row)
    finally:
        await conn.close()


async def list_pipelines() -> list[dict[str, Any]]:
    await ensure_pipelines_tables()
    conn = await _pg()
    try:
        rows = await conn.fetch("SELECT * FROM pipelines ORDER BY updated_at DESC")
        return [_row_to_pipeline(r) for r in rows]
    finally:
        await conn.close()


async def get_pipeline(pipeline_id_or_slug: str) -> dict[str, Any] | None:
    await ensure_pipelines_tables()
    clean = pipeline_id_or_slug.lstrip("@")
    conn = await _pg()
    try:
        row = await conn.fetchrow(
            "SELECT * FROM pipelines WHERE pipeline_id = $1 OR slug = $1",
            clean,
        )
        return _row_to_pipeline(row) if row else None
    finally:
        await conn.close()


async def delete_pipeline(pipeline_id: str) -> dict[str, Any]:
    await ensure_pipelines_tables()
    conn = await _pg()
    try:
        await conn.execute("DELETE FROM api_deployments WHERE target_type = 'pipeline' AND target_id = $1", pipeline_id)
        await conn.execute("DELETE FROM pipelines WHERE pipeline_id = $1", pipeline_id)
    finally:
        await conn.close()
    return {"deleted_pipeline_id": pipeline_id}


async def list_pipeline_runs(limit: int = 25) -> list[dict[str, Any]]:
    await ensure_pipelines_tables()
    conn = await _pg()
    try:
        rows = await conn.fetch("SELECT * FROM pipeline_runs ORDER BY created_at DESC LIMIT $1", limit)
        return [
            {
                "run_id": r["run_id"],
                "pipeline_id": r["pipeline_id"],
                "status": r["status"],
                "trigger_source": r["trigger_source"],
                "input_uri": r["input_uri"],
                "final_output_uri": r["final_output_uri"],
                "final_canvas_uri": r["final_canvas_uri"],
                "step_results": _jload(r["step_results_json"], []),
                "drift_report": _jload(r["drift_report_json"], None),
                "total_execution_ms": float(r["total_execution_ms"] or 0.0),
                "error_message": r["error_message"],
                "created_at": r["created_at"].isoformat() if r["created_at"] else "",
            }
            for r in rows
        ]
    finally:
        await conn.close()


async def execute_pipeline(
    pipeline_id_or_slug: str,
    *,
    input_uri: str | None,
    store: ArtifactStore,
    registry: ServiceRegistryClient,
    trigger_source: str = "manual",
    hardware_bracket: str = "gpu_pro_24gb",
) -> dict[str, Any]:
    """
    Executes a multi-step Automation workflow sequentially:
      - `specialist`: Calls any of the 12 foundation microservices (or NVMe batch engine for `.zip` archives)
      - `saved_predictor`: Runs frozen In-Context / Zero-Shot predictor + automatic PSI Data Drift Shield
      - `sql_transform`: Applies read-only DuckDB SQL transform/filter over the upstream Parquet/CSV output
      - `drift_check`: Explicitly audits incoming batch against a baseline dataset URI
    """
    pip = await get_pipeline(pipeline_id_or_slug)
    if not pip:
        raise KeyError(f"Automation '{pipeline_id_or_slug}' not found.")

    resolved_input = input_uri or pip.get("default_input_uri")
    if not resolved_input:
        raise ValueError(f"Automation '@{pip['slug']}' requires an input file or default dataset.")

    run_id = f"prun_{uuid.uuid4().hex[:10]}"
    t0 = time.perf_counter()
    current_uri = resolved_input
    latest_canvas_uri: str | None = None
    latest_drift_report: dict[str, Any] | None = None
    step_results: list[dict[str, Any]] = []

    conn = await _pg()
    try:
        await conn.execute(
            """
            INSERT INTO pipeline_runs (run_id, pipeline_id, status, trigger_source, input_uri)
            VALUES ($1, $2, 'running', $3, $4)
            """,
            run_id,
            pip["pipeline_id"],
            trigger_source,
            resolved_input,
        )

        for idx, step in enumerate(pip["steps"], start=1):
            st_t0 = time.perf_counter()
            step_type = str(step.get("step_type") or "specialist")
            step_name = str(step.get("name") or f"Step {idx} ({step_type})")

            if step_type == "specialist":
                svc_id = str(step.get("service_id") or "")
                params = dict(step.get("parameters") or {})
                if current_uri.lower().endswith((".zip", ".tar", ".tgz")) and svc_id in BATCH_ARCHIVE_SERVICES:
                    job = await create_batch_job_record(
                        service_id=svc_id,
                        target_domain=BATCH_ARCHIVE_SERVICES[svc_id],
                        input_uri=current_uri,
                        job_name=f"{pip['display_name']} · {step_name}",
                        parameters=params,
                    )
                    resp = await execute_batch_job(
                        job["job_id"],
                        store=store,
                        registry=registry,
                        hardware_bracket=hardware_bracket,
                    )
                else:
                    resp = await registry.predict(
                        service_id=svc_id,
                        input_uri=current_uri,
                        hardware_bracket=hardware_bracket,
                        parameters=params,
                    )
                if resp.status != "completed":
                    raise RuntimeError(f"{step_name} ({svc_id}) failed: {resp.error_message}")
                if resp.output_artifact_uri:
                    current_uri = resp.output_artifact_uri
                if resp.canvas_payload_uri:
                    latest_canvas_uri = resp.canvas_payload_uri
                step_results.append(
                    {
                        "step_num": idx,
                        "name": step_name,
                        "step_type": step_type,
                        "engine": svc_id,
                        "status": "completed",
                        "execution_ms": round((time.perf_counter() - st_t0) * 1000.0, 2),
                        "output_uri": current_uri,
                    }
                )

            elif step_type == "saved_predictor":
                pred_ref = str(step.get("predictor_slug") or step.get("predictor_id") or "")
                pred_meta = await get_saved_predictor(pred_ref)
                if not pred_meta:
                    raise KeyError(f"Saved predictor '{pred_ref}' referenced in {step_name} was not found.")

                if pred_meta.get("frozen_context_uri"):
                    drift_rep = await log_and_evaluate_drift(
                        store,
                        baseline_uri=pred_meta["frozen_context_uri"],
                        incoming_uri=current_uri,
                        source_type="pipeline",
                        source_slug=pip["slug"],
                        exclude_columns={pred_meta.get("target_column") or ""},
                    )
                    if drift_rep:
                        latest_drift_report = drift_rep

                _, resp = await score_batch_with_saved_predictor(
                    pred_meta["predictor_id"],
                    new_batch_uri=current_uri,
                    store=store,
                    registry=registry,
                    hardware_bracket=hardware_bracket,
                )
                if resp.status != "completed":
                    raise RuntimeError(f"{step_name} (@{pred_meta['slug']}) failed: {resp.error_message}")
                if resp.output_artifact_uri:
                    current_uri = resp.output_artifact_uri
                if resp.canvas_payload_uri:
                    latest_canvas_uri = resp.canvas_payload_uri
                step_results.append(
                    {
                        "step_num": idx,
                        "name": step_name,
                        "step_type": step_type,
                        "engine": f"@{pred_meta['slug']}",
                        "status": "completed",
                        "execution_ms": round((time.perf_counter() - st_t0) * 1000.0, 2),
                        "output_uri": current_uri,
                    }
                )

            elif step_type == "sql_transform":
                sql_q = str(step.get("sql_query") or "SELECT * FROM dataset")
                out_df = _run_readonly_sql_transform(store, current_uri, sql_q)
                p_buf = io.BytesIO()
                out_df.write_parquet(p_buf)
                sql_uri = store.upload_bytes(
                    p_buf.getvalue(),
                    f"pipelines/{pip['slug']}/{run_id}/step_{idx}_sql.parquet",
                    content_type="application/octet-stream",
                )
                current_uri = sql_uri
                step_results.append(
                    {
                        "step_num": idx,
                        "name": step_name,
                        "step_type": step_type,
                        "engine": "duckdb-sql",
                        "status": "completed",
                        "rows_out": out_df.height,
                        "execution_ms": round((time.perf_counter() - st_t0) * 1000.0, 2),
                        "output_uri": current_uri,
                    }
                )

            elif step_type == "drift_check":
                base_uri = str(step.get("baseline_uri") or pip.get("default_input_uri") or "")
                drift_rep = await log_and_evaluate_drift(
                    store,
                    baseline_uri=base_uri,
                    incoming_uri=current_uri,
                    source_type="pipeline",
                    source_slug=pip["slug"],
                )
                if drift_rep:
                    latest_drift_report = drift_rep
                step_results.append(
                    {
                        "step_num": idx,
                        "name": step_name,
                        "step_type": step_type,
                        "engine": "drift-shield",
                        "status": "completed",
                        "drift_status": drift_rep["status"] if drift_rep else "skipped",
                        "execution_ms": round((time.perf_counter() - st_t0) * 1000.0, 2),
                        "output_uri": current_uri,
                    }
                )
            else:
                raise ValueError(f"Unsupported automation step_type '{step_type}'.")

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        drift_st = latest_drift_report["status"] if latest_drift_report else "healthy"

        await conn.execute(
            """
            UPDATE pipeline_runs
            SET status = 'completed',
                final_output_uri = $2,
                final_canvas_uri = $3,
                step_results_json = $4::jsonb,
                drift_report_json = $5::jsonb,
                total_execution_ms = $6
            WHERE run_id = $1
            """,
            run_id,
            current_uri,
            latest_canvas_uri,
            json.dumps(step_results),
            json.dumps(latest_drift_report) if latest_drift_report else None,
            total_ms,
        )
        await conn.execute(
            """
            UPDATE pipelines
            SET total_runs = total_runs + 1,
                last_run_status = 'completed',
                last_output_uri = $2,
                last_canvas_uri = $3,
                last_drift_status = $4,
                last_run_at = NOW(),
                updated_at = NOW()
            WHERE pipeline_id = $1
            """,
            pip["pipeline_id"],
            current_uri,
            latest_canvas_uri,
            drift_st,
        )
        return {
            "run_id": run_id,
            "pipeline_id": pip["pipeline_id"],
            "pipeline_slug": pip["slug"],
            "status": "completed",
            "input_uri": resolved_input,
            "final_output_uri": current_uri,
            "final_canvas_uri": latest_canvas_uri,
            "step_results": step_results,
            "drift_report": latest_drift_report,
            "total_execution_ms": total_ms,
        }
    except Exception as exc:
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        err_str = f"{type(exc).__name__}: {exc}"
        await conn.execute(
            """
            UPDATE pipeline_runs
            SET status = 'failed',
                step_results_json = $2::jsonb,
                total_execution_ms = $3,
                error_message = $4
            WHERE run_id = $1
            """,
            run_id,
            json.dumps(step_results),
            total_ms,
            err_str,
        )
        await conn.execute(
            """
            UPDATE pipelines
            SET total_runs = total_runs + 1,
                last_run_status = 'failed',
                last_run_at = NOW(),
                updated_at = NOW()
            WHERE pipeline_id = $1
            """,
            pip["pipeline_id"],
        )
        return {
            "run_id": run_id,
            "pipeline_id": pip["pipeline_id"],
            "pipeline_slug": pip["slug"],
            "status": "failed",
            "input_uri": resolved_input,
            "final_output_uri": None,
            "final_canvas_uri": latest_canvas_uri,
            "step_results": step_results,
            "drift_report": latest_drift_report,
            "total_execution_ms": total_ms,
            "error_message": err_str,
        }
    finally:
        await conn.close()


# --- 1-Click Live REST API Deployments (/v1/serve/{slug}) ---

def _generate_live_api_key() -> tuple[str, str, str]:
    raw_key = f"rk_live_{secrets.token_urlsafe(24)}"
    prefix = f"{raw_key[:14]}..."
    sha = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    return raw_key, prefix, sha


async def create_api_deployment(
    *,
    target_type: str,
    target_id_or_slug: str,
    display_name: str | None = None,
    slug: str | None = None,
) -> dict[str, Any]:
    await ensure_pipelines_tables()
    if target_type == "predictor":
        tgt = await get_saved_predictor(target_id_or_slug)
        if not tgt:
            raise KeyError(f"Saved predictor '{target_id_or_slug}' not found.")
        t_id, t_slug, default_name = tgt["predictor_id"], tgt["slug"], f"{tgt['display_name']} Live API"
    elif target_type == "pipeline":
        tgt = await get_pipeline(target_id_or_slug)
        if not tgt:
            raise KeyError(f"Automation '{target_id_or_slug}' not found.")
        t_id, t_slug, default_name = tgt["pipeline_id"], tgt["slug"], f"{tgt['display_name']} Live API"
    else:
        raise ValueError("target_type must be 'predictor' or 'pipeline'.")

    raw_key, key_pref, key_sha = _generate_live_api_key()
    dep_id = f"dep_{uuid.uuid4().hex[:10]}"

    conn = await _pg()
    try:
        final_slug = await _unique_slug(conn, "api_deployments", slug or t_slug)
        await conn.execute(
            """
            INSERT INTO api_deployments (
                deployment_id, slug, display_name, target_type, target_id,
                target_slug, api_key_prefix, api_key_sha256
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            """,
            dep_id,
            final_slug,
            (display_name or default_name).strip(),
            target_type,
            t_id,
            t_slug,
            key_pref,
            key_sha,
        )
        row = await conn.fetchrow("SELECT * FROM api_deployments WHERE deployment_id = $1", dep_id)
        assert row is not None
        out = _row_to_deployment(row)
        out["api_key"] = raw_key  # Returned once on creation!
        return out
    finally:
        await conn.close()


async def rotate_api_deployment_key(deployment_id: str) -> dict[str, Any]:
    await ensure_pipelines_tables()
    raw_key, key_pref, key_sha = _generate_live_api_key()
    conn = await _pg()
    try:
        row = await conn.fetchrow(
            """
            UPDATE api_deployments
            SET api_key_prefix = $2, api_key_sha256 = $3, is_active = TRUE
            WHERE deployment_id = $1
            RETURNING *
            """,
            deployment_id,
            key_pref,
            key_sha,
        )
        if not row:
            raise KeyError(f"Deployment '{deployment_id}' not found.")
        out = _row_to_deployment(row)
        out["api_key"] = raw_key
        return out
    finally:
        await conn.close()


async def list_api_deployments() -> list[dict[str, Any]]:
    await ensure_pipelines_tables()
    conn = await _pg()
    try:
        rows = await conn.fetch("SELECT * FROM api_deployments ORDER BY created_at DESC")
        return [_row_to_deployment(r) for r in rows]
    finally:
        await conn.close()


async def delete_api_deployment(deployment_id: str) -> dict[str, Any]:
    await ensure_pipelines_tables()
    conn = await _pg()
    try:
        await conn.execute("DELETE FROM api_deployments WHERE deployment_id = $1", deployment_id)
    finally:
        await conn.close()
    return {"deleted_deployment_id": deployment_id}


async def authenticate_and_invoke_deployment(
    slug: str,
    *,
    supplied_api_key: str | None,
    input_uri: str,
    store: ArtifactStore,
    registry: ServiceRegistryClient,
) -> dict[str, Any]:
    """Authenticates `rk_live_...` in constant time, runs the target Predictor or Pipeline + Drift Shield, and returns structured output."""
    await ensure_pipelines_tables()
    conn = await _pg()
    try:
        dep_row = await conn.fetchrow("SELECT * FROM api_deployments WHERE slug = $1", slug)
    finally:
        await conn.close()

    if not dep_row or not dep_row["is_active"]:
        raise PermissionError("API endpoint not found or disabled.")
    if not supplied_api_key:
        raise PermissionError("Missing API key. Supply header 'X-Rampage-Key: rk_live_...'.")

    cand_sha = hashlib.sha256(supplied_api_key.strip().encode("utf-8")).hexdigest()
    if not secrets.compare_digest(cand_sha, str(dep_row["api_key_sha256"])):
        raise PermissionError("Invalid API key for this endpoint.")

    t0 = time.perf_counter()
    output_uri: str | None = None
    drift_report: dict[str, Any] | None = None
    err_msg: str | None = None

    try:
        if dep_row["target_type"] == "predictor":
            pred_meta = await get_saved_predictor(dep_row["target_id"])
            if not pred_meta:
                raise KeyError(f"Target predictor '{dep_row['target_slug']}' no longer exists.")

            if pred_meta.get("frozen_context_uri"):
                drift_report = await log_and_evaluate_drift(
                    store,
                    baseline_uri=pred_meta["frozen_context_uri"],
                    incoming_uri=input_uri,
                    source_type="api_serve",
                    source_slug=slug,
                    exclude_columns={pred_meta.get("target_column") or ""},
                )

            _, resp = await score_batch_with_saved_predictor(
                pred_meta["predictor_id"],
                new_batch_uri=input_uri,
                store=store,
                registry=registry,
            )
            if resp.status != "completed":
                raise RuntimeError(resp.error_message or "Predictor invocation failed.")
            output_uri = resp.output_artifact_uri
        else:
            run_res = await execute_pipeline(
                dep_row["target_id"],
                input_uri=input_uri,
                store=store,
                registry=registry,
                trigger_source="api_serve",
            )
            if run_res["status"] != "completed":
                raise RuntimeError(run_res.get("error_message") or "Automation execution failed.")
            output_uri = run_res["final_output_uri"]
            drift_report = run_res.get("drift_report")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rows_out: list[dict[str, Any]] = []
        csv_text: str | None = None
        total_rows = 0

        if output_uri and output_uri.lower().endswith((".parquet", ".csv")):
            raw_out = store.download_bytes(output_uri)
            df_out = (
                pl.read_parquet(io.BytesIO(raw_out))
                if output_uri.lower().endswith(".parquet")
                else pl.read_csv(io.BytesIO(raw_out))
            )
            total_rows = df_out.height
            rows_out = json_safe_records(df_out.head(500).to_dicts())
            c_buf = io.StringIO()
            df_out.write_csv(c_buf)
            csv_text = c_buf.getvalue()

        is_drift_alert = bool(drift_report and drift_report["status"] == "drift_detected")
        d_status = drift_report["status"] if drift_report else "healthy"

        conn2 = await _pg()
        try:
            prev_n = int(dep_row["total_requests"] or 0)
            prev_lat = float(dep_row["avg_latency_ms"] or 0.0)
            new_avg = ((prev_lat * prev_n) + elapsed_ms) / float(prev_n + 1)
            await conn2.execute(
                """
                UPDATE api_deployments
                SET total_requests = total_requests + 1,
                    drift_alert_count = drift_alert_count + $2,
                    avg_latency_ms = $3,
                    last_drift_status = $4,
                    last_called_at = NOW()
                WHERE deployment_id = $1
                """,
                dep_row["deployment_id"],
                1 if is_drift_alert else 0,
                new_avg,
                d_status,
            )
        finally:
            await conn2.close()

        return {
            "endpoint": slug,
            "target_type": dep_row["target_type"],
            "target_slug": dep_row["target_slug"],
            "status": "completed",
            "execution_time_ms": elapsed_ms,
            "rows_count": total_rows,
            "output_artifact_uri": output_uri,
            "drift_report": drift_report,
            "rows": rows_out,
            "_csv_text": csv_text,
        }
    except Exception as exc:
        err_msg = str(exc)
        conn_err = await _pg()
        try:
            await conn_err.execute(
                "UPDATE api_deployments SET total_requests = total_requests + 1, error_count = error_count + 1, last_called_at = NOW() WHERE deployment_id = $1",
                dep_row["deployment_id"],
            )
        finally:
            await conn_err.close()
        raise RuntimeError(err_msg)


async def seed_demo_automations(store: ArtifactStore) -> list[dict[str, Any]]:
    """Seeds 2 practical multi-step Commercial Automations ready to run in 1 click."""
    await ensure_pipelines_tables()
    store.ensure_bucket()
    existing = {p["slug"] for p in await list_pipelines()}

    # 1. Optimal Budget Replenishment -> Supplier Purchase Order Filter (HiGHS MILP + DuckDB SQL)
    if "smart_inventory_order_flow" not in existing:
        from app.routers.uploads import _fetch_or_build_sample_optimization_csv

        opt_csv = _fetch_or_build_sample_optimization_csv()
        opt_uri = store.upload_bytes(
            opt_csv,
            "pipelines/_seeds/sku_replenishment_seed.csv",
            content_type="text/csv",
        )
        await create_pipeline(
            display_name="Optimal Purchasing Plan -> Active Supplier Order Sheet",
            slug="smart_inventory_order_flow",
            description="Step 1 computes exact whole-unit order quantities under a $45,000 budget & 82 m³ warehouse cap. Step 2 filters out skipped items and ranks funded SKUs by dollar spend for immediate supplier ordering.",
            schedule_label="Weekly · Monday 07:00 AM",
            default_input_uri=opt_uri,
            steps=[
                {
                    "step_type": "specialist",
                    "name": "Compute Optimal Order Quantities ($45k Budget)",
                    "service_id": "svc-optimizer",
                    "parameters": {"total_budget": 45000.0, "secondary_limit": 82.0},
                },
                {
                    "step_type": "sql_transform",
                    "name": "Filter Funded SKUs & Rank Purchase Order",
                    "sql_query": (
                        "SELECT item_id, label, category, recommended_units, unit_cost, "
                        "allocated_cost, expected_net_benefit, allocation_status "
                        "FROM dataset WHERE recommended_units > 0 ORDER BY allocated_cost DESC"
                    ),
                },
            ],
        )

    # 2. Frozen Customer Churn Predictor (+ Drift Shield) -> High-Risk Retention Call List
    if "customer_retention_alert_flow" not in existing:
        preds = {p["slug"]: p for p in await list_saved_predictors()}
        if "b2b_retention_icp" not in preds:
            hist_rows = ["account_id,monthly_spend_usd,support_tickets_90d,late_invoices,churned"]
            for i in range(40):
                risk = 1 if (i % 3 == 0) else 0
                spend = 850 + (i * 35) + (120 if risk == 0 else -140)
                tkts = (6 + (i % 4)) if risk else (i % 3)
                late = (2 + (i % 3)) if risk else 0
                hist_rows.append(f"HIST_{100+i},{spend},{tkts},{late},{risk}")
            hist_uri = store.upload_bytes(
                ("\n".join(hist_rows) + "\n").encode("utf-8"),
                "predictors/_sources/b2b_retention_history.csv",
                content_type="text/csv",
            )
            await create_saved_predictor(
                store,
                display_name="B2B Subscription Retention Predictor",
                slug="b2b_retention_icp",
                service_id="svc-tabular",
                source_dataset_uri=hist_uri,
                target_column="churned",
                validation_metric_name="ROC-AUC",
                validation_metric_value=0.952,
                description="40 labeled B2B accounts frozen as in-context baseline with automatic Data Drift Shield.",
            )

        batch_rows = ["account_id,monthly_spend_usd,support_tickets_90d,late_invoices"]
        for j in range(12):
            hi = j % 2 == 0
            batch_rows.append(
                f"NEW_ACC_{500+j},{920 + j*45},{7 if hi else 1},{3 if hi else 0}"
            )
        new_batch_uri = store.upload_bytes(
            ("\n".join(batch_rows) + "\n").encode("utf-8"),
            "pipelines/_seeds/monday_new_accounts.csv",
            content_type="text/csv",
        )
        await create_pipeline(
            display_name="Weekly Customer Churn Scoring + Drift Shield -> Retention Call List",
            slug="customer_retention_alert_flow",
            description="Step 1 checks incoming customer records for data shift and scores churn risk via @b2b_retention_icp. Step 2 outputs a clean priority call sheet.",
            schedule_label="Weekly · Friday 08:00 AM",
            default_input_uri=new_batch_uri,
            steps=[
                {
                    "step_type": "saved_predictor",
                    "name": "Check Data Health & Score Churn Risk (@b2b_retention_icp)",
                    "predictor_slug": "b2b_retention_icp",
                },
                {
                    "step_type": "sql_transform",
                    "name": "Format Priority Account Manager Call List",
                    "sql_query": "SELECT * FROM dataset LIMIT 50",
                },
            ],
        )

    return await list_pipelines()
