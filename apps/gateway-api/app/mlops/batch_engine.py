from __future__ import annotations

import asyncio
import io
import json
import os
import time
from typing import Any
import uuid

import asyncpg
import httpx
import polars as pl

from app.concierge.tools import ServiceRegistryClient
from app.db import _normalize_dsn
from app.mlops.nvme_stager import (
    BATCH_ITEM_EXTENSIONS_BY_DOMAIN,
    StagedBatchItem,
    stage_batch_dataset,
)
from app.mlops.vram_manager import acquire_vram_lease, resolve_service_base_url
from rampage_contracts import (
    ArtifactStore,
    BatchInferenceSummary,
    PredictRequest,
    PredictResponse,
)

_BATCH_DDL_READY = False
_LIVE_EVENTS: dict[str, list[dict[str, Any]]] = {}
_CANCEL_FLAGS: set[str] = set()

BATCH_JOBS_DDL = """
CREATE TABLE IF NOT EXISTS batch_jobs (
    job_id TEXT PRIMARY KEY,
    job_name TEXT NOT NULL,
    service_id TEXT NOT NULL,
    target_domain TEXT NOT NULL,
    status TEXT NOT NULL,
    staging_mode TEXT NOT NULL DEFAULT 'auto',
    nvme_cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    nvme_staging_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    execution_engine TEXT NOT NULL DEFAULT 'ray_data',
    vram_evicted_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    input_uri TEXT NOT NULL,
    parameters_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    total_items INT NOT NULL DEFAULT 0,
    completed_items INT NOT NULL DEFAULT 0,
    failed_items INT NOT NULL DEFAULT 0,
    throughput_items_per_sec DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    output_parquet_uri TEXT,
    canvas_payload_uri TEXT,
    summary_json JSONB,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_batch_jobs_created_at ON batch_jobs(created_at DESC);
"""


async def _pg_conn() -> asyncpg.Connection:
    return await asyncpg.connect(_normalize_dsn())


async def ensure_batch_tables() -> None:
    global _BATCH_DDL_READY
    if _BATCH_DDL_READY:
        return
    conn = await _pg_conn()
    try:
        await conn.execute(BATCH_JOBS_DDL)
        _BATCH_DDL_READY = True
    finally:
        await conn.close()


def _decode_json(val: Any, fallback: Any) -> Any:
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


def _row_to_job(row: asyncpg.Record) -> dict[str, Any]:
    return {
        "job_id": row["job_id"],
        "job_name": row["job_name"],
        "service_id": row["service_id"],
        "target_domain": row["target_domain"],
        "status": row["status"],
        "staging_mode": row["staging_mode"],
        "nvme_cache_hit": bool(row["nvme_cache_hit"]),
        "nvme_staging_ms": float(row["nvme_staging_ms"] or 0.0),
        "execution_engine": row["execution_engine"],
        "vram_evicted_services": _decode_json(row["vram_evicted_json"], []),
        "input_uri": row["input_uri"],
        "parameters": _decode_json(row["parameters_json"], {}),
        "total_items": int(row["total_items"] or 0),
        "completed_items": int(row["completed_items"] or 0),
        "failed_items": int(row["failed_items"] or 0),
        "throughput_items_per_sec": float(row["throughput_items_per_sec"] or 0.0),
        "output_parquet_uri": row["output_parquet_uri"],
        "canvas_payload_uri": row["canvas_payload_uri"],
        "summary": _decode_json(row["summary_json"], None),
        "error_message": row["error_message"],
        "created_at": row["created_at"].isoformat() if row["created_at"] else "",
        "updated_at": row["updated_at"].isoformat() if row["updated_at"] else "",
    }


async def _publish_progress_redis(job_id: str, event: dict[str, Any]) -> None:
    _LIVE_EVENTS.setdefault(job_id, []).append(event)
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    try:
        import redis.asyncio as aioredis

        r = aioredis.from_url(redis_url, decode_responses=True)
        try:
            await r.hset(f"rampage:batch:state:{job_id}", mapping={k: json.dumps(v) if isinstance(v, (dict, list)) else str(v) for k, v in event.items()})
            await r.rpush(f"rampage:batch:events:{job_id}", json.dumps(event))
            await r.expire(f"rampage:batch:state:{job_id}", 86400)
            await r.expire(f"rampage:batch:events:{job_id}", 86400)
        finally:
            await r.aclose()
    except Exception:
        pass


def get_cached_job_events(job_id: str) -> list[dict[str, Any]]:
    return list(_LIVE_EVENTS.get(job_id, []))


def request_job_cancel(job_id: str) -> None:
    _CANCEL_FLAGS.add(job_id)


async def list_batch_jobs(limit: int = 50) -> list[dict[str, Any]]:
    await ensure_batch_tables()
    conn = await _pg_conn()
    try:
        rows = await conn.fetch("SELECT * FROM batch_jobs ORDER BY created_at DESC LIMIT $1", limit)
        return [_row_to_job(r) for r in rows]
    finally:
        await conn.close()


async def get_batch_job(job_id: str) -> dict[str, Any] | None:
    await ensure_batch_tables()
    conn = await _pg_conn()
    try:
        row = await conn.fetchrow("SELECT * FROM batch_jobs WHERE job_id = $1", job_id)
        return _row_to_job(row) if row else None
    finally:
        await conn.close()


def _flatten_item_prediction_to_row(
    item: StagedBatchItem,
    resp: dict[str, Any],
    target_domain: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extracts a typed Parquet row + a visual Contact-Sheet tile from a specialist PredictResponse."""
    status = str(resp.get("status") or "failed")
    exec_ms = float(resp.get("execution_time_ms") or 0.0)
    out_uri = resp.get("output_artifact_uri")
    cv_uri = resp.get("canvas_payload_uri")
    summary = resp.get("summary") or {}

    base_row: dict[str, Any] = {
        "item_idx": item.item_idx,
        "filename": item.filename,
        "status": status,
        "execution_time_ms": round(exec_ms, 2),
        "output_artifact_uri": str(out_uri or ""),
        "canvas_payload_uri": str(cv_uri or ""),
    }
    tile: dict[str, Any] = {
        "item_idx": item.item_idx,
        "filename": item.filename,
        "status": status,
        "execution_time_ms": round(exec_ms, 2),
        "canvas_payload_uri": cv_uri,
        "output_artifact_uri": out_uri,
    }

    if target_domain == "segmentation":
        cc = summary.get("class_counts") or {}
        top_cls = max(cc.items(), key=lambda kv: kv[1])[0] if cc else "none"
        top_cnt = int(cc.get(top_cls, 0)) if cc else 0
        tot_inst = int(summary.get("total_instances") or 0)
        cov_pct = float(summary.get("total_coverage_pct") or 0.0)
        img_uri = summary.get("overlay_png_uri") or summary.get("source_image_uri")
        src_uri = summary.get("source_image_uri") or img_uri
        base_row.update(
            {
                "total_instances": tot_inst,
                "total_coverage_pct": round(cov_pct, 3),
                "primary_class": top_cls,
                "primary_class_count": top_cnt,
                "class_counts_json": json.dumps(cc),
                "primary_score": float(tot_inst),
                "overlay_uri": str(img_uri or ""),
            }
        )
        tile.update(
            {
                "primary_metric_label": f"{tot_inst} objects",
                "secondary_metric_label": f"{cov_pct:.1f}% area",
                "primary_score": float(tot_inst),
                "flagged": tot_inst == 0,
                "badge_map": cc,
                "thumbnail_uri": img_uri,
                "source_uri": src_uri,
            }
        )
    elif target_domain == "vision":
        is_anom = bool(summary.get("is_anomalous"))
        a_score = float(summary.get("anomaly_score") or 0.0)
        cov_pct = float(summary.get("defect_coverage_pct") or 0.0)
        img_uri = summary.get("overlay_png_uri") or summary.get("heatmap_rgba_uri") or summary.get("source_image_uri")
        base_row.update(
            {
                "is_anomalous": is_anom,
                "anomaly_score": round(a_score, 4),
                "defect_coverage_pct": round(cov_pct, 3),
                "primary_score": round(a_score, 4),
                "overlay_uri": str(img_uri or ""),
            }
        )
        tile.update(
            {
                "primary_metric_label": f"Score {a_score:.3f}",
                "secondary_metric_label": "DEFECT" if is_anom else "NOMINAL",
                "primary_score": round(a_score, 4),
                "flagged": is_anom,
                "thumbnail_uri": img_uri,
                "source_uri": summary.get("source_image_uri") or img_uri,
            }
        )
    elif target_domain == "geometry_3d":
        d_min = float(summary.get("depth_min_m") or 0.0)
        d_med = float(summary.get("depth_median_m") or 0.0)
        d_max = float(summary.get("depth_max_m") or 0.0)
        fov_x = float(summary.get("fov_x_deg") or 0.0)
        img_uri = summary.get("depth_png_uri") or summary.get("source_image_uri")
        base_row.update(
            {
                "fov_x_deg": round(fov_x, 2),
                "depth_min_m": round(d_min, 3),
                "depth_median_m": round(d_med, 3),
                "depth_max_m": round(d_max, 3),
                "primary_score": round(d_max, 3),
                "overlay_uri": str(img_uri or ""),
            }
        )
        tile.update(
            {
                "primary_metric_label": f"{d_min:.1f}m–{d_max:.1f}m",
                "secondary_metric_label": f"FoV {fov_x:.1f}°",
                "primary_score": round(d_max, 3),
                "flagged": False,
                "thumbnail_uri": img_uri,
                "source_uri": summary.get("source_image_uri") or img_uri,
            }
        )
    elif target_domain == "video":
        u_tr = int(summary.get("unique_tracks_total") or 0)
        l_cr = int(summary.get("line_crossings_total") or 0)
        hd_cnt = int(summary.get("high_dwell_track_count") or 0)
        max_dw = float(summary.get("max_zone_dwell_s") or 0.0)
        kf_uri = summary.get("keyframe_png_uri")
        base_row.update(
            {
                "unique_tracks_total": u_tr,
                "line_crossings_total": l_cr,
                "high_dwell_track_count": hd_cnt,
                "max_zone_dwell_s": round(max_dw, 2),
                "primary_score": float(l_cr),
                "overlay_uri": str(kf_uri or ""),
            }
        )
        tile.update(
            {
                "primary_metric_label": f"{l_cr} crossed ({u_tr} IDs)",
                "secondary_metric_label": f"{hd_cnt} stalled ({max_dw}s)" if hd_cnt > 0 else f"Max dwell {max_dw}s",
                "primary_score": float(l_cr),
                "flagged": hd_cnt > 0,
                "thumbnail_uri": kf_uri,
                "source_uri": summary.get("annotated_video_uri"),
            }
        )
    elif target_domain == "audio":
        p_prob = float(summary.get("peak_anomaly_prob") or 0.0)
        a_cnt = int(summary.get("anomalous_window_count") or 0)
        u_cnt = int(summary.get("utterance_count") or 0)
        dom_lbl = str(summary.get("dominant_acoustic_anomaly") or "")
        preview_txt = str(summary.get("full_transcript_preview") or "")
        base_row.update(
            {
                "utterance_count": u_cnt,
                "anomalous_window_count": a_cnt,
                "peak_anomaly_prob": round(p_prob, 4),
                "dominant_acoustic_anomaly": dom_lbl,
                "transcript_preview": preview_txt,
                "primary_score": round(p_prob, 4),
                "overlay_uri": str(summary.get("audio_wav_uri") or ""),
            }
        )
        tile.update(
            {
                "primary_metric_label": f"Fault {p_prob:.2f}" if a_cnt > 0 else f"{u_cnt} turns",
                "secondary_metric_label": dom_lbl[:22] if a_cnt > 0 else "Clean Audio",
                "primary_score": round(p_prob, 4),
                "flagged": a_cnt > 0,
                "thumbnail_uri": None,
                "source_uri": summary.get("audio_wav_uri"),
            }
        )
    elif target_domain == "eo_spectral":
        ha = float(summary.get("changed_area_ha") or 0.0)
        pct = float(summary.get("changed_area_pct") or 0.0)
        p_sig = float(summary.get("peak_divergence_sigma") or 0.0)
        band = str(summary.get("dominant_divergent_band") or "")
        img_uri = summary.get("false_color_swir_png_uri") or summary.get("true_color_png_uri")
        base_row.update(
            {
                "changed_area_ha": round(ha, 2),
                "changed_area_pct": round(pct, 2),
                "peak_divergence_sigma": round(p_sig, 4),
                "dominant_divergent_band": band,
                "primary_score": round(ha, 2),
                "overlay_uri": str(img_uri or ""),
            }
        )
        tile.update(
            {
                "primary_metric_label": f"{ha:.1f} ha",
                "secondary_metric_label": band,
                "primary_score": round(ha, 2),
                "flagged": ha > 0,
                "thumbnail_uri": img_uri,
                "source_uri": summary.get("true_color_png_uri") or img_uri,
            }
        )
    else:
        t_cnt = int(summary.get("tables_found") or summary.get("tables_extracted") or 0)
        base_row.update({"tables_extracted": t_cnt, "primary_score": float(t_cnt)})
        tile.update(
            {
                "primary_metric_label": f"{t_cnt} tables",
                "secondary_metric_label": status,
                "primary_score": float(t_cnt),
                "flagged": False,
                "thumbnail_uri": None,
                "source_uri": None,
            }
        )

    return base_row, tile


def _execute_ray_data_map_batches(
    items: list[StagedBatchItem],
    service_url: str,
    job_id: str,
    hardware_bracket: str,
    parameters: dict[str, Any],
    batch_size: int = 6,
) -> list[tuple[StagedBatchItem, dict[str, Any]]] | None:
    """
    Runs data-parallel batch scoring through `ray.data` (`ds.map_batches`) reading local NVMe `file://` URIs.
    Returns None if Ray is disabled or not installed so the caller falls back cleanly.
    """
    if os.getenv("RAMPAGE_DISABLE_RAY", "0") == "1":
        return None
    try:
        import ray
        import ray.data
    except Exception:
        return None

    if not ray.is_initialized():
        ray.init(
            ignore_reinit_error=True,
            include_dashboard=False,
            logging_level="ERROR",
            num_cpus=min(4, os.cpu_count() or 2),
        )

    records = [
        {"item_idx": it.item_idx, "filename": it.filename, "uri": it.local_or_s3_uri, "byte_size": it.byte_size}
        for it in items
    ]
    ds = ray.data.from_items(records)

    def _score_shard(batch: dict[str, Any]) -> dict[str, list[Any]]:
        out_idx: list[int] = []
        out_json: list[str] = []
        with httpx.Client(base_url=service_url, timeout=300.0) as client:
            for idx_v, fname_v, uri_v in zip(batch["item_idx"], batch["filename"], batch["uri"]):
                req_id = f"{job_id}_{int(idx_v):05d}"
                payload = {
                    "request_id": req_id,
                    "input_uri": str(uri_v),
                    "output_prefix": f"runs/{job_id}/item_{int(idx_v):05d}",
                    "hardware_bracket": hardware_bracket,
                    "parameters": parameters,
                }
                try:
                    r = client.post("/v1/predict", json=payload)
                    r.raise_for_status()
                    out_json.append(r.text)
                except Exception as exc:
                    out_json.append(
                        json.dumps(
                            {
                                "request_id": req_id,
                                "status": "failed",
                                "execution_time_ms": 0.0,
                                "error_message": str(exc),
                            }
                        )
                    )
                out_idx.append(int(idx_v))
        import numpy as _np
        return {"item_idx": _np.asarray(out_idx, dtype=_np.int64), "resp_json": _np.asarray(out_json, dtype=object)}

    import numpy as _np
    mapped = ds.map_batches(_score_shard, batch_size=max(1, batch_size), batch_format="numpy")
    by_idx = {it.item_idx: it for it in items}
    results: list[tuple[StagedBatchItem, dict[str, Any]]] = []
    for row in mapped.iter_rows():
        i_val = int(row["item_idx"])
        results.append((by_idx[i_val], json.loads(row["resp_json"])))
    results.sort(key=lambda pair: pair[0].item_idx)
    return results


async def create_batch_job_record(
    *,
    service_id: str,
    target_domain: str,
    input_uri: str,
    job_name: str | None = None,
    staging_mode: str = "auto",
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    await ensure_batch_tables()
    job_id = f"batch_{uuid.uuid4().hex[:10]}"
    title = (job_name or f"{service_id} batch ({input_uri.rsplit('/', 1)[-1]})").strip()

    conn = await _pg_conn()
    try:
        await conn.execute(
            """
            INSERT INTO batch_jobs (
                job_id, job_name, service_id, target_domain, status, staging_mode, input_uri, parameters_json
            ) VALUES ($1, $2, $3, $4, 'queued', $5, $6, $7::jsonb)
            """,
            job_id,
            title,
            service_id,
            target_domain,
            staging_mode,
            input_uri,
            json.dumps(parameters or {}),
        )
        row = await conn.fetchrow("SELECT * FROM batch_jobs WHERE job_id = $1", job_id)
        assert row is not None
        rec = _row_to_job(row)
        from app.tenancy import bind_current_tenant_resource
        await bind_current_tenant_resource("job", job_id, slug=None)
        return rec
    finally:
        await conn.close()


async def execute_batch_job(
    job_id: str,
    *,
    store: ArtifactStore,
    registry: ServiceRegistryClient,
    hardware_bracket: str = "gpu_pro_24gb",
    max_concurrency: int = 4,
    prefer_ray: bool = False,
) -> PredictResponse:
    """
    Executes a durable Two-Tier Batch Inference Job:
      1. Acquires GPU-1 VRAM lease (LRU-offloading idle specialists if needed).
      2. Pre-stages archive onto local NVMe SSD via `s5cmd` (<50 GB) or streams shards (>=50 GB).
      3. Runs batch items through Ray Data `map_batches` or bounded async GPU pipeline using local `file://` NVMe reads.
      4. Compiles `batch_predictions.parquet` + `canvas.json` (`batch_contact_sheet`) to S3/R2.
    """
    t0 = time.perf_counter()
    job = await get_batch_job(job_id)
    if not job:
        raise KeyError(f"Batch job '{job_id}' not found.")

    service_id = job["service_id"]
    target_domain = job["target_domain"]
    input_uri = job["input_uri"]
    params = job["parameters"] or {}
    requested_mode = job["staging_mode"]

    services_map = (getattr(registry, "services", None) or getattr(registry, "_services", None) or {})
    transports_map = (getattr(registry, "transports", None) or getattr(registry, "_transports", None) or {})
    svc_cfg = services_map.get(service_id)
    if svc_cfg is None:
        raise ValueError(f"Unknown specialist service '{service_id}'.")

    base_url = resolve_service_base_url(svc_cfg)
    custom_transport = transports_map.get(service_id)

    conn = await _pg_conn()
    pg_lock = asyncio.Lock()
    try:
        # Step 1: Smart LRU VRAM Lease
        lease = await acquire_vram_lease(registry, service_id, required_free_mb=4096.0)
        evicted = lease["evicted_services"]

        await conn.execute(
            "UPDATE batch_jobs SET status = 'staging_nvme', vram_evicted_json = $2::jsonb, updated_at = NOW() WHERE job_id = $1",
            job_id,
            json.dumps(evicted),
        )
        await _publish_progress_redis(
            job_id,
            {"job_id": job_id, "status": "staging_nvme", "evicted_services": evicted},
        )

        # Step 2: Two-Tier Local NVMe Pre-Staging (s5cmd COPY < 50GB / STREAM >= 50GB)
        allowed_exts = BATCH_ITEM_EXTENSIONS_BY_DOMAIN.get(target_domain)
        manifest = await asyncio.to_thread(
            stage_batch_dataset,
            store,
            input_uri,
            allowed_extensions=allowed_exts,
            force_mode=requested_mode if requested_mode in {"auto", "stream", "nvme"} else "auto",
        )
        total_items = len(manifest.items)

        use_ray_engine = prefer_ray and (custom_transport is None) and os.getenv("RAMPAGE_DISABLE_RAY", "0") != "1"
        exec_engine_label = "ray_data_map_batches" if use_ray_engine else "nvme_async_gpu_pool"

        await conn.execute(
            """
            UPDATE batch_jobs
            SET status = 'running',
                staging_mode = $2,
                nvme_cache_hit = $3,
                nvme_staging_ms = $4,
                execution_engine = $5,
                total_items = $6,
                updated_at = NOW()
            WHERE job_id = $1
            """,
            job_id,
            manifest.staging_mode,
            manifest.nvme_cache_hit,
            manifest.nvme_staging_ms,
            exec_engine_label,
            total_items,
        )
        await _publish_progress_redis(
            job_id,
            {
                "job_id": job_id,
                "status": "running",
                "staging_mode": manifest.staging_mode,
                "nvme_cache_hit": manifest.nvme_cache_hit,
                "nvme_staging_ms": manifest.nvme_staging_ms,
                "total_items": total_items,
                "completed_items": 0,
            },
        )

        # Step 3: Parallel GPU Batch Scoring (reading local file:///tmp/rampage_nvme_cache/... directly!)
        t_infer0 = time.perf_counter()
        scored_pairs: list[tuple[StagedBatchItem, dict[str, Any]]] = []

        ray_out = None
        if use_ray_engine:
            try:
                ray_out = await asyncio.to_thread(
                    _execute_ray_data_map_batches,
                    manifest.items,
                    base_url,
                    job_id,
                    hardware_bracket,
                    params,
                    max(2, max_concurrency * 2),
                )
            except Exception:
                ray_out = None
        if ray_out is not None:
            scored_pairs = ray_out
            completed_cnt = sum(1 for _, r in scored_pairs if r.get("status") == "completed")
            failed_cnt = len(scored_pairs) - completed_cnt
        else:
            exec_engine_label = "nvme_async_gpu_pool"
            sem = asyncio.Semaphore(max(1, max_concurrency))
            completed_cnt = 0
            failed_cnt = 0

            async with httpx.AsyncClient(
                transport=custom_transport,
                base_url=base_url or "http://local",
                timeout=300.0,
            ) as client:
                async def _score_one(it: StagedBatchItem) -> tuple[StagedBatchItem, dict[str, Any]]:
                    nonlocal completed_cnt, failed_cnt
                    if job_id in _CANCEL_FLAGS:
                        failed_cnt += 1
                        return it, {"status": "cancelled", "execution_time_ms": 0.0}
                    async with sem:
                        req_id_str = f"{job_id}_{it.item_idx:05d}"
                        try:
                            req_obj = PredictRequest(
                                request_id=req_id_str,
                                input_uri=it.local_or_s3_uri,
                                output_prefix=f"runs/{job_id}/item_{it.item_idx:05d}",
                                hardware_bracket=hardware_bracket,
                                parameters=params,
                            )
                            r = await client.post("/v1/predict", json=req_obj.model_dump())
                            r.raise_for_status()
                            body = r.json()
                        except Exception as exc:
                            body = {
                                "request_id": req_id_str,
                                "status": "failed",
                                "execution_time_ms": 0.0,
                                "error_message": str(exc),
                            }
                        if body.get("status") == "completed":
                            completed_cnt += 1
                        else:
                            failed_cnt += 1

                        done_so_far = completed_cnt + failed_cnt
                        elapsed_s = max(1e-3, time.perf_counter() - t_infer0)
                        rate = round(done_so_far / elapsed_s, 2)
                        if done_so_far == total_items or done_so_far % max(1, total_items // 12) == 0:
                            async with pg_lock:
                                await conn.execute(
                                    """
                                    UPDATE batch_jobs
                                    SET completed_items = $2, failed_items = $3, throughput_items_per_sec = $4, updated_at = NOW()
                                    WHERE job_id = $1
                                    """,
                                    job_id,
                                    completed_cnt,
                                    failed_cnt,
                                    rate,
                                )
                            await _publish_progress_redis(
                                job_id,
                                {
                                    "job_id": job_id,
                                    "status": "running",
                                    "total_items": total_items,
                                    "completed_items": completed_cnt,
                                    "failed_items": failed_cnt,
                                    "throughput_items_per_sec": rate,
                                },
                            )
                        return it, body

                scored_pairs = list(await asyncio.gather(*[_score_one(it) for it in manifest.items]))
                scored_pairs.sort(key=lambda pair: pair[0].item_idx)

        infer_elapsed_s = max(1e-3, time.perf_counter() - t_infer0)
        throughput = round(len(scored_pairs) / infer_elapsed_s, 2)

        # Step 4: Compile Master `batch_predictions.parquet` & Contact-Sheet `canvas.json`
        parquet_rows: list[dict[str, Any]] = []
        contact_tiles: list[dict[str, Any]] = []
        model_used = str(getattr(svc_cfg, "display_name", service_id))

        for it, resp_dict in scored_pairs:
            s_obj = resp_dict.get("summary") or {}
            if s_obj.get("model_used"):
                model_used = str(s_obj["model_used"])
            row_d, tile_d = _flatten_item_prediction_to_row(it, resp_dict, target_domain)
            parquet_rows.append(row_d)
            contact_tiles.append(tile_d)

        pq_df = pl.DataFrame(parquet_rows)
        pq_buf = io.BytesIO()
        pq_df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(
            pq_buf.getvalue(),
            f"runs/{job_id}/batch_predictions.parquet",
            content_type="application/octet-stream",
        )

        scores = [float(r.get("primary_score") or 0.0) for r in parquet_rows if r.get("status") == "completed"]
        agg_metrics: dict[str, float | int | str] = {
            "mean_primary_score": round(sum(scores) / max(1, len(scores)), 3) if scores else 0.0,
            "min_primary_score": round(min(scores), 3) if scores else 0.0,
            "max_primary_score": round(max(scores), 3) if scores else 0.0,
            "flagged_items": sum(1 for t in contact_tiles if t.get("flagged")),
        }
        if target_domain == "segmentation" and "total_instances" in pq_df.columns:
            agg_metrics["total_objects_across_batch"] = int(pq_df["total_instances"].sum())

        canvas_uri = store.put_json(
            {
                "chart_type": "batch_contact_sheet",
                "job_id": job_id,
                "job_name": job["job_name"],
                "target_service_id": service_id,
                "target_domain": target_domain,
                "model_used": model_used,
                "staging_mode": manifest.staging_mode,
                "nvme_cache_hit": manifest.nvme_cache_hit,
                "nvme_staging_ms": manifest.nvme_staging_ms,
                "execution_engine": exec_engine_label,
                "vram_evicted_services": evicted,
                "total_items": total_items,
                "completed_items": completed_cnt,
                "failed_items": failed_cnt,
                "throughput_items_per_sec": throughput,
                "batch_parquet_uri": pq_uri,
                "aggregate_metrics": agg_metrics,
                "items": contact_tiles,
            },
            f"runs/{job_id}/canvas.json",
        )

        summary = BatchInferenceSummary(
            job_id=job_id,
            target_service_id=service_id,
            target_domain=target_domain,
            model_used=model_used,
            staging_mode=manifest.staging_mode,
            nvme_cache_hit=manifest.nvme_cache_hit,
            nvme_staging_ms=manifest.nvme_staging_ms,
            execution_engine=exec_engine_label,
            total_items=total_items,
            completed_items=completed_cnt,
            failed_items=failed_cnt,
            throughput_items_per_sec=throughput,
            vram_evicted_services=evicted,
            batch_parquet_uri=pq_uri,
            aggregate_metrics=agg_metrics,
        )

        final_status = "completed" if completed_cnt > 0 else "failed"
        first_item_err = next(
            (str(r.get("error_message")) for _, r in scored_pairs if r.get("error_message")),
            None,
        )
        await conn.execute(
            """
            UPDATE batch_jobs
            SET status = $2,
                execution_engine = $3,
                completed_items = $4,
                failed_items = $5,
                throughput_items_per_sec = $6,
                output_parquet_uri = $7,
                canvas_payload_uri = $8,
                summary_json = $9::jsonb,
                error_message = COALESCE($10, error_message),
                updated_at = NOW()
            WHERE job_id = $1
            """,
            job_id,
            final_status,
            exec_engine_label,
            completed_cnt,
            failed_cnt,
            throughput,
            pq_uri,
            canvas_uri,
            json.dumps(summary.model_dump()),
            first_item_err if final_status == "failed" else None,
        )
        await _publish_progress_redis(
            job_id,
            {
                "job_id": job_id,
                "status": final_status,
                "total_items": total_items,
                "completed_items": completed_cnt,
                "failed_items": failed_cnt,
                "throughput_items_per_sec": throughput,
                "output_parquet_uri": pq_uri,
                "canvas_payload_uri": canvas_uri,
            },
        )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=job_id,
            status="completed" if final_status == "completed" else "failed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=canvas_uri,
            execution_time_ms=total_ms,
            summary=summary,
        )
    except Exception as exc:
        try:
            err_conn = await _pg_conn()
            try:
                await err_conn.execute(
                    "UPDATE batch_jobs SET status = 'failed', error_message = $2, updated_at = NOW() WHERE job_id = $1",
                    job_id,
                    f"{type(exc).__name__}: {exc}",
                )
            finally:
                await err_conn.close()
        except Exception:
            pass
        await _publish_progress_redis(job_id, {"job_id": job_id, "status": "failed", "error": str(exc)})
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=job_id,
            status="failed",
            execution_time_ms=total_ms,
            error_message=f"{type(exc).__name__}: {exc}",
        )
    finally:
        _CANCEL_FLAGS.discard(job_id)
        await conn.close()
