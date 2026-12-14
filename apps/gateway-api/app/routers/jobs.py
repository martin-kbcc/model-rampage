from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import sys
from typing import Any
import uuid
import zipfile

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.catalog import register_catalog_dataset_bytes
from app.concierge.tools import profile_tabular_artifact
from app.mlops.batch_engine import (
    create_batch_job_record,
    execute_batch_job,
    get_batch_job,
    list_batch_jobs,
    request_job_cancel,
)
from app.mlops.vram_manager import (
    acquire_vram_lease,
    get_cluster_vram_snapshot,
    offload_specialist_vram,
)
from rampage_contracts import ArtifactStore

router = APIRouter(tags=["mlops-batch-and-vram"])

SERVICE_DOMAIN_MAP: dict[str, str] = {
    "svc-vision-segment": "segmentation",
    "svc-vision-anomaly": "vision",
    "svc-geometry-3d": "geometry_3d",
    "svc-documents": "documents",
    "svc-eo-spectral": "eo_spectral",
    "svc-audio": "audio",
    "svc-video-track": "video",
}


class CreateBatchJobRequest(BaseModel):
    input_uri: str
    service_id: str = "svc-vision-segment"
    job_name: str | None = None
    staging_mode: str = "auto"
    parameters: dict[str, Any] = Field(default_factory=dict)
    max_concurrency: int = Field(default=4, ge=1, le=16)
    prefer_ray: bool = True
    wait_for_completion: bool = False


def build_sample_24frame_conveyor_batch_zip() -> bytes:
    """
    Generates a 24-image optical sorting conveyor batch (.zip of 24 PNG frames):
      - 21 nominal frames (9..12 total fruit: ~7 oranges + ~3 green apples)
      - 3 underfill / jam anomaly frames:
          * frame_005.png -> starvation underfill (2 oranges, 0 apples)
          * frame_014.png -> starvation underfill (1 orange, 1 apple)
          * frame_021.png -> surge jam (14 oranges, 5 apples = 19 items)
    """
    repo_root = Path(__file__).resolve().parents[4]
    seg_dir = str(repo_root / "services" / "svc-vision-segment")
    if seg_dir not in sys.path:
        sys.path.insert(0, seg_dir)
    from segment_fixtures import build_dense_conveyor_count_png

    specs: list[tuple[int, int]] = []
    for idx in range(1, 25):
        if idx == 5:
            specs.append((2, 0))
        elif idx == 14:
            specs.append((1, 1))
        elif idx == 21:
            specs.append((14, 5))
        else:
            specs.append((7 + (idx % 3), 2 + (idx % 2)))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, (n_or, n_ap) in enumerate(specs, start=1):
            png = build_dense_conveyor_count_png(
                orange_count=n_or,
                green_apple_count=n_ap,
                size=480,
                seed=100 + idx,
            )
            zf.writestr(f"conveyor_frame_{idx:03d}.png", png)
    return buf.getvalue()


def _get_registry(request: Request):
    reg = getattr(request.app.state, "registry", None)
    if reg is not None:
        return reg
    from app.concierge.tools import ServiceRegistryClient
    from app.config import GatewaySettings

    return ServiceRegistryClient(services=GatewaySettings().load_services())


@router.get("/v1/mlops/vram")
async def http_get_vram_snapshot(request: Request) -> dict[str, Any]:
    return await get_cluster_vram_snapshot(_get_registry(request))


@router.post("/v1/mlops/vram/offload/{service_id}")
async def http_offload_service(service_id: str, request: Request) -> dict[str, Any]:
    return await offload_specialist_vram(_get_registry(request), service_id)


@router.post("/v1/mlops/vram/reclaim")
async def http_reclaim_all_idle_vram(request: Request) -> dict[str, Any]:
    return await acquire_vram_lease(
        _get_registry(request),
        target_service_id="__reclaim_all__",
        required_free_mb=999999.0,
        evict_all_other_idle=True,
    )


@router.get("/v1/jobs")
async def http_list_jobs() -> dict[str, Any]:
    return {"jobs": await list_batch_jobs(limit=50)}


@router.post("/v1/jobs")
async def http_create_batch_job(req: CreateBatchJobRequest, request: Request) -> dict[str, Any]:
    target_domain = SERVICE_DOMAIN_MAP.get(req.service_id)
    if not target_domain:
        raise HTTPException(
            status_code=400,
            detail=f"Service '{req.service_id}' is not registered for multi-item archive batching. Expected one of {sorted(SERVICE_DOMAIN_MAP)}.",
        )

    job = await create_batch_job_record(
        service_id=req.service_id,
        target_domain=target_domain,
        input_uri=req.input_uri,
        job_name=req.job_name,
        staging_mode=req.staging_mode,
        parameters=req.parameters,
    )
    store = ArtifactStore()
    registry = _get_registry(request)

    if req.wait_for_completion:
        await execute_batch_job(
            job["job_id"],
            store=store,
            registry=registry,
            max_concurrency=req.max_concurrency,
            prefer_ray=req.prefer_ray,
        )
        finished = await get_batch_job(job["job_id"])
        assert finished is not None
        return finished

    asyncio.create_task(
        execute_batch_job(
            job["job_id"],
            store=store,
            registry=registry,
            max_concurrency=req.max_concurrency,
            prefer_ray=req.prefer_ray,
        )
    )
    return job


@router.post("/v1/jobs/sample-conveyor-zip")
async def http_create_sample_conveyor_batch_dataset() -> dict[str, Any]:
    """Creates & registers the 24-Frame Conveyor Batch ZIP in Data Hub (@conveyor_24frame_batch) and returns its URI."""
    store = ArtifactStore()
    raw_zip = await asyncio.to_thread(build_sample_24frame_conveyor_batch_zip)
    ds = await register_catalog_dataset_bytes(
        store,
        raw_bytes=raw_zip,
        filename="conveyor_24frame_optical_batch.zip",
        content_type="application/zip",
        display_name="Optical Sorter 24-Frame Batch Archive",
        slug="conveyor_24frame_batch",
        description="24 sequential 480x480 optical sorting conveyor camera frames (oranges + green apples) containing 3 underfill/surge anomaly frames.",
        business_rules="Normal belt throughput is 8 to 14 total fruits per frame. Flag frames below 6 items (starvation underfill) or above 15 items (surge jam).",
        tags=["batch-vision", "24-images", "sam-2.1"],
    )
    return ds


@router.get("/v1/jobs/{job_id}")
async def http_get_job(job_id: str) -> dict[str, Any]:
    job = await get_batch_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@router.post("/v1/jobs/{job_id}/cancel")
async def http_cancel_job(job_id: str) -> dict[str, Any]:
    request_job_cancel(job_id)
    return {"job_id": job_id, "cancel_requested": True}


@router.get("/v1/jobs/{job_id}/events")
async def http_stream_job_events(job_id: str) -> StreamingResponse:
    async def _event_gen():
        while True:
            job = await get_batch_job(job_id)
            if not job:
                yield f"data: {json.dumps({'error': 'not_found'})}\n\n"
                break
            yield f"data: {json.dumps(job)}\n\n"
            if job["status"] in {"completed", "failed", "cancelled"}:
                break
            await asyncio.sleep(0.6)

    return StreamingResponse(_event_gen(), media_type="text/event-stream")
