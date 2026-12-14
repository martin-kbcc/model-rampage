from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
import uuid

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.catalog import (
    add_dataset_version_bytes,
    build_multimodal_preview,
    delete_catalog_dataset,
    ensure_catalog_tables,
    get_catalog_dataset_detail,
    list_catalog_datasets,
    register_catalog_dataset_bytes,
    register_existing_uri_in_catalog,
    slugify_dataset_name,
    update_catalog_dataset_metadata,
)
from rampage_contracts import ArtifactStore

router = APIRouter(prefix="/v1/datasets", tags=["datasets"])


class DatasetMetadataPatchRequest(BaseModel):
    display_name: str | None = None
    slug: str | None = None
    description: str | None = None
    business_rules: str | None = None
    default_target: str | None = None
    column_glossary: dict[str, str] | None = None
    tags: list[str] | None = None
    active_version: int | None = None


class MultipartInitRequest(BaseModel):
    filename: str
    slug: str | None = None
    content_type: str = "application/octet-stream"
    part_count: int = Field(default=1, ge=1, le=10000)


class MultipartCompleteRequest(BaseModel):
    key: str
    upload_id: str
    parts: list[dict[str, Any]]
    filename: str
    display_name: str | None = None
    slug: str | None = None
    description: str = ""
    business_rules: str = ""
    default_target: str | None = None
    column_glossary: dict[str, str] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class MultipartAbortRequest(BaseModel):
    key: str
    upload_id: str


@router.get("/storage-info")
async def get_storage_info() -> dict[str, Any]:
    store = ArtifactStore()
    store.ensure_bucket()
    info = store.storage_backend_info()
    items = await list_catalog_datasets()
    total_bytes = sum(int(d.get("byte_size") or 0) for d in items)
    return {
        **info,
        "dataset_count": len(items),
        "total_bytes": total_bytes,
    }


@router.get("")
async def http_list_datasets(
    search: str | None = Query(default=None),
    modality: str | None = Query(default=None),
) -> dict[str, Any]:
    items = await list_catalog_datasets(search=search, modality=modality)
    return {"datasets": items}


@router.post("/upload")
async def http_upload_dataset(
    file: UploadFile = File(...),
    display_name: str | None = Form(default=None),
    slug: str | None = Form(default=None),
    description: str = Form(default=""),
    business_rules: str = Form(default=""),
    default_target: str | None = Form(default=None),
    column_glossary_json: str = Form(default="{}"),
    tags_json: str = Form(default="[]"),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        glossary = json.loads(column_glossary_json) if column_glossary_json else {}
    except Exception:
        glossary = {}
    try:
        tags = json.loads(tags_json) if tags_json else []
    except Exception:
        tags = []

    store = ArtifactStore()
    ds = await register_catalog_dataset_bytes(
        store,
        raw_bytes=raw,
        filename=file.filename or "dataset.csv",
        content_type=file.content_type or "application/octet-stream",
        display_name=display_name,
        slug=slug,
        description=description,
        business_rules=business_rules,
        default_target=default_target,
        column_glossary=glossary if isinstance(glossary, dict) else {},
        tags=tags if isinstance(tags, list) else [],
    )
    return ds


@router.post("/multipart/init")
async def http_multipart_init(req: MultipartInitRequest) -> dict[str, Any]:
    await ensure_catalog_tables()
    store = ArtifactStore()
    store.ensure_bucket()
    clean_slug = slugify_dataset_name(req.slug or req.filename)
    clean_fname = Path(req.filename).name
    s3_key = f"datasets/{clean_slug}/mp_{uuid.uuid4().hex[:8]}/{clean_fname}"
    return store.init_multipart_upload(
        s3_key,
        content_type=req.content_type,
        part_count=req.part_count,
    )


@router.post("/multipart/complete")
async def http_multipart_complete(req: MultipartCompleteRequest) -> dict[str, Any]:
    store = ArtifactStore()
    uri = store.complete_multipart_upload(req.key, req.upload_id, req.parts)
    return await register_existing_uri_in_catalog(
        store,
        artifact_uri=uri,
        filename=req.filename,
        display_name=req.display_name,
        slug=req.slug,
        description=req.description,
        business_rules=req.business_rules,
        default_target=req.default_target,
        column_glossary=req.column_glossary,
        tags=req.tags,
    )


@router.post("/multipart/abort")
async def http_multipart_abort(req: MultipartAbortRequest) -> dict[str, Any]:
    store = ArtifactStore()
    store.abort_multipart_upload(req.key, req.upload_id)
    return {"aborted": True}


@router.post("/seed-samples")
async def http_seed_sample_catalog() -> dict[str, Any]:
    """Populates the Data Hub with 3 rich multi-modal datasets + authoritative semantic metadata."""
    store = ArtifactStore()
    existing = {d["slug"] for d in await list_catalog_datasets()}
    created: list[str] = []

    repo_root = Path(__file__).resolve().parents[4]

    if "fintech_b2b_snowflake" not in existing:
        rel_dir = str(repo_root / "services" / "svc-relational")
        if rel_dir not in sys.path:
            sys.path.insert(0, rel_dir)
        from relational_fixtures import build_fintech_relational_zip

        await register_catalog_dataset_bytes(
            store,
            raw_bytes=build_fintech_relational_zip(),
            filename="fintech_4table_snowflake.zip",
            content_type="application/zip",
            display_name="FinTech B2B 4-Table Credit Snowflake",
            slug="fintech_b2b_snowflake",
            description="4-table relational B2B merchant credit ledger (accounts, orders, order_disputes at 2-hop, and support_tickets). 320 historical labeled accounts and 40 active renewal accounts awaiting default risk scoring.",
            business_rules="Prioritize enterprise and growth tier accounts with predicted_probability >= 0.75 for immediate credit-limit review. Note that order_disputes joins only through orders.order_id (2-hop path).",
            default_target="account_default",
            column_glossary={
                "account_default": "1 if merchant defaulted within 90 days of renewal, null for the 40 active accounts to score",
                "evidence_rejected": "1 when issuer rejected chargeback representment evidence in order_disputes",
                "csat_score": "Post-ticket customer satisfaction rating from 1 (worst) to 5 (best)",
            },
            tags=["relational", "credit-risk", "4-tables", "gold-demo"],
        )
        created.append("fintech_b2b_snowflake")

    if "checkout_10sensor_telemetry" not in existing:
        tel_dir = str(repo_root / "services" / "svc-telemetry")
        if tel_dir not in sys.path:
            sys.path.insert(0, tel_dir)
        from telemetry_fixtures import build_multivariate_cascade_csv

        await register_catalog_dataset_bytes(
            store,
            raw_bytes=build_multivariate_cascade_csv(),
            filename="checkout_10sensor_cascade.csv",
            content_type="text/csv",
            display_name="Payment Gateway 10-Sensor Incident Telemetry",
            slug="checkout_10sensor_telemetry",
            description="1-minute resolution multivariate observability matrix (320 minutes x 10 metrics) capturing a production checkout outage while ingress_rps remained nominal.",
            business_rules="Treat periodic 32-minute sawtooth cycles on jvm_heap_mb as normal JVM garbage collection; isolate the earliest upstream latency/lock breach leading checkout_error_rate_pct.",
            tags=["telemetry", "sre", "datadog-toto"],
        )
        created.append("checkout_10sensor_telemetry")

    if "andes_hls_6band_burn_scar" not in existing:
        eo_dir = str(repo_root / "services" / "svc-eo-spectral")
        if eo_dir not in sys.path:
            sys.path.insert(0, eo_dir)
        from eo_fixtures import build_multitemporal_hls_burn_scar_tiff

        await register_catalog_dataset_bytes(
            store,
            raw_bytes=build_multitemporal_hls_burn_scar_tiff(size=224, num_frames=4, inject_disturbance=True, seed=42),
            filename="andes_hls_6band_4pass.tif",
            content_type="image/tiff",
            display_name="Andes Forest 16-Bit 6-Band HLS Satellite Cube",
            slug="andes_hls_6band_burn_scar",
            description="4-pass Harmonized Landsat Sentinel-2 (30m resolution, uint16 reflectance 0..10000) 6-band multitemporal tensor [B02 Blue, B03 Green, B04 Red, B8A Narrow NIR, B11 SWIR1, B12 SWIR2].",
            business_rules="Each pixel represents 30m x 30m (0.09 hectares). Report both SWIR2/NIR counterfactual divergence and Normalized Burn Ratio (NBR) shift for forestry triage.",
            tags=["earth-observation", "16-bit-geotiff", "prithvi-eo-2"],
        )
        created.append("andes_hls_6band_burn_scar")

    items = await list_catalog_datasets()
    return {"seeded": created, "datasets": items}


@router.get("/{dataset_id}")
async def http_get_dataset(dataset_id: str) -> dict[str, Any]:
    detail = await get_catalog_dataset_detail(dataset_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return detail


@router.patch("/{dataset_id}")
async def http_patch_dataset(dataset_id: str, req: DatasetMetadataPatchRequest) -> dict[str, Any]:
    try:
        return await update_catalog_dataset_metadata(
            dataset_id,
            req.model_dump(exclude_unset=True),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/{dataset_id}/versions")
async def http_upload_new_version(
    dataset_id: str,
    file: UploadFile = File(...),
    notes: str = Form(default=""),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded version file is empty.")
    store = ArtifactStore()
    try:
        return await add_dataset_version_bytes(
            store,
            dataset_id=dataset_id,
            raw_bytes=raw,
            filename=file.filename or "dataset_v2.csv",
            content_type=file.content_type or "application/octet-stream",
            notes=notes,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/{dataset_id}")
async def http_delete_dataset(
    dataset_id: str,
    purge_storage: bool = Query(default=True),
) -> dict[str, Any]:
    store = ArtifactStore()
    try:
        return await delete_catalog_dataset(store, dataset_id, purge_storage=purge_storage)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/{dataset_id}/preview")
async def http_preview_dataset(dataset_id: str) -> dict[str, Any]:
    detail = await get_catalog_dataset_detail(dataset_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    store = ArtifactStore()
    return build_multimodal_preview(store, detail)
