from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any
import uuid

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import Response
import polars as pl
from pydantic import BaseModel, Field

from app.mlops.drift_shield import list_recent_drift_events, log_and_evaluate_drift
from app.mlops.pipelines_engine import (
    authenticate_and_invoke_deployment,
    create_api_deployment,
    create_pipeline,
    delete_api_deployment,
    delete_pipeline,
    execute_pipeline,
    list_api_deployments,
    list_pipeline_runs,
    list_pipelines,
    rotate_api_deployment_key,
    seed_demo_automations,
)
from rampage_contracts import ArtifactStore

router = APIRouter(tags=["pipelines-serve-and-drift"])


class CreatePipelineRequest(BaseModel):
    display_name: str
    slug: str | None = None
    description: str = ""
    schedule_label: str = "On-Demand / API Trigger"
    default_input_uri: str | None = None
    steps: list[dict[str, Any]] = Field(default_factory=list)


class RunPipelineRequest(BaseModel):
    input_uri: str | None = None


class CreateDeploymentRequest(BaseModel):
    target_type: str  # "predictor" | "pipeline"
    target_id_or_slug: str
    display_name: str | None = None
    slug: str | None = None


class ManualDriftCheckRequest(BaseModel):
    baseline_uri: str
    incoming_uri: str
    source_slug: str = "manual_check"


def _get_registry(request: Request):
    reg = getattr(request.app.state, "registry", None) or getattr(
        request.app.state, "registry_client", None
    )
    if reg is not None:
        return reg
    from app.concierge.tools import ServiceRegistryClient
    from app.config import GatewaySettings

    return ServiceRegistryClient(services=GatewaySettings().load_services())


@router.get("/v1/pipelines")
async def http_list_pipelines_bundle() -> dict[str, Any]:
    pips, runs, deps, drift = await asyncio.gather(
        list_pipelines(),
        list_pipeline_runs(25),
        list_api_deployments(),
        list_recent_drift_events(25),
    )
    return {
        "pipelines": pips,
        "recent_runs": runs,
        "deployments": deps,
        "drift_events": drift,
    }


@router.post("/v1/pipelines")
async def http_create_pipeline(req: CreatePipelineRequest) -> dict[str, Any]:
    try:
        return await create_pipeline(
            display_name=req.display_name,
            steps=req.steps,
            slug=req.slug,
            description=req.description,
            schedule_label=req.schedule_label,
            default_input_uri=req.default_input_uri,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/v1/pipelines/seed-demos")
async def http_seed_demo_pipelines() -> dict[str, Any]:
    pips = await seed_demo_automations(ArtifactStore())
    return {"pipelines": pips}


@router.post("/v1/pipelines/{pipeline_id}/run")
async def http_run_pipeline(
    pipeline_id: str,
    req: RunPipelineRequest,
    request: Request,
) -> dict[str, Any]:
    try:
        return await execute_pipeline(
            pipeline_id,
            input_uri=req.input_uri,
            store=ArtifactStore(),
            registry=_get_registry(request),
            trigger_source="manual",
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/v1/pipelines/{pipeline_id}/run-upload")
async def http_run_pipeline_upload(
    pipeline_id: str,
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    store = ArtifactStore()
    store.ensure_bucket()
    fname = Path(file.filename or "automation_input.csv").name
    in_uri = store.upload_bytes(
        raw,
        f"uploads/pip_in_{uuid.uuid4().hex[:10]}_{fname}",
        content_type=file.content_type or "application/octet-stream",
    )
    return await execute_pipeline(
        pipeline_id,
        input_uri=in_uri,
        store=store,
        registry=_get_registry(request),
        trigger_source="manual_upload",
    )


@router.delete("/v1/pipelines/{pipeline_id}")
async def http_delete_pipeline(pipeline_id: str) -> dict[str, Any]:
    return await delete_pipeline(pipeline_id)


# --- Live API Deployments Management ---

@router.get("/v1/deployments")
async def http_list_deployments() -> dict[str, Any]:
    return {"deployments": await list_api_deployments()}


@router.post("/v1/deployments")
async def http_create_deployment(req: CreateDeploymentRequest) -> dict[str, Any]:
    try:
        return await create_api_deployment(
            target_type=req.target_type,
            target_id_or_slug=req.target_id_or_slug,
            display_name=req.display_name,
            slug=req.slug,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/v1/deployments/{deployment_id}/rotate-key")
async def http_rotate_deployment_key(deployment_id: str) -> dict[str, Any]:
    try:
        return await rotate_api_deployment_key(deployment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/v1/deployments/{deployment_id}")
async def http_delete_deployment(deployment_id: str) -> dict[str, Any]:
    return await delete_api_deployment(deployment_id)


# --- Data Drift Shield Direct Endpoints ---

@router.get("/v1/drift/events")
async def http_list_drift_events() -> dict[str, Any]:
    return {"events": await list_recent_drift_events(40)}


@router.post("/v1/drift/check")
async def http_manual_drift_check(req: ManualDriftCheckRequest) -> dict[str, Any]:
    rep = await log_and_evaluate_drift(
        ArtifactStore(),
        baseline_uri=req.baseline_uri,
        incoming_uri=req.incoming_uri,
        source_type="manual",
        source_slug=req.source_slug,
    )
    if rep is None:
        raise HTTPException(status_code=400, detail="Both baseline and incoming files must be CSV or Parquet tables.")
    return rep


# --- Live Authenticated Webhook / REST Endpoint: POST /v1/serve/{slug} ---

def _extract_api_key(request: Request) -> str | None:
    hdr = request.headers.get("x-rampage-key")
    if hdr:
        return hdr.strip()
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


@router.post("/v1/serve/{slug}")
async def http_invoke_live_endpoint(
    slug: str,
    request: Request,
    format: str = "json",
) -> Any:
    """
    Live commercial REST endpoint accepting EITHER:
      1) JSON webhook body: `{"rows": [{...}, {...}]}` or `{"input_uri": "s3://..."}`
      2) Multipart file upload: `curl -F "file=@batch.csv"`
    Pass `?format=csv` (or `"response_format": "csv"`) to stream Excel-ready CSV directly!
    """
    api_key = _extract_api_key(request)
    store = ArtifactStore()
    store.ensure_bucket()

    ctype = (request.headers.get("content-type") or "").lower()
    want_format = format.lower()
    input_uri: str | None = None

    if "multipart/form-data" in ctype:
        form = await request.form()
        up_file = form.get("file")
        if up_file is None or not hasattr(up_file, "read"):
            raise HTTPException(status_code=400, detail="Multipart request must include a 'file' field.")
        raw = await up_file.read()
        fname = Path(getattr(up_file, "filename", None) or "serve_upload.csv").name
        input_uri = store.upload_bytes(
            raw,
            f"uploads/serve_{slug}_{uuid.uuid4().hex[:10]}_{fname}",
            content_type=getattr(up_file, "content_type", None) or "application/octet-stream",
        )
    else:
        try:
            body = await request.json()
        except Exception:
            body = {}
        if isinstance(body, dict):
            if body.get("response_format"):
                want_format = str(body["response_format"]).lower()
            if isinstance(body.get("input_uri"), str) and body["input_uri"].startswith("s3://"):
                input_uri = body["input_uri"]
            elif isinstance(body.get("rows"), list) and len(body["rows"]) > 0:
                df_rows = pl.from_dicts(body["rows"], infer_schema_length=len(body["rows"]))
                p_buf = io.BytesIO()
                df_rows.write_parquet(p_buf)
                input_uri = store.upload_bytes(
                    p_buf.getvalue(),
                    f"uploads/serve_{slug}_{uuid.uuid4().hex[:10]}_rows.parquet",
                    content_type="application/octet-stream",
                )

    if not input_uri:
        raise HTTPException(
            status_code=400,
            detail="Provide either JSON `{\"rows\": [{...}]}` / `{\"input_uri\": \"s3://...\"}` or a multipart `file` upload.",
        )

    try:
        res = await authenticate_and_invoke_deployment(
            slug,
            supplied_api_key=api_key,
            input_uri=input_uri,
            store=store,
            registry=_get_registry(request),
        )
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    csv_text = res.pop("_csv_text", None)
    if want_format == "csv" and csv_text is not None:
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{slug}_results.csv"',
                "X-Rampage-Drift-Status": str((res.get("drift_report") or {}).get("status") or "healthy"),
            },
        )
    return res
