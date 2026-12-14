from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from typing import Any
import uuid

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.mlops.predictors import (
    build_unlabeled_15account_fintech_batch_zip,
    create_saved_predictor,
    delete_saved_predictor,
    get_saved_predictor,
    list_finetuned_models,
    list_saved_predictors,
    refresh_predictor_context_version,
    score_batch_with_saved_predictor,
)
from app.mlops.drift_shield import log_and_evaluate_drift
from app.mlops.workspace_reset import reset_workspace
from rampage_contracts import ArtifactStore

router = APIRouter(tags=["predictors-and-reset"])


class CreatePredictorRequest(BaseModel):
    display_name: str
    service_id: str
    slug: str | None = None
    source_dataset_uri: str | None = None
    target_table: str | None = None
    target_column: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    validation_metric_name: str | None = None
    validation_metric_value: float | None = None
    description: str = ""


class ScoreUriWithPredictorRequest(BaseModel):
    input_uri: str


class WorkspaceResetRequest(BaseModel):
    chats: bool = True
    datasets: bool = True
    jobs: bool = True
    models: bool = True
    pipelines: bool = True
    reclaim_vram: bool = True


def _get_registry(request: Request):
    reg = getattr(request.app.state, "registry", None)
    if reg is not None:
        return reg
    from app.concierge.tools import ServiceRegistryClient
    from app.config import GatewaySettings

    return ServiceRegistryClient(services=GatewaySettings().load_services())


@router.get("/v1/predictors")
async def http_list_predictors() -> dict[str, Any]:
    icp, ft = await asyncio.gather(list_saved_predictors(), list_finetuned_models())
    return {"predictors": icp, "finetuned_models": ft}


@router.post("/v1/predictors")
async def http_create_predictor(req: CreatePredictorRequest) -> dict[str, Any]:
    store = ArtifactStore()
    try:
        return await create_saved_predictor(
            store,
            display_name=req.display_name,
            service_id=req.service_id,
            slug=req.slug,
            source_dataset_uri=req.source_dataset_uri,
            target_table=req.target_table,
            target_column=req.target_column,
            parameters=req.parameters,
            validation_metric_name=req.validation_metric_name,
            validation_metric_value=req.validation_metric_value,
            description=req.description,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/v1/predictors/seed-demos")
async def http_seed_demo_predictors() -> dict[str, Any]:
    """Seeds 2 ready-to-score Tab 1 Predictors: a 320-account frozen RelICL Credit Predictor + a SAM 2.1 Optical Sorter Predictor."""
    store = ArtifactStore()
    store.ensure_bucket()
    existing = {p["slug"] for p in await list_saved_predictors()}
    seeded: list[str] = []

    repo_root = Path(__file__).resolve().parents[4]
    if "fintech_credit_relicl_icp" not in existing:
        rel_dir = str(repo_root / "services" / "svc-relational")
        if rel_dir not in sys.path:
            sys.path.insert(0, rel_dir)
        from relational_fixtures import build_fintech_relational_zip

        raw_zip = build_fintech_relational_zip()
        src_uri = store.upload_bytes(
            raw_zip,
            "predictors/_sources/fintech_4table_seed.zip",
            content_type="application/zip",
        )
        await create_saved_predictor(
            store,
            display_name="FinTech 4-Table Credit Default (RelICL Frozen Context)",
            slug="fintech_credit_relicl_icp",
            service_id="svc-relational",
            source_dataset_uri=src_uri,
            target_table="accounts",
            target_column="account_default",
            validation_metric_name="ROC-AUC",
            validation_metric_value=0.9747,
            description="320 labeled B2B merchant accounts + 2-hop orders/disputes/support_tickets frozen as in-context support (0 gradient steps). Ready to score brand-new unlabeled .zip batches.",
        )
        seeded.append("fintech_credit_relicl_icp")

    if "citrus_conveyor_sam_icp" not in existing:
        await create_saved_predictor(
            store,
            display_name="Optical Sorter Citrus Counter (Grounded SAM 2.1)",
            slug="citrus_conveyor_sam_icp",
            service_id="svc-vision-segment",
            parameters={"prompts": ["orange", "green apple"], "box_threshold": 0.28},
            validation_metric_name="Zero-Shot Box Threshold",
            validation_metric_value=0.28,
            description="Frozen zero-shot task profile for single frames or multi-image .zip conveyor batches using local NVMe s5cmd pre-staging.",
        )
        seeded.append("citrus_conveyor_sam_icp")

    return {"seeded": seeded, "predictors": await list_saved_predictors()}


@router.post("/v1/predictors/{predictor_id}/score-uri")
async def http_score_uri_with_predictor(
    predictor_id: str,
    req: ScoreUriWithPredictorRequest,
    request: Request,
) -> dict[str, Any]:
    store = ArtifactStore()
    try:
        pred, resp = await score_batch_with_saved_predictor(
            predictor_id,
            new_batch_uri=req.input_uri,
            store=store,
            registry=_get_registry(request),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"predictor": pred, "response": resp.model_dump()}


@router.post("/v1/predictors/{predictor_id}/score-upload")
async def http_score_uploaded_batch_with_predictor(
    predictor_id: str,
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded batch file is empty.")
    store = ArtifactStore()
    store.ensure_bucket()
    fname = Path(file.filename or "new_unlabeled_batch.csv").name
    batch_uri = store.upload_bytes(
        raw,
        f"uploads/icp_batch_{uuid.uuid4().hex[:10]}_{fname}",
        content_type=file.content_type or "application/octet-stream",
    )
    try:
        pred, resp = await score_batch_with_saved_predictor(
            predictor_id,
            new_batch_uri=batch_uri,
            store=store,
            registry=_get_registry(request),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    drift_rep = await log_and_evaluate_drift(store, baseline_uri=pred.get("frozen_context_uri"), incoming_uri=batch_uri, source_type="predictor", source_slug=pred["slug"], exclude_columns={pred.get("target_column") or ""})
    return {"predictor": pred, "input_batch_uri": batch_uri, "drift_report": drift_rep, "response": resp.model_dump()}


@router.post("/v1/predictors/{predictor_id}/score-sample-unlabeled")
async def http_score_sample_unlabeled_fintech_batch(
    predictor_id: str,
    request: Request,
) -> dict[str, Any]:
    """Generates 15 brand-new 100% unlabeled FinTech accounts (no target column!) and scores them against the frozen predictor."""
    store = ArtifactStore()
    store.ensure_bucket()
    raw_zip = await asyncio.to_thread(build_unlabeled_15account_fintech_batch_zip)
    batch_uri = store.upload_bytes(
        raw_zip,
        f"uploads/new_15_unlabeled_fintech_{uuid.uuid4().hex[:8]}.zip",
        content_type="application/zip",
    )
    pred, resp = await score_batch_with_saved_predictor(
        predictor_id,
        new_batch_uri=batch_uri,
        store=store,
        registry=_get_registry(request),
    )
    drift_rep = await log_and_evaluate_drift(store, baseline_uri=pred.get("frozen_context_uri"), incoming_uri=batch_uri, source_type="predictor", source_slug=pred["slug"], exclude_columns={pred.get("target_column") or ""})
    return {"predictor": pred, "input_batch_uri": batch_uri, "drift_report": drift_rep, "response": resp.model_dump()}


@router.post("/v1/predictors/{predictor_id}/refresh-context")
async def http_refresh_predictor_context(
    predictor_id: str,
    file: UploadFile = File(...),
    notes: str = Form(default="Updated frozen reference context"),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded context file is empty.")
    store = ArtifactStore()
    fname = Path(file.filename or "context_v2.parquet").name
    src_uri = store.upload_bytes(
        raw,
        f"predictors/_sources/{uuid.uuid4().hex[:10]}_{fname}",
        content_type=file.content_type or "application/octet-stream",
    )
    return await refresh_predictor_context_version(
        store,
        predictor_id=predictor_id,
        new_source_dataset_uri=src_uri,
        notes=notes,
    )


@router.delete("/v1/predictors/{predictor_id}")
async def http_delete_predictor(predictor_id: str) -> dict[str, Any]:
    store = ArtifactStore()
    try:
        return await delete_saved_predictor(store, predictor_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/v1/mlops/reset")
async def http_reset_workspace(req: WorkspaceResetRequest, request: Request) -> dict[str, Any]:
    return await reset_workspace(
        chats=req.chats,
        datasets=req.datasets,
        jobs=req.jobs,
        models=req.models,
        pipelines=req.pipelines,
        reclaim_vram=req.reclaim_vram,
        registry=_get_registry(request),
    )
