from __future__ import annotations

import io
import types
from typing import Any, Literal, Union, get_args, get_origin

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import polars as pl
from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from app.concierge.tools import ServiceRegistryClient
from app.config import GatewaySettings
from app.main import create_gateway_app
from app.mlops.vram_manager import resolve_service_base_url
from rampage_contracts import (
    ArtifactStore,
    PredictRequest,
    PredictResponse,
    RelationalSummary,
    TabularSummary,
)


def _synth_value(ann: Any) -> Any:
    origin = get_origin(ann)
    args = get_args(ann)
    if origin is Literal:
        return args[0]
    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        return _synth_value(non_none[0]) if non_none else None
    if origin in (list, tuple, set):
        return []
    if origin is dict:
        return {}
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        return _make_valid_model(ann)
    if ann is int:
        return 8
    if ann is float:
        return 0.941
    if ann is bool:
        return False
    return "roc_auc"


def _make_valid_model(cls: type[BaseModel], **overrides: Any) -> Any:
    data: dict[str, Any] = {}
    for name, field in cls.model_fields.items():
        if name in overrides:
            data[name] = overrides[name]
        elif field.default is PydanticUndefined and field.default_factory is None:
            data[name] = _synth_value(field.annotation)
    return cls.model_validate(data)


def _build_icl_tabular_stub() -> FastAPI:
    stub = FastAPI()

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        store = ArtifactStore()
        df = pl.read_parquet(io.BytesIO(store.download_bytes(req.input_uri)))
        t_col = req.parameters["target_column"]
        labeled_n = df.filter(pl.col(t_col).is_not_null()).height
        unlabeled_df = df.filter(pl.col(t_col).is_null())
        assert labeled_n == 30
        assert unlabeled_df.height == 8

        scored = unlabeled_df.with_columns(
            pl.lit(0.81).alias("predicted_probability"),
            pl.lit(1).alias("predicted_class"),
        )
        buf = io.BytesIO()
        scored.write_parquet(buf)
        out_uri = store.upload_bytes(buf.getvalue(), f"{req.output_prefix}/predictions.parquet")
        summary = _make_valid_model(
            TabularSummary,
            model_used="TabICLv2 (Frozen Context)",
            target_column=t_col,
            problem_type="binary",
            rows_scored=scored.height,
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=out_uri,
            execution_time_ms=22.0,
            summary=summary,
        )

    return stub


def _build_icl_relational_stub() -> FastAPI:
    stub = FastAPI()

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        from app.mlops.predictors import _extract_relational_tables_from_bytes

        store = ArtifactStore()
        tables = _extract_relational_tables_from_bytes(store.download_bytes(req.input_uri), req.input_uri)
        acc = tables["accounts"]
        labeled_n = acc.filter(pl.col("account_default").is_not_null()).height
        unlabeled_df = acc.filter(pl.col("account_default").is_null())
        assert labeled_n == 320
        assert unlabeled_df.height == 15

        scored = unlabeled_df.with_columns(pl.lit(0.88).alias("predicted_probability"))
        buf = io.BytesIO()
        scored.write_parquet(buf)
        out_uri = store.upload_bytes(buf.getvalue(), f"{req.output_prefix}/relational_predictions.parquet")
        summary = _make_valid_model(
            RelationalSummary,
            model_used="RelICL + TabICLv2 (Frozen Graph Context)",
            target_table="accounts",
            target_column="account_default",
            problem_type="binary",
            num_tables=4,
            total_input_rows=sum(t.height for t in tables.values()),
            entities_scored=15,
            max_hop_depth=2,
            multi_table_score=0.9747,
            single_table_baseline_score=0.5,
            relative_lift_pct=94.94,
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=out_uri,
            execution_time_ms=45.0,
            summary=summary,
        )

    return stub


def test_saved_in_context_predictors_score_brand_new_unlabeled_batches_and_safe_workspace_reset() -> None:
    settings = GatewaySettings()
    services = settings.load_services()

    # 1. Verify ServiceConfig URL resolution finds all 9 HTTP URLs (:3001..:3009)
    for sid, cfg in services.items():
        resolved = resolve_service_base_url(cfg)
        assert resolved.startswith("http://"), f"{sid} resolved empty URL: {resolved}"

    transports = {
        "svc-tabular": httpx.ASGITransport(app=_build_icl_tabular_stub()),
        "svc-relational": httpx.ASGITransport(app=_build_icl_relational_stub()),
    }
    gateway = create_gateway_app(
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    # 2. Upload a 30-row labeled CSV -> Save as Tab 1 In-Context Predictor (0 gradient steps)
    rows_train = "\n".join(f"L_{i},{100 + i * 5},{i % 2}" for i in range(30))
    train_csv = f"lead_id,mrr_usd,converted\n{rows_train}\n".encode("utf-8")
    ds_resp = client.post(
        "/v1/datasets/upload",
        files={"file": ("leads_history.csv", train_csv, "text/csv")},
        data={"display_name": "Historical Leads", "slug": "leads_hist_icp"},
    )
    assert ds_resp.status_code == 200
    ds_uri = ds_resp.json()["active_uri"]

    icp_resp = client.post(
        "/v1/predictors",
        json={
            "display_name": "Lead Conversion In-Context Predictor",
            "slug": "lead_conv_icp",
            "service_id": "svc-tabular",
            "source_dataset_uri": ds_uri,
            "target_column": "converted",
            "validation_metric_name": "ROC-AUC",
            "validation_metric_value": 0.941,
        },
    )
    assert icp_resp.status_code == 200, icp_resp.text
    pred_id = icp_resp.json()["predictor_id"]
    assert icp_resp.json()["context_row_count"] == 30
    assert icp_resp.json()["predictor_kind"] == "in_context_tabular"

    # 3. Score a brand-new 8-row CSV that does NOT even have the `converted` target column!
    rows_new = "\n".join(f"NEW_{i},{220 + i * 10}" for i in range(8))
    unlabeled_csv = f"lead_id,mrr_usd\n{rows_new}\n".encode("utf-8")
    score_resp = client.post(
        f"/v1/predictors/{pred_id}/score-upload",
        files={"file": ("monday_unlabeled_leads.csv", unlabeled_csv, "text/csv")},
    )
    assert score_resp.status_code == 200, score_resp.text
    scored_uri = score_resp.json()["response"]["output_artifact_uri"]
    scored_df = pl.read_parquet(io.BytesIO(ArtifactStore().download_bytes(scored_uri)))
    assert scored_df.height == 8
    assert score_resp.json()["predictor"]["total_batches_scored"] == 1

    # 4. Seed the 320-account 4-table RelICL Predictor & score 15 brand-new unlabeled FinTech accounts (.zip)!
    seed_resp = client.post("/v1/predictors/seed-demos")
    assert seed_resp.status_code == 200
    rel_pred = next(p for p in seed_resp.json()["predictors"] if p["slug"] == "fintech_credit_relicl_icp")
    assert rel_pred["context_row_count"] == 320

    rel_score = client.post(f"/v1/predictors/{rel_pred['predictor_id']}/score-sample-unlabeled")
    assert rel_score.status_code == 200, rel_score.text
    rel_out_uri = rel_score.json()["response"]["output_artifact_uri"]
    rel_out_df = pl.read_parquet(io.BytesIO(ArtifactStore().download_bytes(rel_out_uri)))
    assert rel_out_df.height == 15

    # 5. Run Safe Workspace Reset & verify user state wipes to 0 while all 9 Foundation Engines stay registered!
    reset_resp = client.post(
        "/v1/mlops/reset",
        json={
            "chats": True,
            "datasets": True,
            "jobs": True,
            "models": True,
            "pipelines": True,
            "reclaim_vram": False,
        },
    )
    assert reset_resp.status_code == 200
    assert len(client.get("/v1/datasets").json()["datasets"]) == 0
    assert len(client.get("/v1/predictors").json()["predictors"]) == 0
    assert len(client.get("/v1/mlops/vram").json()["services"]) == len(services)
    print(
        "\n[Phase 8] Frozen In-Context Predictors (Single-Table + 4-Table RelICL Unlabeled Batch Scoring) + Safe Workspace Reset PASSED!"
    )
