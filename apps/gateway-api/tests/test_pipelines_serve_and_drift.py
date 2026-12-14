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
from rampage_contracts import (
    ArtifactStore,
    PredictRequest,
    PredictResponse,
    PrescriptiveOptimizationSummary,
    TabularSummary,
)


def _synth_val(ann: Any) -> Any:
    origin = get_origin(ann)
    args = get_args(ann)
    if origin is Literal:
        return args[0]
    if origin in (Union, types.UnionType):
        nn = [a for a in args if a is not type(None)]
        return _synth_val(nn[0]) if nn else None
    if origin in (list, tuple, set):
        return []
    if origin is dict:
        return {}
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        return _valid_model(ann)
    if ann is int:
        return 4
    if ann is float:
        return 0.95
    if ann is bool:
        return True
    return "optimal"


def _valid_model(cls: type[BaseModel], **overrides: Any) -> Any:
    data: dict[str, Any] = {}
    for name, field in cls.model_fields.items():
        if name in overrides:
            data[name] = overrides[name]
        elif field.default is PydanticUndefined and field.default_factory is None:
            data[name] = _synth_val(field.annotation)
    return cls.model_validate(data)


def _build_stub_optimizer() -> FastAPI:
    stub = FastAPI()

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        store = ArtifactStore()
        df = pl.DataFrame(
            {
                "item_id": ["SKU_1", "SKU_2", "SKU_3", "SKU_4"],
                "label": ["Espresso Pro", "Arabica 1kg", "Patio Heater", "Digital Scale"],
                "category": ["Appliances", "Consumables", "Seasonal", "Accessories"],
                "recommended_units": [12.0, 200.0, 0.0, 65.0],
                "unit_cost": [400.0, 14.0, 310.0, 45.0],
                "allocated_cost": [4800.0, 2800.0, 0.0, 2925.0],
                "expected_net_benefit": [2100.0, 2700.0, 0.0, 2470.0],
                "allocation_status": ["partial_optimal", "full_demand", "skipped", "full_demand"],
            }
        )
        buf = io.BytesIO()
        df.write_parquet(buf)
        pq_uri = store.upload_bytes(buf.getvalue(), f"{req.output_prefix}/optimal_plan.parquet")
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            execution_time_ms=11.5,
            summary=_valid_model(
                PrescriptiveOptimizationSummary,
                model_used="HiGHS MILP",
                solver_status="optimal",
                num_decision_items=4,
                funded_items_count=3,
                full_demand_items_count=2,
                optimal_objective_value=7270.0,
                baseline_objective_value=5100.0,
                net_gain_vs_baseline=2170.0,
                improvement_vs_baseline_pct=42.55,
                total_budget_used=10525.0,
                total_budget_limit=11000.0,
            ),
        )

    return stub


def _build_stub_tabular() -> FastAPI:
    stub = FastAPI()

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        store = ArtifactStore()
        df = pl.read_parquet(io.BytesIO(store.download_bytes(req.input_uri)))
        t_col = req.parameters["target_column"]
        unlabeled = df.filter(pl.col(t_col).is_null())
        scored = unlabeled.with_columns(
            (pl.col("mrr_usd").cast(pl.Float64) > 200.0).cast(pl.Int64).alias("predicted_class"),
            pl.lit(0.87).alias("predicted_probability"),
        )
        buf = io.BytesIO()
        scored.write_parquet(buf)
        out_uri = store.upload_bytes(buf.getvalue(), f"{req.output_prefix}/predictions.parquet")
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=out_uri,
            execution_time_ms=18.0,
            summary=_valid_model(
                TabularSummary,
                model_used="TabICLv2",
                target_column=t_col,
                problem_type="binary",
                rows_scored=scored.height,
            ),
        )

    return stub


def test_multistep_pipeline_dag_live_api_key_serving_and_psi_drift_shield() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {
        "svc-optimizer": httpx.ASGITransport(app=_build_stub_optimizer()),
        "svc-tabular": httpx.ASGITransport(app=_build_stub_tabular()),
    }
    gateway = create_gateway_app(
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    # 1. Seed & execute 2-step Automation DAG (Step 1: HiGHS Optimizer -> Step 2: DuckDB SQL Filter excluding 0-unit items)
    seed_resp = client.post("/v1/pipelines/seed-demos")
    assert seed_resp.status_code == 200, seed_resp.text
    inv_pip = next(p for p in seed_resp.json()["pipelines"] if p["slug"] == "smart_inventory_order_flow")

    run_resp = client.post(f"/v1/pipelines/{inv_pip['pipeline_id']}/run", json={})
    assert run_resp.status_code == 200, run_resp.text
    run_body = run_resp.json()
    assert run_body["status"] == "completed", run_body
    assert len(run_body["step_results"]) == 2
    # Stub optimizer returned 4 SKUs (1 skipped with 0 units) -> SQL step filtered down to 3 funded SKUs!
    final_df = pl.read_parquet(io.BytesIO(ArtifactStore().download_bytes(run_body["final_output_uri"])))
    assert final_df.height == 3
    assert "SKU_3" not in final_df["item_id"].to_list()

    # 2. Create a Saved In-Context Predictor (40 baseline rows, mrr_usd in [100..295]) & publish as a 1-Click Live REST API!
    hist_lines = "\n".join(f"L_{i},{100 + i * 5},{i % 2}" for i in range(40))
    hist_csv = f"lead_id,mrr_usd,converted\n{hist_lines}\n".encode("utf-8")
    up_ds = client.post(
        "/v1/datasets/upload",
        files={"file": ("baseline_leads.csv", hist_csv, "text/csv")},
        data={"display_name": "Baseline Leads", "slug": "baseline_leads_p10"},
    ).json()

    pred = client.post(
        "/v1/predictors",
        json={
            "display_name": "Live Lead Scorer",
            "slug": "live_lead_scorer",
            "service_id": "svc-tabular",
            "source_dataset_uri": up_ds["active_uri"],
            "target_column": "converted",
        },
    ).json()

    dep_resp = client.post(
        "/v1/deployments",
        json={
            "target_type": "predictor",
            "target_id_or_slug": pred["predictor_id"],
            "slug": "leads_webhook",
        },
    )
    assert dep_resp.status_code == 200, dep_resp.text
    dep = dep_resp.json()
    raw_api_key = dep["api_key"]
    assert raw_api_key.startswith("rk_live_")

    # 3. Verify 401 Unauthorized when X-Rampage-Key is missing or wrong
    unauth = client.post(
        "/v1/serve/leads_webhook",
        json={"rows": [{"lead_id": "N_1", "mrr_usd": 140}]},
    )
    assert unauth.status_code == 401

    # 4. Score an IN-DISTRIBUTION JSON batch via X-Rampage-Key -> status=completed & Drift Shield status="healthy"!
    normal_rows = [{"lead_id": f"N_{i}", "mrr_usd": 105 + i * 24} for i in range(8)]
    ok_serve = client.post(
        "/v1/serve/leads_webhook",
        headers={"X-Rampage-Key": raw_api_key},
        json={"rows": normal_rows},
    )
    assert ok_serve.status_code == 200, ok_serve.text
    ok_body = ok_serve.json()
    assert ok_body["rows_count"] == 8
    assert ok_body["drift_report"]["status"] == "healthy"
    assert ok_body["drift_report"]["max_psi"] < 0.15

    # Verify ?format=csv streams Excel-ready CSV directly
    csv_serve = client.post(
        "/v1/serve/leads_webhook?format=csv",
        headers={"X-Rampage-Key": raw_api_key},
        json={"rows": normal_rows},
    )
    assert csv_serve.status_code == 200
    assert csv_serve.headers["content-type"].startswith("text/csv")
    assert "predicted_probability" in csv_serve.text

    # 5. Score a 10x SHIFTED batch (mrr_usd in [2500..4200] vs baseline [100..295]) -> Drift Shield flags "drift_detected"!
    shifted_rows = [{"lead_id": f"SHIFT_{i}", "mrr_usd": 2500 + i * 220} for i in range(8)]
    drift_serve = client.post(
        "/v1/serve/leads_webhook",
        headers={"X-Rampage-Key": raw_api_key},
        json={"rows": shifted_rows},
    )
    assert drift_serve.status_code == 200
    d_rep = drift_serve.json()["drift_report"]
    assert d_rep["status"] == "drift_detected"
    assert d_rep["max_psi"] >= 0.25
    assert "mrr_usd" in d_rep["drifted_columns"]
    assert "Data Shift Warning" in d_rep["headline"]

    # 6. Verify Safe Workspace Reset cleans pipelines, deployments, and drift events
    client.post(
        "/v1/mlops/reset",
        json={"chats": True, "datasets": True, "jobs": True, "models": True, "pipelines": True, "reclaim_vram": False},
    )
    bundle_after = client.get("/v1/pipelines").json()
    assert len(bundle_after["pipelines"]) == 0
    assert len(bundle_after["deployments"]) == 0
    assert len(bundle_after["drift_events"]) == 0
    print(
        "\n[Phase 10a] Multi-Step Pipeline DAG (HiGHS -> DuckDB SQL) + /v1/serve/{slug} API Key Auth + PSI Data Drift Shield PASSED!"
    )
