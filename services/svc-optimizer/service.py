from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from optimizer_fixtures import build_sku_replenishment_optimization_csv
from pipeline import SUPPORTED_EXTENSIONS, run_prescriptive_optimization, validate_optimization_input
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)
from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle

rest_app = FastAPI(title="Model Rampage - Prescriptive Operations Research & HiGHS MILP Optimizer")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-optimizer",
        display_name="HiGHS Prescriptive Budget, Inventory & Resource MILP Optimizer",
        domain="optimization",
        models=["HiGHS-MILP-1.8", "HiGHS-DualSimplex-LP"],
        licenses=["MIT"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="cpu",
        description=(
            "Solves exact Mixed-Integer Linear Programming (MILP) & Linear Programming resource allocation, "
            "inventory replenishment, staffing, and portfolio optimization problems under hard budget, "
            "capacity, safety-stock, and diversification constraints into optimal_plan.parquet."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_optimization_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_prescriptive_optimization(ArtifactStore(), req)


@rest_app.get("/v1/sample-optimization")
def http_sample_optimization() -> Response:
    return Response(
        content=build_sku_replenishment_optimization_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="sample_sku_replenishment_plan.csv"'},
    )


install_gpu_lifecycle(rest_app, "svc-optimizer")


@bentoml.service(
    name="svc_optimizer",
    resources={"cpu": "2"},
    traffic={"timeout": 120},
)
@bentoml.asgi_app(rest_app)
class PrescriptiveOptimizerBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()
