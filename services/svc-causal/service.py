from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from causal_fixtures import build_confounded_promo_uplift_csv
from pipeline import SUPPORTED_EXTENSIONS, run_causal_uplift, validate_causal_input
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)
from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle

rest_app = FastAPI(title="Model Rampage - Zero-Shot In-Context Causal Uplift & Treatment Effect Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-causal",
        display_name="CausalPFN Zero-Shot Causal Uplift & Promo ROI Engine",
        domain="causal",
        models=["vdblm/causalpfn"],
        licenses=["Apache-2.0"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Estimates de-confounded individual Conditional Average Treatment Effects (CATE) and population ATE "
            "via CausalPFN in-context learning, segmenting customers into Persuadables, Sure Things, Lost Causes, "
            "and Do-Not-Disturb into causal_uplift.parquet."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_causal_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_causal_uplift(ArtifactStore(), req)


@rest_app.get("/v1/sample-causal")
def http_sample_causal() -> Response:
    return Response(
        content=build_confounded_promo_uplift_csv(seed=42),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="sample_confounded_promo_uplift.csv"'},
    )


install_gpu_lifecycle(rest_app, "svc-causal")


@bentoml.service(
    name="svc_causal",
    resources={"gpu": 1},
    traffic={"timeout": 180},
)
@bentoml.asgi_app(rest_app)
class CausalUpliftBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()
