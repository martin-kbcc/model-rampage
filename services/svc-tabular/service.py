from __future__ import annotations

import bentoml
from fastapi import FastAPI

from pipeline import run_tabular, validate_tabular
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)

rest_app = FastAPI(title="Model Rampage - TabICLv2 Zero-Shot Tabular Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-tabular",
        display_name="TabICLv2 Zero-Shot Tabular Predictor & Risk Scorer",
        domain="tabular",
        models=["TabICLv2-Classifier", "TabICLv2-Regressor"],
        licenses=["BSD-3-Clause"],
        accepted_extensions=[".csv", ".parquet"],
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Zero-shot in-context tabular classification and regression with automatic "
            "ID/target-leakage blocking, out-of-fold scoring, and permutation feature drivers."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_tabular(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_tabular(ArtifactStore(), req)


@bentoml.asgi_app(rest_app)
@bentoml.service(
    name="svc_tabular",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
class TabularService:
    def __init__(self) -> None:
        self.store = ArtifactStore()

    @bentoml.api
    def capabilities(self) -> CapabilitySpec:
        return _capability_spec()

    @bentoml.api
    def validate(self, req: ValidateRequest) -> ValidateResponse:
        return validate_tabular(self.store, req)

    @bentoml.api
    def predict(self, req: PredictRequest) -> PredictResponse:
        return run_tabular(self.store, req)

from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle
install_gpu_lifecycle(rest_app, "svc-tabular")
