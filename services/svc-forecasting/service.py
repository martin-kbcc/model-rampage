from __future__ import annotations

import bentoml
from fastapi import FastAPI

from pipeline import run_forecast, validate_dataset
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)

rest_app = FastAPI(title="Model Rampage - Chronos-3 Forecasting Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-forecasting",
        display_name="Chronos-3 Zero-Shot Time-Series Forecaster",
        domain="forecasting",
        models=[
            "amazon/chronos-3-tiny",
            "amazon/chronos-3-small",
            "amazon/chronos-3-base",
            "amazon/chronos-3-large",
        ],
        licenses=["Apache-2.0"],
        accepted_extensions=[".csv", ".parquet"],
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Zero-shot probabilistic forecasting with rolling MASE backtesting "
            "against SeasonalNaive and optional natural-language event steering."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_dataset(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_forecast(ArtifactStore(), req)


@bentoml.asgi_app(rest_app)
@bentoml.service(
    name="svc_forecasting",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
class ForecastingService:
    def __init__(self) -> None:
        self.store = ArtifactStore()

    @bentoml.api
    def capabilities(self) -> CapabilitySpec:
        return _capability_spec()

    @bentoml.api
    def validate(self, req: ValidateRequest) -> ValidateResponse:
        return validate_dataset(self.store, req)

    @bentoml.api
    def predict(self, req: PredictRequest) -> PredictResponse:
        return run_forecast(self.store, req)

from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle
install_gpu_lifecycle(rest_app, "svc-forecasting")
