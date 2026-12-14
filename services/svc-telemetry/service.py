from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from pipeline import SUPPORTED_EXTENSIONS, run_telemetry_analysis, validate_telemetry_input
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)
from telemetry_fixtures import build_multivariate_cascade_csv

rest_app = FastAPI(title="Model Rampage - Datadog Toto Multivariate Telemetry Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-telemetry",
        display_name="Datadog Toto Multivariate Telemetry & Root-Cause Probability Engine",
        domain="telemetry",
        models=["Datadog/Toto-Open-Base-1.0"],
        licenses=["Apache-2.0"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Pure Datadog Toto multivariate space-time observability engine computing pointwise "
            "Student-T tail anomaly probabilities (0-1), chronological root-cause onset order, and multi-sensor forecasts."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_telemetry_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_telemetry_analysis(ArtifactStore(), req)


@rest_app.get("/v1/sample-csv")
def http_sample_csv() -> Response:
    return Response(
        content=build_multivariate_cascade_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="sample_10sensor_payment_cascade.csv"'},
    )


@bentoml.service(
    name="svc_telemetry",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
@bentoml.asgi_app(rest_app)
class TelemetryBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()

from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle
install_gpu_lifecycle(rest_app, "svc-telemetry")
