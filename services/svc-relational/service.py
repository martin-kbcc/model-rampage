from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from pipeline import SUPPORTED_EXTENSIONS, run_relational_prediction, validate_relational_input
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)
from relational_fixtures import build_fintech_relational_zip

rest_app = FastAPI(title="Model Rampage - RelICL Multi-Table TabICLv2 Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-relational",
        display_name="RelICL Multi-Table Relational Graph Predictor (over TabICLv2)",
        domain="relational",
        models=["RelICL-Graph-Harness", "TabICLv2"],
        licenses=["Apache-2.0", "MIT"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Zero-join multi-table relational prediction over .zip CSV/Parquet bundles, .sqlite databases, "
            "or linked s3:// tables via bottom-up foreign-key TabICLv2 neural message passing."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_relational_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_relational_prediction(ArtifactStore(), req)


@rest_app.get("/v1/sample-zip")
def http_sample_zip() -> Response:
    return Response(
        content=build_fintech_relational_zip(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="sample_fintech_4table_snowflake.zip"'},
    )


@bentoml.service(
    name="svc_relational",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
@bentoml.asgi_app(rest_app)
class RelationalBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()

from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle
install_gpu_lifecycle(rest_app, "svc-relational")
