from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from pipeline import SUPPORTED_EXTENSIONS, run_vision_segmentation, validate_segmentation_input
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)
from segment_fixtures import build_dense_conveyor_count_png

rest_app = FastAPI(title="Model Rampage - Grounded SAM 2.1 Dense Counting & Metrology Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-vision-segment",
        display_name="Grounded SAM 2.1 Dense Object Counter & Pixel Metrology Engine",
        domain="segmentation",
        models=["IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-small"],
        licenses=["Apache-2.0"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Open-vocabulary dense object counting, pixel-exact instance segmentation, and area/perimeter "
            "metrology exporting typed instances.parquet tables for DuckDB SQL and TabICLv2."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_segmentation_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_vision_segmentation(ArtifactStore(), req)


@rest_app.get("/v1/sample-image")
def http_sample_image() -> Response:
    return Response(
        content=build_dense_conveyor_count_png(),
        media_type="image/png",
    )


@bentoml.service(
    name="svc_vision_segment",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
@bentoml.asgi_app(rest_app)
class VisionSegmentBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()

from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle
install_gpu_lifecycle(rest_app, "svc-vision-segment")
