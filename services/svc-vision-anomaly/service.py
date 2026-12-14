from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from image_fixtures import build_industrial_pcb_png
from pipeline import SUPPORTED_EXTENSIONS, run_vision_anomaly, validate_vision_input
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)

rest_app = FastAPI(title="Model Rampage - Anomalib Zero-Shot Visual Defect Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-vision-anomaly",
        display_name="Anomalib WinCLIP Zero-Shot Visual Defect Detector",
        domain="vision",
        models=["Anomalib-WinCLIP", "OpenCLIP-ViT-B-16-plus-240"],
        licenses=["Apache-2.0", "MIT"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Zero-shot industrial surface and component defect localization generating pixel-level "
            "RGBA heatmaps, bounding boxes, and typed Parquet defect tables without training images."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_vision_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_vision_anomaly(ArtifactStore(), req)


@rest_app.get("/v1/sample-image")
def http_sample_image(defective: bool = True) -> Response:
    return Response(
        content=build_industrial_pcb_png(inject_defect=defective),
        media_type="image/png",
    )


@bentoml.service(
    name="svc_vision_anomaly",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
@bentoml.asgi_app(rest_app)
class VisionAnomalyBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()

from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle
install_gpu_lifecycle(rest_app, "svc-vision-anomaly")
