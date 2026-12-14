from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from geometry_fixtures import build_metric_3d_bay_png
from pipeline import SUPPORTED_EXTENSIONS, run_geometry_3d, validate_geometry_input
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)

rest_app = FastAPI(title="Model Rampage - Microsoft MoGe-2 Metric 3D Geometry Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-geometry-3d",
        display_name="Microsoft MoGe-2 Single-Photo Metric 3D Geometry & Tape-Measure Engine",
        domain="geometry_3d",
        models=["Ruicheng/moge-2-vitl-normal"],
        licenses=["MIT", "Apache-2.0"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Recovers metric-scale 3D point clouds (X, Y, Z in meters), metric depth maps, "
            "3D surface normal vectors, camera FoV intrinsics, and point-to-point 3D measurements from a single photo."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_geometry_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_geometry_3d(ArtifactStore(), req)


@rest_app.get("/v1/sample-image")
def http_sample_image() -> Response:
    return Response(
        content=build_metric_3d_bay_png(),
        media_type="image/png",
    )


@bentoml.service(
    name="svc_geometry_3d",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
@bentoml.asgi_app(rest_app)
class Geometry3DBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()

from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle
install_gpu_lifecycle(rest_app, "svc-geometry-3d")
