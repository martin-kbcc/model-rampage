from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from eo_fixtures import build_multitemporal_hls_burn_scar_tiff
from pipeline import SUPPORTED_EXTENSIONS, run_eo_spectral_analysis, validate_eo_input
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)

rest_app = FastAPI(title="Model Rampage - NASA/IBM Prithvi-EO-2.0 Multispectral Satellite Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-eo-spectral",
        display_name="NASA/IBM Prithvi-EO-2.0 16-Bit Multispectral Satellite Engine",
        domain="eo_spectral",
        models=["ibm-nasa-geospatial/Prithvi-EO-2.0-300M"],
        licenses=["Apache-2.0"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Ingests 16-bit 6-band HLS / Sentinel-2 multispectral GeoTIFF & NPZ tensors (Blue, Green, Red, "
            "Narrow NIR, SWIR 1, SWIR 2) across 1-4 satellite passes for zero-shot spatiotemporal counterfactual "
            "change detection, infrared spectral attribution, and hectare-level Parquet analytics."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_eo_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_eo_spectral_analysis(ArtifactStore(), req)


@rest_app.get("/v1/sample-tiff")
def http_sample_tiff() -> Response:
    return Response(
        content=build_multitemporal_hls_burn_scar_tiff(),
        media_type="image/tiff",
        headers={"Content-Disposition": 'attachment; filename="sample_hls_6band_4pass_burn_scar.tif"'},
    )


@bentoml.service(
    name="svc_eo_spectral",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
@bentoml.asgi_app(rest_app)
class EoSpectralBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()

from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle
install_gpu_lifecycle(rest_app, "svc-eo-spectral")
