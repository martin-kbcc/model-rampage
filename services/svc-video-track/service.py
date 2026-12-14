from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from pipeline import SUPPORTED_EXTENSIONS, run_video_tracking, validate_video_input
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)
from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle
from video_fixtures import build_conveyor_tracking_mp4

rest_app = FastAPI(title="Model Rampage - Multi-Object Video Tracking, Line-Crossing & Dwell Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-video-track",
        display_name="Grounding DINO + SAM 2.1 + ByteTrack Video Throughput & Dwell Engine",
        domain="video",
        models=["IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-base-plus", "ByteTrack-Kalman"],
        licenses=["Apache-2.0"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Tracks any open-vocabulary objects across .mp4/.mov/.webm video clips with persistent IDs, "
            "virtual line-crossing throughput counts, ROI zone dwell-time bottleneck alerts, H.264 "
            "annotated MP4 playback, and video_tracks.parquet SQL export."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_video_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_video_tracking(ArtifactStore(), req)


@rest_app.get("/v1/sample-video")
def http_sample_video() -> Response:
    return Response(
        content=build_conveyor_tracking_mp4(num_frames=36, fps=12, seed=42),
        media_type="video/mp4",
        headers={"Content-Disposition": 'attachment; filename="sample_conveyor_throughput.mp4"'},
    )


install_gpu_lifecycle(rest_app, "svc-video-track")


@bentoml.service(
    name="svc_video_track",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
@bentoml.asgi_app(rest_app)
class VideoTrackingBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()
