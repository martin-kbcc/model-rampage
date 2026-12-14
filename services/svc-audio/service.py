from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from audio_fixtures import build_industrial_incident_call_wav
from pipeline import SUPPORTED_EXTENSIONS, run_audio_intelligence, validate_audio_input
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)
from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle

rest_app = FastAPI(title="Model Rampage - Multilingual Speech Diarization & Acoustic Anomaly Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-audio",
        display_name="Whisper-Large-v3-Turbo + LAION CLAP Speech & Acoustic Engine",
        domain="audio",
        models=["openai/whisper-large-v3-turbo", "laion/clap-htsat-unfused"],
        licenses=["MIT", "Apache-2.0"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Transcribes 99-language customer calls and field recordings with speaker diarization via "
            "Whisper-Large-v3-Turbo while scoring sliding acoustic windows via LAION CLAP for zero-shot "
            "equipment sound faults, alarms, leaks, and distress events into audio_events.parquet."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_audio_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_audio_intelligence(ArtifactStore(), req)


@rest_app.get("/v1/sample-audio")
def http_sample_audio() -> Response:
    return Response(
        content=build_industrial_incident_call_wav(inject_acoustic_fault=True, seed=42),
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="sample_turbine_incident_call.wav"'},
    )


install_gpu_lifecycle(rest_app, "svc-audio")


@bentoml.service(
    name="svc_audio",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
@bentoml.asgi_app(rest_app)
class AudioIntelligenceBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()
