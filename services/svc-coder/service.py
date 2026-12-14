from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from coder_fixtures import build_sample_buggy_repo_zip
from gpu1_engine import (
     HARDWARE_PROFILES,
    is_local_coder_engine_awake,
    offload_local_coder_engine,
    query_physical_gpu1_vram_mib,
    resolve_coder_profile,
)
from pipeline import SUPPORTED_EXTENSIONS, run_code_engineering_studio, validate_coder_input
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)
from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle

rest_app = FastAPI(title="Model Rampage - Private Hardware-Tiered Software & Data Engineering Studio")


def _capability_spec() -> CapabilitySpec:
    prof = resolve_coder_profile()
    return CapabilitySpec(
        service_id="svc-coder",
        display_name="Qwen3-Coder-30B-A3B 4-bit Private Software & Data Engineering Studio",
        domain="coding",
        models=[
            prof["model_id"],
            "Qwen/Qwen3-Coder-Next-FP8 (1-var 80B upgrade)",
            "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8 (1-var 480B upgrade)",
        ],
        licenses=["Apache-2.0"],
        accepted_extensions=SUPPORTED_EXTENSIONS,
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Indexes multi-file .zip repositories and source code locally, generates multi-file patches via "
            "4-bit Qwen3-Coder-30B-A3B-Instruct on GPU-1 (with automatic peer VRAM offload and 1-var upgrades "
            "to 80B/480B), and verifies fixes in an isolated AST + pytest sandbox."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.get("/v1/coder-profiles")
def http_coder_profiles() -> dict:
    return {
        "active": resolve_coder_profile(),
        "available_profiles": HARDWARE_PROFILES,
        "engine_awake": is_local_coder_engine_awake(),
    }


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_coder_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_code_engineering_studio(ArtifactStore(), req)


@rest_app.get("/v1/sample-coder")
def http_sample_coder() -> Response:
    return Response(
        content=build_sample_buggy_repo_zip(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="sample_buggy_revenue_etl_repo.zip"'},
    )


# Install standard lifecycle endpoints first, then wrap /v1/offload so GPU-1 vLLM container sleeps/stops too!
install_gpu_lifecycle(rest_app, "svc-coder")

_orig_routes = list(rest_app.router.routes)
rest_app.router.routes = [
    r for r in _orig_routes if getattr(r, "path", None) not in {"/v1/offload", "/v1/health"}
]


@rest_app.get("/v1/health")
def http_coder_health() -> dict:
    used_mib, free_mib, total_mib = query_physical_gpu1_vram_mib()
    awake = is_local_coder_engine_awake()
    prof = resolve_coder_profile()
    return {
        "service_id": "svc-coder",
        "status": "ok",
        "online": True,
        "models_loaded": awake,
        "active_model": prof["model_id"],
        "hardware_profile": prof["profile_label"],
        "gpu_allocated_mb": round(used_mib if awake else 0.0, 2),
        "gpu_reserved_mb": round(used_mib if awake else 0.0, 2),
        "gpu_free_mb": round(free_mib, 2),
        "gpu_total_mb": round(total_mib, 2),
    }


@rest_app.post("/v1/offload")
def http_coder_offload() -> dict:
    res = offload_local_coder_engine()
    return {
        "service_id": "svc-coder",
        "offloaded": True,
        **res,
    }


@bentoml.service(
    name="svc_coder",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
@bentoml.asgi_app(rest_app)
class PrivateCodeStudioBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()
