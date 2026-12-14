from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from pipeline import SUPPORTED_EXTENSIONS, run_hybrid_citation_rag, validate_rag_input
from rag_fixtures import build_enterprise_knowledge_pack_zip
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)
from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle

rest_app = FastAPI(title="Model Rampage - Private Hybrid BM25 + Qwen3 Embedding & Reranker Citation RAG Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-rag",
        display_name="Private Hybrid BM25 + Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B Citation RAG Engine",
        domain="rag",
        models=["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Reranker-0.6B", "Okapi-BM25-RRF"],
        licenses=["Apache-2.0"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Indexes private company contracts, SOP manuals, Docling PDF tables, Whisper call transcripts, "
            "and My Data collections locally via Hybrid BM25 + Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B, "
            "returning grounded answers with exact verbatim character-offset citations into rag_citations.parquet."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_rag_input(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_hybrid_citation_rag(ArtifactStore(), req)


@rest_app.get("/v1/sample-rag")
def http_sample_rag() -> Response:
    return Response(
        content=build_enterprise_knowledge_pack_zip(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="sample_enterprise_knowledge_pack.zip"'},
    )


install_gpu_lifecycle(rest_app, "svc-rag")


@bentoml.service(
    name="svc_rag",
    resources={"gpu": 1},
    traffic={"timeout": 180},
)
@bentoml.asgi_app(rest_app)
class PrivateCitationRagBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()
