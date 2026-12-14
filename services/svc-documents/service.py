from __future__ import annotations

import bentoml
from fastapi import FastAPI
from fastapi.responses import Response

from pdf_fixtures import build_messy_invoice_and_demand_pdf
from pipeline import SUPPORTED_EXTENSIONS, run_document_extraction, validate_document
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)

rest_app = FastAPI(title="Model Rampage - Docling Document-to-Parquet Service")


def _capability_spec() -> CapabilitySpec:
    return CapabilitySpec(
        service_id="svc-documents",
        display_name="IBM Docling Document & Invoice Table-to-Parquet Extractor",
        domain="documents",
        models=["DocLayNet-v2", "TableFormer-Accurate", "RapidOCR"],
        licenses=["MIT", "Apache-2.0"],
        accepted_extensions=sorted(SUPPORTED_EXTENSIONS),
        hardware_bracket="gpu_pro_24gb",
        description=(
            "Extracts multi-page tables and structured Markdown from messy PDFs, DOCX files, "
            "and invoice images into typed Parquet artifacts ready for DuckDB, Chronos-3, and TabICLv2."
        ),
    )


@rest_app.get("/v1/capabilities", response_model=CapabilitySpec)
def http_capabilities() -> CapabilitySpec:
    return _capability_spec()


@rest_app.post("/v1/validate", response_model=ValidateResponse)
def http_validate(req: ValidateRequest) -> ValidateResponse:
    return validate_document(ArtifactStore(), req)


@rest_app.post("/v1/predict", response_model=PredictResponse)
def http_predict(req: PredictRequest) -> PredictResponse:
    return run_document_extraction(ArtifactStore(), req)


@rest_app.get("/v1/sample-pdf")
def http_sample_pdf() -> Response:
    return Response(
        content=build_messy_invoice_and_demand_pdf(),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="sample_q4_invoice_and_demand.pdf"'},
    )


@bentoml.service(
    name="svc_documents",
    resources={"gpu": 1},
    traffic={"timeout": 300},
)
@bentoml.asgi_app(rest_app)
class DocumentsBentoService:
    def __init__(self) -> None:
        self.store = ArtifactStore()

from rampage_contracts.gpu_lifecycle import install_gpu_lifecycle
install_gpu_lifecycle(rest_app, "svc-documents")
