from __future__ import annotations

import io
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import polars as pl
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.concierge.tools import ServiceRegistryClient
from app.config import GatewaySettings
from app.main import create_gateway_app
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    DocumentSummary,
    ExtractedTableInfo,
    PredictRequest,
    PredictResponse,
)


def _build_stub_documents_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-documents",
            display_name="IBM Docling Document Extractor",
            domain="documents",
            models=["TableFormer-Accurate"],
            licenses=["MIT"],
            accepted_extensions=[".pdf"],
            description="Docling service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        store = ArtifactStore()
        df = pl.DataFrame(
            {
                "date": ["2026-11-01", "2026-11-02", "2026-11-03"],
                "sku": ["SKU_ARABICA_1KG", "SKU_ARABICA_1KG", "SKU_ARABICA_1KG"],
                "demand": [160, 162, 196],
                "revenue": [2960.0, 2997.0, 3626.0],
            }
        )
        buf = io.BytesIO()
        df.write_parquet(buf)
        pq_uri = store.upload_bytes(buf.getvalue(), f"{req.output_prefix}/table_0.parquet")
        cv_uri = store.put_json(
            {"chart_type": "document_extraction", "tables_extracted": 1},
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=412.0,
            summary=DocumentSummary(
                model_used="IBM-Docling (Layout + TableFormer)",
                page_count=2,
                tables_extracted=1,
                primary_table_uri=pq_uri,
                primary_table_rows=3,
                primary_table_columns=["date", "sku", "demand", "revenue"],
                tables=[
                    ExtractedTableInfo(
                        table_index=0,
                        page_number=2,
                        row_count=3,
                        column_count=4,
                        columns=["date", "sku", "demand", "revenue"],
                        parquet_uri=pq_uri,
                    )
                ],
            ),
        )

    return stub


def _pdf_to_duckdb_chain_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_document_extraction" not in called:
        return ModelResponse(parts=[ToolCallPart(tool_name="run_document_extraction", args="{}")])
    if "query_dataset_sql" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="query_dataset_sql",
                    args=json.dumps(
                        {"sql_query": "SELECT SUM(demand) AS total_units, SUM(revenue) AS total_rev FROM dataset"}
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[TextPart(content="Extracted 1 table via Docling and queried via DuckDB: 518 total units ($9,583.00).")]
    )


def test_pdf_upload_docling_extraction_promotes_parquet_for_duckdb_sql() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-documents": httpx.ASGITransport(app=_build_stub_documents_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_pdf_to_duckdb_chain_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    sample_resp = client.post("/v1/uploads/sample-pdf")
    assert sample_resp.status_code == 200
    pdf_uri = sample_resp.json()["artifact_uri"]
    assert pdf_uri.endswith(".pdf")
    assert sample_resp.json()["profile"]["suggested_domain"] == "documents"

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Extract the demand table from this invoice PDF and sum the total units and revenue.",
            "artifact_uri": pdf_uri,
        },
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert "518 total units" in body["reply"]
    assert body["active_artifact_uri"].endswith("table_0.parquet")
    print("\n[PDF -> Docling -> Parquet Promotion -> DuckDB SQL] Multi-model chain PASSED!")
