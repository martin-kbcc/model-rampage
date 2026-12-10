from __future__ import annotations

import io

from fastapi.testclient import TestClient
import polars as pl
import torch

from pdf_fixtures import build_messy_invoice_and_demand_pdf
from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app


def test_gpu1_docling_extracts_typed_parquet_tables_from_messy_invoice_pdf() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()
    pdf_bytes = build_messy_invoice_and_demand_pdf()
    input_uri = store.upload_bytes(
        pdf_bytes,
        "golden/sample_q4_invoice_and_demand.pdf",
        content_type="application/pdf",
    )

    client = TestClient(rest_app)

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=input_uri).model_dump())
    assert val_resp.status_code == 200
    assert val_resp.json()["valid"] is True

    pred_req = PredictRequest(
        request_id="golden_doc_001",
        input_uri=input_uri,
        output_prefix="runs/golden_doc_001",
        hardware_bracket="gpu_pro_24gb",
    )
    pred_resp = client.post("/v1/predict", json=pred_req.model_dump())
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["status"] == "completed", body.get("error_message")

    summary = body["summary"]
    assert summary["domain"] == "documents"
    assert summary["page_count"] == 2
    assert summary["tables_extracted"] == 2

    primary_uri = body["output_artifact_uri"]
    assert primary_uri and primary_uri.endswith(".parquet")
    df_demand = pl.read_parquet(io.BytesIO(store.download_bytes(primary_uri)))
    print(f"\n[Docling Golden] Primary Parquet schema: {df_demand.schema} ({df_demand.height} rows)")

    assert df_demand.height == 30
    assert "demand" in df_demand.columns
    assert df_demand["demand"].dtype.is_numeric(), f"Expected numeric demand, got {df_demand['demand'].dtype}"
    assert "net_revenue" in df_demand.columns
    assert df_demand["net_revenue"].dtype.is_numeric(), "Expected $-formatted revenue to coerce to float!"
