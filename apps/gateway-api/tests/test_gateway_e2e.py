from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.concierge.tools import ServiceRegistryClient
from app.config import GatewaySettings
from app.main import create_gateway_app
from rampage_contracts import (
    ArtifactStore,
    BacktestMetrics,
    CapabilitySpec,
    ForecastSummary,
    PredictRequest,
    PredictResponse,
)


def _build_stub_forecast_asgi() -> FastAPI:
    """Simulates independent svc-forecasting over HTTP so Layer 3 tests cleanly in total isolation."""
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-forecasting",
            display_name="Chronos-3 Zero-Shot Time-Series Forecaster",
            domain="forecasting",
            models=["amazon/chronos-3-base"],
            licenses=["Apache-2.0"],
            accepted_extensions=[".csv", ".parquet"],
            description="Chronos-3 service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        import io
        import polars as pl

        store = ArtifactStore()
        df = pl.DataFrame(
            {
                "sku": ["SKU_A", "SKU_A"],
                "date": ["2026-12-10", "2026-12-11"],
                "p10": [95.0, 98.0],
                "p50": [110.0, 115.0],
                "p90": [125.0, 132.0],
            }
        )
        buf = io.BytesIO()
        df.write_parquet(buf)
        pq_uri = store.upload_bytes(buf.getvalue(), f"{req.output_prefix}/forecast.parquet")
        cv_uri = store.put_json(
            {"chart_type": "forecast_fan", "horizon": req.parameters.get("horizon", 7)},
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=145.2,
            summary=ForecastSummary(
                model_used="amazon/chronos-3-base",
                series_count=1,
                horizon=int(req.parameters.get("horizon", 7)),
                frequency="D",
                context_note_applied=req.context_notes,
                backtest=BacktestMetrics(
                    metric_name="MASE",
                    specialist_score=0.41,
                    baseline_name="SeasonalNaive(m=7)",
                    baseline_score=1.22,
                    relative_improvement_pct=66.39,
                ),
                peak_timestamp="2026-12-11T00:00:00",
                peak_median_value=115.0,
                avg_p10_p90_band_width=32.0,
            ),
        )

    return stub


def _deterministic_concierge_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Drives PydanticAI through inspect_uploaded_dataset -> run_time_series_forecast -> grounded summary."""
    called_tools = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "inspect_uploaded_dataset" not in called_tools:
        return ModelResponse(parts=[ToolCallPart(tool_name="inspect_uploaded_dataset", args="{}")])
    if "run_time_series_forecast" not in called_tools:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_time_series_forecast",
                    args=json.dumps({"horizon": 7, "context_notes": "Holiday weekend promo"}),
                )
            ]
        )
    return ModelResponse(
        parts=[
            TextPart(
                content=(
                    "Chronos-3 completed your 7-day forecast with MASE 0.41 vs SeasonalNaive 1.22 "
                    "(+66.39% improvement), peaking at 115.0 on 2026-12-11. Check the Right-Pane Canvas!"
                )
            )
        ]
    )


def test_gateway_upload_polars_profile_concierge_and_excel_export() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-forecasting": httpx.ASGITransport(app=_build_stub_forecast_asgi())}
    reg_client = ServiceRegistryClient(services=services, transports=transports)

    gateway = create_gateway_app(
        custom_model=FunctionModel(_deterministic_concierge_llm),
        registry_client=reg_client,
    )
    client = TestClient(gateway)

    # 1. Direct upload CSV & verify instant Polars dataset profiler
    csv_data = "sku,date,demand\nSKU_A,2026-12-01,100\nSKU_A,2026-12-02,104\nSKU_A,2026-12-03,108\n"
    up_resp = client.post(
        "/v1/uploads/direct",
        files={"file": ("retail_demo.csv", csv_data.encode("utf-8"), "text/csv")},
    )
    assert up_resp.status_code == 200
    up_body = up_resp.json()
    artifact_uri = up_body["artifact_uri"]
    assert up_body["profile"]["row_count"] == 3
    assert up_body["profile"]["suggested_domain"] == "forecasting"

    # 2. Run Concierge Chat turn -> verifies PydanticAI inspects schema, calls svc-forecasting, and captures Canvas URI
    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Forecast the next 7 days considering our Holiday weekend promo.",
            "artifact_uri": artifact_uri,
        },
    )
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert "+66.39%" in chat_body["reply"]
    assert len(chat_body["tool_runs"]) == 1
    assert chat_body["active_canvas_uri"].startswith("s3://rampage-store/runs/")

    # 3. Verify Right-Pane Canvas JSON & Polars Parquet-to-CSV download endpoints
    canvas_resp = client.get("/v1/artifacts/canvas", params={"uri": chat_body["active_canvas_uri"]})
    assert canvas_resp.status_code == 200
    assert canvas_resp.json()["chart_type"] == "forecast_fan"

    csv_dl = client.get("/v1/artifacts/download-csv", params={"uri": chat_body["active_output_uri"]})
    assert csv_dl.status_code == 200
    assert "SKU_A,2026-12-10,95.0,110.0,125.0" in csv_dl.text
    print("\n[Gateway E2E] Upload -> Polars Profile -> PydanticAI Concierge -> Canvas JSON -> CSV Export PASSED!")
