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
    EoSpectralSummary,
    PredictRequest,
    PredictResponse,
    SpectralBandShift,
)


def _build_stub_eo_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-eo-spectral",
            display_name="NASA/IBM Prithvi-EO-2.0 Engine",
            domain="eo_spectral",
            models=["ibm-nasa-geospatial/Prithvi-EO-2.0-300M"],
            licenses=["Apache-2.0"],
            accepted_extensions=[".tif", ".tiff", ".npz", ".npy"],
            description="Multispectral EO service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        assert req.input_uri.startswith("s3://") and req.input_uri.endswith(".tif")
        store = ArtifactStore()
        df = pl.DataFrame(
            {
                "patch_id": [1, 2, 3],
                "area_ha": [140.0, 128.5, 90.0],
                "prithvi_divergence": [1.42, 1.31, 0.14],
                "is_changed": [True, True, False],
                "nbr": [-0.54, -0.49, 0.62],
                "delta_nbr": [1.15, 1.09, 0.01],
            }
        )
        pq_buf = io.BytesIO()
        df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/eo_patches.parquet")

        cv_uri = store.put_json(
            {
                "chart_type": "eo_spectral",
                "changed_area_ha": 268.5,
                "band_shifts": [],
                "divergence_grid": [],
            },
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=98.0,
            summary=EoSpectralSummary(
                model_used="NASA/IBM Prithvi-EO-2.0-300M (6-Band 16-Bit ViT-L)",
                inference_mode="4-Pass Spatiotemporal Counterfactual (t1..t3 → t4)",
                num_bands=6,
                num_timestamps=4,
                image_width=224,
                image_height=224,
                peak_divergence_sigma=1.42,
                changed_area_pct=5.95,
                changed_area_ha=268.5,
                dominant_divergent_band="SWIR 2 (B12)",
                patches_parquet_uri=pq_uri,
                band_shifts=[
                    SpectralBandShift(
                        band_code="B12",
                        band_name="SWIR 2 (B12)",
                        wavelength_nm=2190,
                        mean_divergence_sigma=2.34,
                        hotspot_observed_refl=3520.0,
                        hotspot_predicted_refl=845.0,
                    )
                ],
            ),
        )

    return stub


def _eo_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_multispectral_eo_analysis" not in called:
        return ModelResponse(parts=[ToolCallPart(tool_name="run_multispectral_eo_analysis", args="{}")])
    if "query_dataset_sql" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="query_dataset_sql",
                    args=json.dumps(
                        {"sql_query": "SELECT ROUND(SUM(area_ha), 1) AS total_burned_ha, ROUND(AVG(delta_nbr), 3) AS mean_dnbr FROM dataset WHERE is_changed"}
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[TextPart(content="Prithvi-EO-2.0 detected 268.5 ha of SWIR2/NIR burn disturbance (mean dNBR = 1.120).")]
    )


def test_16bit_hls_tiff_prithvi_chains_into_duckdb_hectare_sql() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-eo-spectral": httpx.ASGITransport(app=_build_stub_eo_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_eo_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    up_resp = client.post("/v1/uploads/sample-eo")
    assert up_resp.status_code == 200
    assert up_resp.json()["profile"]["suggested_domain"] == "eo_spectral"

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Analyze this 4-pass 16-bit HLS satellite tensor with Prithvi-EO-2.0 and query total disturbed hectares via SQL.",
            "artifact_uri": up_resp.json()["artifact_uri"],
        },
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert "268.5 ha" in body["reply"]
    assert body["active_output_uri"].endswith("eo_patches.parquet")
    print("\n[16-Bit 4-Pass HLS GeoTIFF -> NASA/IBM Prithvi-EO-2.0 -> eo_patches.parquet -> DuckDB SQL] Chain PASSED!")
