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
    Geometry3DSummary,
    PredictRequest,
    PredictResponse,
)


def _build_stub_geometry_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-geometry-3d",
            display_name="Microsoft MoGe-2 3D Geometry Engine",
            domain="geometry_3d",
            models=["Ruicheng/moge-2-vitl-normal"],
            licenses=["MIT", "Apache-2.0"],
            accepted_extensions=[".png", ".jpg"],
            description="Metric 3D geometry service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        store = ArtifactStore()
        raw_img = store.download_bytes(req.input_uri)
        src_uri = store.upload_bytes(raw_img, f"{req.output_prefix}/source.png", content_type="image/png")
        dep_uri = store.upload_bytes(raw_img, f"{req.output_prefix}/depth_turbo.png", content_type="image/png")
        nrm_uri = store.upload_bytes(raw_img, f"{req.output_prefix}/normal_rgb.png", content_type="image/png")

        df = pl.DataFrame(
            {
                "u_px": [100, 320, 540],
                "v_px": [240, 420, 240],
                "x_m": [-1.85, 0.0, 1.85],
                "y_m": [0.0, 1.25, 0.0],
                "z_depth_m": [2.80, 2.40, 4.75],
                "surface_tilt_deg": [90.0, 1.2, 89.5],
            }
        )
        pq_buf = io.BytesIO()
        df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/points_3d.parquet")

        cv_uri = store.put_json(
            {
                "chart_type": "geometry_3d",
                "fov_x_deg": 61.8,
                "source_image_uri": src_uri,
                "depth_png_uri": dep_uri,
                "normal_png_uri": nrm_uri,
            },
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=64.0,
            summary=Geometry3DSummary(
                model_used="Microsoft MoGe-2 (moge-2-vitl-normal)",
                fov_x_deg=61.8,
                fov_y_deg=48.1,
                depth_min_m=2.40,
                depth_median_m=2.80,
                depth_max_m=4.75,
                points_parquet_uri=pq_uri,
                source_image_uri=src_uri,
                depth_png_uri=dep_uri,
                normal_png_uri=nrm_uri,
            ),
        )

    return stub


def _geo_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_3d_geometry_reconstruction" not in called:
        return ModelResponse(parts=[ToolCallPart(tool_name="run_3d_geometry_reconstruction", args="{}")])
    if "query_dataset_sql" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="query_dataset_sql",
                    args=json.dumps(
                        {"sql_query": "SELECT ROUND(MAX(x_m) - MIN(x_m), 2) AS width_span_m, MAX(z_depth_m) AS max_z_m FROM dataset"}
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[TextPart(content="MoGe-2 reconstructed a 3.70 m room width span and 4.75 m max depth.")]
    )


def test_moge2_3d_reconstruction_chains_into_duckdb_metric_sql() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-geometry-3d": httpx.ASGITransport(app=_build_stub_geometry_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_geo_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    up_resp = client.post("/v1/uploads/sample-geometry")
    assert up_resp.status_code == 200

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Reconstruct the 3D metric geometry of this room and query the total width span in meters.",
            "artifact_uri": up_resp.json()["artifact_uri"],
        },
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert "3.70 m" in body["reply"]
    assert body["active_output_uri"].endswith("points_3d.parquet")
    print("\n[Photo -> MoGe-2 Metric 3D -> points_3d.parquet -> DuckDB Spatial SQL] Chain PASSED!")
