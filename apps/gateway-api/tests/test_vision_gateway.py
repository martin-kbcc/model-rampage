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
    DefectRegion,
    PredictRequest,
    PredictResponse,
    VisionAnomalySummary,
)


def _build_stub_vision_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-vision-anomaly",
            display_name="Anomalib WinCLIP Zero-Shot Detector",
            domain="vision",
            models=["Anomalib-WinCLIP"],
            licenses=["Apache-2.0"],
            accepted_extensions=[".png", ".jpg"],
            description="Vision anomaly service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        store = ArtifactStore()
        raw_img = store.download_bytes(req.input_uri)
        src_uri = store.upload_bytes(raw_img, f"{req.output_prefix}/source.png", content_type="image/png")
        rgba_uri = store.upload_bytes(raw_img, f"{req.output_prefix}/heatmap_rgba.png", content_type="image/png")

        pq_buf = io.BytesIO()
        pl.DataFrame(
            {"region_id": [1], "x": [319], "y": [123], "width": [108], "height": [95], "peak_score": [1.0]}
        ).write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/defect_regions.parquet")

        cv_uri = store.put_json(
            {
                "chart_type": "vision_anomaly",
                "anomaly_score": 1.0,
                "source_image_uri": src_uri,
                "heatmap_rgba_uri": rgba_uri,
            },
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=85.4,
            summary=VisionAnomalySummary(
                model_used="Anomalib 2.9.0 WinCLIP (ViT-B/16+240)",
                object_name="printed circuit board",
                anomaly_score=1.0,
                threshold=0.50,
                is_anomalous=True,
                defect_coverage_pct=2.45,
                defect_regions_count=1,
                regions=[
                    DefectRegion(
                        region_id=1,
                        bbox=[319, 123, 108, 95],
                        peak_score=1.0,
                        mean_score=0.78,
                        area_pct=2.45,
                        centroid=[375, 175],
                    )
                ],
                source_image_uri=src_uri,
                heatmap_rgba_uri=rgba_uri,
            ),
        )

    return stub


def _vision_concierge_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_visual_anomaly_inspection" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_visual_anomaly_inspection",
                    args=json.dumps({"object_name": "printed circuit board", "defect_description": "thermal burn"}),
                )
            ]
        )
    return ModelResponse(
        parts=[TextPart(content="Anomalib WinCLIP detected 1 defect hotspot (score 1.0) centered at (375, 175).")]
    )


def test_vision_sample_upload_concierge_dispatch_and_raw_image_proxy() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-vision-anomaly": httpx.ASGITransport(app=_build_stub_vision_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_vision_concierge_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    up_resp = client.post("/v1/uploads/sample-vision")
    assert up_resp.status_code == 200
    up_body = up_resp.json()
    assert up_body["profile"]["suggested_domain"] == "vision"

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Inspect this PCB for burn marks or copper scratches.",
            "artifact_uri": up_body["artifact_uri"],
        },
    )
    assert chat_resp.status_code == 200
    c_body = chat_resp.json()
    assert "(375, 175)" in c_body["reply"]

    canvas = client.get("/v1/artifacts/canvas", params={"uri": c_body["active_canvas_uri"]}).json()
    assert canvas["chart_type"] == "vision_anomaly"

    raw_png = client.get("/v1/artifacts/raw", params={"uri": canvas["heatmap_rgba_uri"]})
    assert raw_png.status_code == 200
    assert raw_png.headers["content-type"] == "image/png"
    assert raw_png.content[:8] == b"\x89PNG\r\n\x1a\n"
    print("\n[Vision Gateway E2E] Sample PCB -> Anomalib Concierge -> Raw PNG Proxy -> Canvas JSON PASSED!")
