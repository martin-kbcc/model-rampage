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
    PredictRequest,
    PredictResponse,
    VisionSegmentationSummary,
)


def _build_stub_segment_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-vision-segment",
            display_name="Grounded SAM 2.1 Counter & Metrology",
            domain="segmentation",
            models=["grounding-dino-base", "sam2.1-hiera-small"],
            licenses=["Apache-2.0"],
            accepted_extensions=[".png", ".jpg"],
            description="Segmentation service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        store = ArtifactStore()
        raw_img = store.download_bytes(req.input_uri)
        src_uri = store.upload_bytes(raw_img, f"{req.output_prefix}/source.png", content_type="image/png")
        rgba_uri = store.upload_bytes(raw_img, f"{req.output_prefix}/mask_rgba.png", content_type="image/png")

        df = pl.DataFrame(
            {
                "instance_id": [1, 2, 3],
                "label": ["orange", "orange", "green apple"],
                "confidence": [0.89, 0.86, 0.91],
                "sam_iou": [0.97, 0.96, 0.98],
                "area_px": [2100, 1900, 2400],
                "area_pct": [0.51, 0.46, 0.59],
            }
        )
        pq_buf = io.BytesIO()
        df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/instances.parquet")

        cv_uri = store.put_json(
            {
                "chart_type": "vision_segmentation",
                "total_instances": 3,
                "source_image_uri": src_uri,
                "mask_rgba_uri": rgba_uri,
                "instances": [],
            },
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=220.5,
            summary=VisionSegmentationSummary(
                model_used="Grounded SAM 2.1",
                prompts=["orange", "green apple"],
                total_instances=3,
                class_counts={"orange": 2, "green apple": 1},
                total_coverage_pct=1.56,
                instances_parquet_uri=pq_uri,
                source_image_uri=src_uri,
                mask_rgba_uri=rgba_uri,
            ),
        )

    return stub


def _segment_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_visual_segmentation" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_visual_segmentation",
                    args=json.dumps({"prompts": ["orange", "green apple"]}),
                )
            ]
        )
    if "query_dataset_sql" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="query_dataset_sql",
                    args=json.dumps(
                        {"sql_query": "SELECT label, COUNT(*) AS cnt, AVG(area_px) AS avg_area FROM dataset GROUP BY label ORDER BY cnt DESC"}
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[TextPart(content="Counted 2 oranges (avg 2000 px²) and 1 green apple (2400 px²) via Grounded SAM 2.1 + DuckDB SQL.")]
    )


def test_grounded_sam2_segmentation_chains_into_duckdb_sql_metrology() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-vision-segment": httpx.ASGITransport(app=_build_stub_segment_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_segment_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    up_resp = client.post("/v1/uploads/sample-segment")
    assert up_resp.status_code == 200

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Count every orange and green apple and summarize average area per class with SQL.",
            "artifact_uri": up_resp.json()["artifact_uri"],
        },
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert "avg 2000 px²" in body["reply"]
    assert body["active_output_uri"].endswith("instances.parquet")
    print("\n[Image -> Grounded SAM 2.1 -> instances.parquet -> DuckDB SQL] Metrology chain PASSED!")
