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
    TrackedObjectItem,
    VideoTrackingSummary,
)


def _build_stub_video_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-video-track",
            display_name="Grounding DINO + SAM 2.1 + ByteTrack",
            domain="video",
            models=["IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-base-plus"],
            licenses=["Apache-2.0"],
            accepted_extensions=[".mp4", ".mov", ".avi", ".mkv", ".webm"],
            description="Video object tracking & line-crossing service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        assert req.input_uri.startswith("s3://") and req.input_uri.endswith(".mp4")
        store = ArtifactStore()
        df = pl.DataFrame(
            {
                "track_id": [1, 2, 3, 4, 5],
                "label": ["orange", "green apple", "orange", "green apple", "orange"],
                "frames_seen": [19, 19, 19, 19, 19],
                "first_seen_s": [0.0, 0.0, 0.0, 0.0, 0.0],
                "last_seen_s": [2.92, 2.92, 2.92, 2.92, 2.92],
                "duration_s": [3.0, 3.0, 3.0, 3.0, 3.0],
                "crossed_line": [True, True, True, False, True],
                "crossing_direction": ["left_to_right", "left_to_right", "left_to_right", "none", "left_to_right"],
                "crossing_time_s": [1.45, 1.38, 1.52, -1.0, 1.32],
                "zone_dwell_s": [1.31, 1.29, 1.33, 2.92, 1.28],
                "is_high_dwell": [False, False, False, True, False],
                "avg_speed_px_s": [134.0, 131.5, 135.2, 4.1, 129.0],
                "mean_confidence": [0.68, 0.64, 0.71, 0.66, 0.69],
                "mean_area_pct": [1.24, 1.28, 1.31, 1.30, 1.19],
            }
        )
        pq_buf = io.BytesIO()
        df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/video_tracks.parquet")
        cv_uri = store.put_json(
            {"chart_type": "video_tracking", "tracks": [], "occupancy_timeline": []},
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=210.0,
            summary=VideoTrackingSummary(
                model_used="Grounding DINO + SAM 2.1 + ByteTrack",
                prompts=["orange", "green apple"],
                duration_s=3.0,
                fps=12.0,
                total_frames=36,
                analyzed_frames=19,
                frame_width=480,
                frame_height=360,
                unique_tracks_total=5,
                class_track_counts={"orange": 3, "green apple": 2},
                line_crossings_total=4,
                line_crossings_by_direction={"left_to_right": 4},
                high_dwell_track_count=1,
                max_zone_dwell_s=2.92,
                peak_concurrent_objects=5,
                annotated_video_uri=req.input_uri,
                tracks_parquet_uri=pq_uri,
                top_tracks=[
                    TrackedObjectItem(
                        track_id=4,
                        label="green apple",
                        frames_seen=19,
                        first_seen_s=0.0,
                        last_seen_s=2.92,
                        duration_s=3.0,
                        crossed_line=False,
                        crossing_direction="none",
                        zone_dwell_s=2.92,
                        is_high_dwell=True,
                        avg_speed_px_s=4.1,
                        mean_confidence=0.66,
                        mean_area_pct=1.30,
                    )
                ],
            ),
        )

    return stub


def _video_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_video_tracking" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_video_tracking",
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
                        {
                            "sql_query": "SELECT track_id, label, zone_dwell_s, avg_speed_px_s FROM dataset WHERE is_high_dwell ORDER BY zone_dwell_s DESC"
                        }
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[
            TextPart(
                content="Tracked 5 unique fruits with 4 left-to-right gate crossings; SQL isolated Track #4 (green apple) stalled for 2.92s at 4.1 px/s."
            )
        ]
    )


def test_video_mp4_tracking_range_stream_and_duckdb_sql_chain() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-video-track": httpx.ASGITransport(app=_build_stub_video_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_video_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    up_resp = client.post("/v1/uploads/sample-video")
    assert up_resp.status_code == 200
    mp4_uri = up_resp.json()["artifact_uri"]
    assert up_resp.json()["profile"]["suggested_domain"] == "video"

    # Verify HTTP 206 Partial Content Range streaming for HTML5 <video> scrubbing
    range_resp = client.get(
        "/v1/artifacts/raw",
        params={"uri": mp4_uri},
        headers={"Range": "bytes=0-63"},
    )
    assert range_resp.status_code == 206
    assert range_resp.headers["content-type"].startswith("video/mp4")
    assert len(range_resp.content) == 64

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Track all oranges and green apples in this conveyor video, count gate crossings, and query any jammed high-dwell items via SQL.",
            "artifact_uri": mp4_uri,
        },
    )
    assert chat_resp.status_code == 200, chat_resp.text
    body = chat_resp.json()
    assert "Track #4" in body["reply"]
    assert body["active_output_uri"].endswith("video_tracks.parquet")
    print("\n[Video MP4 -> Grounding DINO + SAM 2.1 + ByteTrack -> video_tracks.parquet -> DuckDB SQL] Chain PASSED!")
