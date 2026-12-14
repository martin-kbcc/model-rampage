from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
from PIL import Image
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


def _make_stub_gpu_specialist(service_id: str, *, initial_resident: bool, last_active_s: float) -> FastAPI:
    stub = FastAPI()
    state = {
        "resident": initial_resident,
        "reserved_mb": 1450.0 if initial_resident else 0.0,
        "offload_count": 0,
        "saw_local_nvme_file_uri": False,
    }

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id=service_id,
            display_name=service_id,
            domain="segmentation",
            models=["Grounded-SAM-2.1"],
            licenses=["Apache-2.0"],
            accepted_extensions=[".png"],
            description="stub",
        )

    @stub.get("/v1/health")
    def health() -> dict:
        return {
            "service_id": service_id,
            "status": "ok",
            "pid": 12345,
            "residency_state": "gpu_resident" if state["resident"] else "offloaded",
            "active_requests": 0,
            "total_predictions": 3 if state["resident"] else 0,
            "offload_count": state["offload_count"],
            "last_active_epoch_s": last_active_s,
            "torch_allocated_mb": state["reserved_mb"] * 0.85,
            "torch_reserved_mb": state["reserved_mb"],
        }

    @stub.post("/v1/offload")
    def offload() -> dict:
        freed = state["reserved_mb"]
        state["resident"] = False
        state["reserved_mb"] = 0.0
        state["offload_count"] += 1
        return {
            "service_id": service_id,
            "offloaded": True,
            "freed_mb": freed,
            "torch_allocated_mb": 0.0,
            "torch_reserved_mb": 0.0,
        }

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        # Verify worker reads directly from local NVMe file:///tmp/rampage_nvme_cache/...!
        assert req.input_uri.startswith("file:///tmp/rampage_nvme_cache/"), req.input_uri
        state["saw_local_nvme_file_uri"] = True
        state["resident"] = True
        state["reserved_mb"] = 1100.0

        store = ArtifactStore()
        raw_png = store.download_bytes(req.input_uri)
        img = Image.open(io.BytesIO(raw_png))
        # Encode synthetic count from image width/seed marker pixel
        px0 = img.getpixel((0, 0))[0]
        count = int(px0)
        src_uri = store.upload_bytes(raw_png, f"{req.output_prefix}/overlay.png", content_type="image/png")
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=src_uri,
            execution_time_ms=14.5,
            summary=VisionSegmentationSummary(
                model_used="Grounded SAM 2.1",
                prompts=["orange", "green apple"],
                total_instances=count,
                class_counts={"orange": max(0, count - 2), "green apple": min(2, count)},
                total_coverage_pct=round(count * 1.4, 2),
                box_threshold=0.28,
                source_image_uri=src_uri,
                mask_rgba_uri=src_uri,
                overlay_png_uri=src_uri,
            ),
        )

    stub.state.test_tracker = state
    return stub


def _build_12frame_test_zip() -> bytes:
    buf = io.BytesIO()
    counts = [10, 11, 2, 9, 12, 1, 10, 11, 18, 9, 10, 11]  # 3 anomalies: 2, 1, and 18!
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, cnt in enumerate(counts, start=1):
            img = Image.new("RGB", (64, 64), color=(cnt, 120, 40))
            ib = io.BytesIO()
            img.save(ib, format="PNG")
            zf.writestr(f"frame_{idx:03d}.png", ib.getvalue())
    return buf.getvalue()


def _batch_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_batch_inference" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_batch_inference",
                    args=json.dumps({"service_id": "svc-vision-segment", "prompts": ["orange", "green apple"]}),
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
                            "sql_query": "SELECT filename, total_instances FROM dataset WHERE total_instances < 5 OR total_instances > 15 ORDER BY item_idx"
                        }
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[
            TextPart(
                content="Batch NVMe run scored 12 frames; SQL found 3 anomalous frames: frame_003.png (2), frame_006.png (1), frame_009.png (18)."
            )
        ]
    )


def test_vram_lru_offload_nvme_s5cmd_prestage_and_batch_to_duckdb_sql() -> None:
    settings = GatewaySettings()
    services = settings.load_services()

    idle_eo_stub = _make_stub_gpu_specialist("svc-eo-spectral", initial_resident=True, last_active_s=100.0)
    seg_stub = _make_stub_gpu_specialist("svc-vision-segment", initial_resident=False, last_active_s=200.0)

    transports = {
        "svc-eo-spectral": httpx.ASGITransport(app=idle_eo_stub),
        "svc-vision-segment": httpx.ASGITransport(app=seg_stub),
    }

    gateway = create_gateway_app(
        custom_model=FunctionModel(_batch_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    # 1. Verify /v1/mlops/vram snapshot & explicit idle VRAM reclaim
    vram_snap = client.get("/v1/mlops/vram")
    assert vram_snap.status_code == 200
    eo_entry = next(s for s in vram_snap.json()["services"] if s["service_id"] == "svc-eo-spectral")
    assert eo_entry["residency_state"] == "gpu_resident"

    reclaim = client.post("/v1/mlops/vram/reclaim")
    assert reclaim.status_code == 200
    assert "svc-eo-spectral" in reclaim.json()["evicted_services"]
    assert idle_eo_stub.state.test_tracker["offload_count"] == 1

    # 2. Upload 12-image .zip archive and verify profiler detects suggested_domain == "batch"
    zip_bytes = _build_12frame_test_zip()
    up_resp = client.post(
        "/v1/datasets/upload",
        files={"file": ("conveyor_12frames.zip", zip_bytes, "application/zip")},
        data={"display_name": "Conveyor 12-Frame Test", "slug": "conveyor_12frames_test"},
    )
    assert up_resp.status_code == 200, up_resp.text
    ds = up_resp.json()
    assert ds["modality"] == "batch"

    # 3. Run /v1/jobs synchronous batch job -> verify s5cmd/NVMe pre-stage, then re-run to verify 0ms NVMe CACHE HIT!
    job1 = client.post(
        "/v1/jobs",
        json={
            "input_uri": ds["active_uri"],
            "service_id": "svc-vision-segment",
            "parameters": {"prompts": ["orange", "green apple"]},
            "wait_for_completion": True,
        },
    ).json()
    assert job1["status"] == "completed", job1
    assert job1["staging_mode"] in {"nvme_s5cmd_copy", "nvme_boto3_copy", "nvme_cache_hit"}
    assert job1["completed_items"] == 12
    assert seg_stub.state.test_tracker["saw_local_nvme_file_uri"] is True

    job2 = client.post(
        "/v1/jobs",
        json={
            "input_uri": ds["active_uri"],
            "service_id": "svc-vision-segment",
            "parameters": {"prompts": ["orange", "green apple"]},
            "wait_for_completion": True,
        },
    ).json()
    assert job2["status"] == "completed"
    assert job2["nvme_cache_hit"] is True

    # 4. Run Workbench Concierge chain: @conveyor_12frames_test -> run_batch_inference -> batch_predictions.parquet -> DuckDB SQL!
    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Batch-score all images in @conveyor_12frames_test and query frames with <5 or >15 objects via SQL.",
        },
    )
    assert chat_resp.status_code == 200, chat_resp.text
    body = chat_resp.json()
    assert "frame_003.png" in body["reply"]
    assert body["active_output_uri"].endswith("batch_predictions.parquet")

    client.delete(f"/v1/datasets/{ds['dataset_id']}")
    print(
        f"\n[Phase 7 MLOps] LRU VRAM Reclaim + {job1['staging_mode']} -> NVMe Cache Hit + Batch-to-Parquet DuckDB SQL PASSED!"
    )
