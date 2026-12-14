from __future__ import annotations

import io

from fastapi.testclient import TestClient
import polars as pl
import torch

from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from segment_fixtures import build_dense_conveyor_count_png
from service import rest_app


def test_gpu1_grounded_sam2_counts_and_measures_30_dense_conveyor_objects() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()

    img_bytes = build_dense_conveyor_count_png(orange_count=22, green_apple_count=8, size=640, seed=42)
    input_uri = store.upload_bytes(
        img_bytes,
        "golden/conveyor_30_dense_items.png",
        content_type="image/png",
    )

    client = TestClient(rest_app)

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=input_uri).model_dump())
    assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

    pred_resp = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_seg_001",
            input_uri=input_uri,
            output_prefix="runs/golden_seg_001",
            hardware_bracket="gpu_pro_24gb",
            parameters={
                "prompts": ["orange", "green apple"],
                "box_threshold": 0.28,
                "text_threshold": 0.24,
                "nms_threshold": 0.45,
            },
        ).model_dump(),
    ).json()

    assert pred_resp["status"] == "completed", pred_resp.get("error_message")
    summary = pred_resp["summary"]
    print(
        f"\n[Grounded SAM 2.1 Golden] Counted={summary['total_instances']}/30 | "
        f"Classes={summary['class_counts']} | Coverage={summary['total_coverage_pct']}%"
    )

    assert summary["domain"] == "segmentation"
    assert 27 <= summary["total_instances"] <= 33
    assert summary["class_counts"].get("orange", 0) >= 18
    assert summary["class_counts"].get("green apple", 0) >= 6
    assert summary["total_coverage_pct"] > 10.0

    pq_uri = pred_resp["output_artifact_uri"]
    assert pq_uri and pq_uri.endswith("instances.parquet")
    df = pl.read_parquet(io.BytesIO(store.download_bytes(pq_uri)))
    print(f"[Grounded SAM 2.1 Golden] Parquet schema={df.schema} | mean SAM IoU={df['sam_iou'].mean():.3f}")

    assert df.height == summary["total_instances"]
    assert float(df["sam_iou"].mean()) >= 0.75
    assert int(df["area_px"].min()) > 500
