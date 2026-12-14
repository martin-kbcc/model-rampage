from __future__ import annotations

import io

from fastapi.testclient import TestClient
import polars as pl
import torch

from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app
from video_fixtures import build_conveyor_tracking_mp4


def test_gpu1_video_bytetrack_counts_unique_ids_line_crossings_and_stalled_dwell() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()

    mp4_bytes = build_conveyor_tracking_mp4(num_frames=36, fps=12, seed=42)
    mp4_uri = store.upload_bytes(mp4_bytes, "golden/conveyor_36frames.mp4", content_type="video/mp4")

    client = TestClient(rest_app)

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=mp4_uri).model_dump())
    assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

    pred_resp = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_video_01",
            input_uri=mp4_uri,
            output_prefix="runs/golden_video_01",
            hardware_bracket="gpu_pro_24gb",
            parameters={"prompts": ["orange", "green apple"], "dwell_alert_s": 2.2},
        ).model_dump(),
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["status"] == "completed", body.get("error_message")

    s = body["summary"]
    print(
        f"\n[Grounding DINO + SAM 2.1 + ByteTrack Golden]\n"
        f"  Unique Tracks  -> {s['unique_tracks_total']} ({s['class_track_counts']})\n"
        f"  Gate Crossings -> {s['line_crossings_total']} ({s['line_crossings_by_direction']})\n"
        f"  Stalled Dwell  -> {s['high_dwell_track_count']} track(s), max_dwell={s['max_zone_dwell_s']}s\n"
        f"  Annotated MP4  -> {s['annotated_video_uri']}"
    )

    assert s["unique_tracks_total"] == 5
    assert s["line_crossings_total"] == 4
    assert s["line_crossings_by_direction"].get("left_to_right") == 4
    assert s["high_dwell_track_count"] == 1
    assert s["max_zone_dwell_s"] >= 2.2

    pq_df = pl.read_parquet(io.BytesIO(store.download_bytes(body["output_artifact_uri"])))
    assert pq_df.height == 5
    assert pq_df.filter(pl.col("crossed_line")).height == 4
    assert pq_df.filter(pl.col("is_high_dwell")).height == 1

    out_mp4 = store.download_bytes(s["annotated_video_uri"])
    assert len(out_mp4) > 4096
