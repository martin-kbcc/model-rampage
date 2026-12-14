from __future__ import annotations

import io

from fastapi.testclient import TestClient
import polars as pl
import torch

from geometry_fixtures import build_metric_3d_bay_png
from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app


def test_gpu1_pure_moge2_recovers_metric_depth_ordering_and_orthogonal_room_normals() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()

    img_bytes = build_metric_3d_bay_png(width=640, height=480, fov_x_deg=62.0)
    input_uri = store.upload_bytes(
        img_bytes,
        "golden/metric_3d_lab_bay.png",
        content_type="image/png",
    )

    client = TestClient(rest_app)

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=input_uri).model_dump())
    assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

    # Exact projected surface coordinates:
    # Pair 1: Foreground crate front-face left (118, 364) to right (260, 364) -> ground-truth 0.60 m horizontal span (~0 deg coplanar)
    # Pair 2: Center floor tile (320, 445) to Left vertical wall (55, 240) -> ground-truth 90.0 deg orthogonal normal angle
    # Pair 3: Foreground crate center (189, 364) [Z=2.25m] to Midground cabinet center (455, 310) [Z=3.35m]
    # Pair 4: Midground cabinet center (455, 310) [Z=3.35m] to Solid back wall (310, 285) [Z=4.80m]
    pred_resp = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_geo3d_001",
            input_uri=input_uri,
            output_prefix="runs/golden_geo3d_001",
            hardware_bracket="gpu_pro_24gb",
            parameters={
                "resolution_level": 9,
                "measure_pairs": [
                    [[118, 364], [260, 364]],
                    [[320, 445], [55, 240]],
                    [[189, 364], [455, 310]],
                    [[455, 310], [310, 285]],
                ],
            },
        ).model_dump(),
    ).json()

    assert pred_resp["status"] == "completed", pred_resp.get("error_message")
    summary = pred_resp["summary"]
    meas = summary["measurements"]
    assert len(meas) == 4

    crate_span = meas[0]
    floor_to_wall = meas[1]
    crate_depth = meas[2]["point_a"]["depth_m"]
    cabinet_depth = meas[2]["point_b"]["depth_m"]
    backwall_depth = meas[3]["point_b"]["depth_m"]

    print(
        f"\n[MoGe-2 Golden] FoV=({summary['fov_x_deg']}° x {summary['fov_y_deg']}°) | "
        f"Depth range=[{summary['depth_min_m']}m .. {summary['depth_max_m']}m] (median={summary['depth_median_m']}m)"
    )
    print(
        f"[MoGe-2 Golden] Depth ordering: crate={crate_depth:.2f}m (GT 2.25m) < "
        f"cabinet={cabinet_depth:.2f}m (GT 3.35m) < back_wall={backwall_depth:.2f}m (GT 4.80m)"
    )
    print(
        f"[MoGe-2 Golden] Crate 3D span={crate_span['distance_3d_m']:.3f}m (GT 0.600m, angle={crate_span['surface_angle_deg']}°) | "
        f"Floor-vs-LeftWall normal angle={floor_to_wall['surface_angle_deg']}° (GT 90.0°)"
    )

    assert 35.0 <= summary["fov_x_deg"] <= 95.0
    assert crate_depth < cabinet_depth < backwall_depth
    assert 0.35 <= crate_span["distance_3d_m"] <= 1.05
    assert crate_span["surface_angle_deg"] is not None and crate_span["surface_angle_deg"] <= 20.0
    assert floor_to_wall["surface_angle_deg"] is not None
    assert 72.0 <= floor_to_wall["surface_angle_deg"] <= 108.0

    pq_uri = pred_resp["output_artifact_uri"]
    assert pq_uri and pq_uri.endswith("points_3d.parquet")
    df = pl.read_parquet(io.BytesIO(store.download_bytes(pq_uri)))
    print(f"[MoGe-2 Golden] Parquet schema={df.schema} ({df.height} 3D metric points)")
    assert df.height >= 2000
    assert float(df["z_depth_m"].min()) > 0.2
