from __future__ import annotations

import io

from fastapi.testclient import TestClient
import numpy as np
import polars as pl
import tifffile
import torch

from eo_fixtures import build_multitemporal_hls_burn_scar_tiff
from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app


def test_gpu1_pure_prithvi_eo2_localizes_16bit_infrared_burn_scar_and_handles_t1_single_pass() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()

    clean_tiff = build_multitemporal_hls_burn_scar_tiff(inject_disturbance=False, seed=42)
    burn_tiff = build_multitemporal_hls_burn_scar_tiff(inject_disturbance=True, seed=42)

    clean_uri = store.upload_bytes(clean_tiff, "golden/hls_4pass_clean.tif", content_type="image/tiff")
    burn_uri = store.upload_bytes(burn_tiff, "golden/hls_4pass_burn_scar.tif", content_type="image/tiff")

    client = TestClient(rest_app)

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=burn_uri).model_dump())
    assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

    # 1. Clean 4-pass 16-bit HLS cube -> low Prithvi counterfactual divergence
    res_clean = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_eo_clean",
            input_uri=clean_uri,
            output_prefix="runs/golden_eo_clean",
            hardware_bracket="gpu_pro_24gb",
        ).model_dump(),
    ).json()
    assert res_clean["status"] == "completed", res_clean.get("error_message")

    # 2. Burn-scar 4-pass 16-bit HLS cube -> sharp SWIR2/NIR counterfactual divergence at (152, 76)
    res_burn = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_eo_burn",
            input_uri=burn_uri,
            output_prefix="runs/golden_eo_burn",
            hardware_bracket="gpu_pro_24gb",
        ).model_dump(),
    ).json()
    assert res_burn["status"] == "completed", res_burn.get("error_message")

    s_clean = res_clean["summary"]
    s_burn = res_burn["summary"]

    print(
        f"\n[Prithvi-EO-2.0-300M Golden] Clean peak_div={s_clean['peak_divergence_sigma']}σ (area={s_clean['changed_area_ha']} ha) | "
        f"Burn-Scar peak_div={s_burn['peak_divergence_sigma']}σ (area={s_burn['changed_area_ha']} ha, "
        f"dominant={s_burn['dominant_divergent_band']})"
    )

    assert s_burn["peak_divergence_sigma"] > s_clean["peak_divergence_sigma"] * 2.5
    assert s_burn["changed_area_ha"] >= 100.0
    assert any(tok in s_burn["dominant_divergent_band"] for tok in ("SWIR", "NIR"))

    # Verify spatial localization of Prithvi's raw divergence peak near ground-truth scar center (152, 76)
    canvas = store.get_json(res_burn["canvas_payload_uri"])
    grid = np.asarray(canvas["divergence_grid"], dtype=np.float32)
    gy, gx = np.unravel_index(int(np.argmax(grid)), grid.shape)
    scale = 224.0 / float(grid.shape[0])
    peak_x, peak_y = (gx + 0.5) * scale, (gy + 0.5) * scale
    loc_err = float(np.hypot(peak_x - 152.0, peak_y - 76.0))
    print(f"[Prithvi-EO-2.0-300M Golden] Divergence peak=({peak_x:.1f}, {peak_y:.1f}) vs GT (152, 76) [err={loc_err:.1f}px]")
    assert loc_err <= 36.0

    # 3. Also verify T=1 single-date 6-band GeoTIFF runs cleanly on CUDA (tests patched interpolate_pos_encoding!)
    cube_4d = tifffile.imread(io.BytesIO(burn_tiff))
    single_buf = io.BytesIO()
    tifffile.imwrite(single_buf, cube_4d[-1], photometric="minisblack")  # (6, 224, 224) single-pass uint16
    single_uri = store.upload_bytes(single_buf.getvalue(), "golden/hls_1pass_single.tif", content_type="image/tiff")

    res_t1 = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_eo_t1",
            input_uri=single_uri,
            output_prefix="runs/golden_eo_t1",
            hardware_bracket="gpu_pro_24gb",
        ).model_dump(),
    ).json()
    assert res_t1["status"] == "completed", res_t1.get("error_message")
    assert res_t1["summary"]["num_timestamps"] == 1

    pq_df = pl.read_parquet(io.BytesIO(store.download_bytes(res_burn["output_artifact_uri"])))
    print(f"[Prithvi-EO-2.0-300M Golden] eo_patches.parquet rows={pq_df.height} | cols={pq_df.columns}")
    assert pq_df.height == 28 * 28
