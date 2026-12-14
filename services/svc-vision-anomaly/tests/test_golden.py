from __future__ import annotations

from fastapi.testclient import TestClient
import numpy as np
import torch

from image_fixtures import build_brushed_metal_plate_png, build_industrial_pcb_png
from rampage_contracts import ArtifactStore, PredictRequest
from service import rest_app


def test_gpu1_pure_anomalib_winclip_zero_shot_and_few_shot() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()
    client = TestClient(rest_app)

    # --- PART A: Pure 0-Shot WinCLIP (k_shot=0) on Photorealistic Brushed-Metal Surface ---
    metal_clean_uri = store.upload_bytes(
        build_brushed_metal_plate_png(inject_defect=False, seed=11),
        "golden/metal_clean.png",
        content_type="image/png",
    )
    metal_defect_uri = store.upload_bytes(
        build_brushed_metal_plate_png(inject_defect=True, seed=42),
        "golden/metal_crack_defect.png",
        content_type="image/png",
    )

    m_clean = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="pure_0shot_metal_clean",
            input_uri=metal_clean_uri,
            output_prefix="runs/pure_0shot_metal_clean",
            hardware_bracket="gpu_pro_24gb",
            parameters={"object_name": "brushed metal plate"},
        ).model_dump(),
    ).json()
    m_defect = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="pure_0shot_metal_defect",
            input_uri=metal_defect_uri,
            output_prefix="runs/pure_0shot_metal_defect",
            hardware_bracket="gpu_pro_24gb",
            parameters={"object_name": "brushed metal plate"},
        ).model_dump(),
    ).json()

    assert m_clean["status"] == "completed" and m_defect["status"] == "completed"
    assert m_defect["summary"]["k_shot"] == 0
    mc_score = m_clean["summary"]["anomaly_score"]
    md_score = m_defect["summary"]["anomaly_score"]

    m_grid = np.asarray(store.get_json(m_defect["canvas_payload_uri"])["anomaly_grid"], dtype=np.float32)
    assert m_grid.shape == (64, 64) and float(m_grid.std()) > 1e-3
    mgy, mgx = np.unravel_index(int(np.argmax(m_grid)), m_grid.shape)
    m_px, m_py = (mgx + 0.5) * 8.0, (mgy + 0.5) * 8.0
    m_err = float(np.hypot(m_px - 368.0, m_py - 176.0))
    print(
        f"\n[Pure 0-Shot WinCLIP · Brushed Metal] Clean={mc_score} | Defective={md_score} | "
        f"Raw Peak=({m_px:.1f}, {m_py:.1f}) vs (368, 176) [err={m_err:.1f}px]"
    )
    assert md_score > mc_score
    assert m_err <= 85.0

    # --- PART B: Pure 1-Shot WinCLIP+ (k_shot=1) on Asymmetric Multi-Component PCB ---
    pcb_ref_uri = store.upload_bytes(
        build_industrial_pcb_png(inject_defect=False, seed=7),
        "golden/pcb_ref_clean.png",
        content_type="image/png",
    )
    pcb_clean_uri = store.upload_bytes(
        build_industrial_pcb_png(inject_defect=False, seed=21),
        "golden/pcb_test_clean.png",
        content_type="image/png",
    )
    pcb_defect_uri = store.upload_bytes(
        build_industrial_pcb_png(inject_defect=True, seed=42),
        "golden/pcb_test_defect.png",
        content_type="image/png",
    )

    fs_clean = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="pure_1shot_pcb_clean",
            input_uri=pcb_clean_uri,
            output_prefix="runs/pure_1shot_pcb_clean",
            hardware_bracket="gpu_pro_24gb",
            parameters={"object_name": "printed circuit board", "reference_uris": [pcb_ref_uri]},
        ).model_dump(),
    ).json()
    fs_defect = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="pure_1shot_pcb_defect",
            input_uri=pcb_defect_uri,
            output_prefix="runs/pure_1shot_pcb_defect",
            hardware_bracket="gpu_pro_24gb",
            parameters={"object_name": "printed circuit board", "reference_uris": [pcb_ref_uri]},
        ).model_dump(),
    ).json()

    assert fs_clean["summary"]["k_shot"] == 1 and fs_defect["summary"]["k_shot"] == 1
    fc_score = fs_clean["summary"]["anomaly_score"]
    fd_score = fs_defect["summary"]["anomaly_score"]

    fs_grid = np.asarray(store.get_json(fs_defect["canvas_payload_uri"])["anomaly_grid"], dtype=np.float32)
    fgy, fgx = np.unravel_index(int(np.argmax(fs_grid)), fs_grid.shape)
    f_px, f_py = (fgx + 0.5) * 8.0, (fgy + 0.5) * 8.0
    f_err = float(np.hypot(f_px - 368.0, f_py - 176.0))
    print(
        f"[Pure 1-Shot WinCLIP+ · Asymmetric PCB] Clean={fc_score} | Defective={fd_score} | "
        f"Raw Peak=({f_px:.1f}, {f_py:.1f}) vs (368, 176) [err={f_err:.1f}px] (ignored JTAG & barcode!)"
    )
    assert fd_score > fc_score
    assert f_err <= 85.0

    # --- PART C: Confirm 0-Shot State Isolation After Few-Shot Call ---
    m_after = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="pure_0shot_after",
            input_uri=metal_defect_uri,
            output_prefix="runs/pure_0shot_after",
            hardware_bracket="gpu_pro_24gb",
            parameters={"object_name": "brushed metal plate"},
        ).model_dump(),
    ).json()
    assert m_after["summary"]["k_shot"] == 0
    assert abs(m_after["summary"]["anomaly_score"] - md_score) < 1e-4
