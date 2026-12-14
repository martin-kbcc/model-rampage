from __future__ import annotations

import io

from fastapi.testclient import TestClient
import polars as pl
import torch

from audio_fixtures import build_industrial_incident_call_wav
from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app


def test_gpu1_whisper_turbo_diarizes_2_speakers_and_clap_localizes_acoustic_fault() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()

    clean_wav = build_industrial_incident_call_wav(inject_acoustic_fault=False, seed=42)
    fault_wav = build_industrial_incident_call_wav(inject_acoustic_fault=True, seed=42)

    clean_uri = store.upload_bytes(clean_wav, "golden/call_clean.wav", content_type="audio/wav")
    fault_uri = store.upload_bytes(fault_wav, "golden/call_fault.wav", content_type="audio/wav")

    client = TestClient(rest_app)

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=fault_uri).model_dump())
    assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

    # 1. Clean 2-speaker call -> accurate transcription, 2 speakers, low CLAP anomaly probability
    res_clean = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_audio_clean",
            input_uri=clean_uri,
            output_prefix="runs/golden_audio_clean",
            hardware_bracket="gpu_pro_24gb",
        ).model_dump(),
    ).json()
    assert res_clean["status"] == "completed", res_clean.get("error_message")

    # 2. Incident 2-speaker call with mid-call alarm/bearing screech -> accurate transcription + sharp CLAP fault detection
    res_fault = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_audio_fault",
            input_uri=fault_uri,
            output_prefix="runs/golden_audio_fault",
            hardware_bracket="gpu_pro_24gb",
        ).model_dump(),
    ).json()
    assert res_fault["status"] == "completed", res_fault.get("error_message")

    s_clean = res_clean["summary"]
    s_fault = res_fault["summary"]
    print(
        f"\n[Whisper-v3-Turbo + CLAP Golden]\n"
        f"  Clean Call -> speakers={s_clean['num_speakers']}, peak_anom={s_clean['peak_anomaly_prob']} ({s_clean['anomalous_window_count']} wins)\n"
        f"  Fault Call -> speakers={s_fault['num_speakers']}, peak_anom={s_fault['peak_anomaly_prob']} ({s_fault['anomalous_window_count']} wins, label='{s_fault['dominant_acoustic_anomaly']}')\n"
        f"  Transcript -> {s_fault['full_transcript_preview']}"
    )

    assert s_fault["num_speakers"] == 2
    assert s_fault["utterance_count"] >= 2
    low_preview = s_fault["full_transcript_preview"].lower()
    assert any(k in low_preview for k in ("turbine", "pressure", "nominal"))
    assert any(k in low_preview for k in ("bearing", "vibration", "valve", "warning"))
    assert s_fault["peak_anomaly_prob"] >= 0.55
    assert s_fault["peak_anomaly_prob"] > s_clean["peak_anomaly_prob"] + 0.25
    assert s_fault["anomalous_window_count"] >= 1

    pq_df = pl.read_parquet(io.BytesIO(store.download_bytes(res_fault["output_artifact_uri"])))
    print(f"[Whisper-v3-Turbo + CLAP Golden] audio_events.parquet rows={pq_df.height} | cols={pq_df.columns}")
    assert pq_df.filter(pl.col("is_anomalous")).height >= 1
