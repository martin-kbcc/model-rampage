from __future__ import annotations

import io

from fastapi.testclient import TestClient
import polars as pl
import torch

from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app
from telemetry_fixtures import build_multivariate_cascade_csv


def test_gpu1_pure_datadog_toto_computes_pointwise_anomaly_probabilities_and_root_cause_order() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()

    csv_bytes = build_multivariate_cascade_csv(n_steps=320, seed=42)
    input_uri = store.upload_bytes(
        csv_bytes,
        "golden/telemetry_10sensor_cascade.csv",
        content_type="text/csv",
    )

    client = TestClient(rest_app)

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=input_uri).model_dump())
    assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

    pred_resp = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_toto_pure_001",
            input_uri=input_uri,
            output_prefix="runs/golden_toto_pure_001",
            hardware_bracket="gpu_pro_24gb",
            parameters={"prob_threshold": 0.999, "horizon": 24, "num_samples": 256},
        ).model_dump(),
    ).json()

    assert pred_resp["status"] == "completed", pred_resp.get("error_message")
    summary = pred_resp["summary"]
    ranking = summary["root_cause_ranking"]

    print(
        f"\n[Pure Datadog Toto Golden] Matrix={summary['num_sensors']}x{summary['num_timesteps']} | "
        f"Anomalous={summary['anomalous_sensors_count']} | Root Cause={summary['primary_root_cause_sensor']} "
        f"(Peak P_anomaly={summary['peak_anomaly_prob']}, -log10(p)={summary['peak_surprise_score']})"
    )
    for r in ranking:
        print(
            f"  #{r['rank_by_onset']} {r['sensor']}: onset_step={r['onset_step']} "
            f"(lead=+{r['lead_steps']}m), P_anomaly={r['peak_anomaly_prob']:.6f}, "
            f"-log10(p)={r['peak_surprise']}"
        )

    breached_names = [r["sensor"] for r in ranking]
    assert "db_lock_wait_ms" in breached_names
    assert "api_p99_latency_ms" in breached_names
    assert "checkout_error_rate_pct" in breached_names

    onset_by_name = {r["sensor"]: r["onset_step"] for r in ranking}
    assert summary["primary_root_cause_sensor"] == "db_lock_wait_ms"
    assert 226 <= onset_by_name["db_lock_wait_ms"] <= 231
    assert onset_by_name["db_lock_wait_ms"] < onset_by_name["api_p99_latency_ms"] < onset_by_name["checkout_error_rate_pct"]

    pq_uri = pred_resp["output_artifact_uri"]
    assert pq_uri and pq_uri.endswith("telemetry_anomalies.parquet")
    df = pl.read_parquet(io.BytesIO(store.download_bytes(pq_uri)))
    assert df.height == 320 * 10
    assert "anomaly_prob" in df.columns
    assert 0.0 <= float(df["anomaly_prob"].min()) <= float(df["anomaly_prob"].max()) <= 1.0
    print(f"[Pure Datadog Toto Golden] Parquet rows={df.height} | columns={df.columns}")
