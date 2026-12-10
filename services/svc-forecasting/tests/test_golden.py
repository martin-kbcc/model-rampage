from __future__ import annotations

import io
import os

# Pin strictly to GPU 1 before importing torch so GPU 0 stays free for Concierge vLLM
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app


def _make_golden_retail_csv() -> bytes:
    """Multi-series daily retail demand with strong trend + weekly & monthly harmonics."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=180, freq="D")
    rows = []
    for sku, base, slope in [("SKU_ALPHA", 120.0, 0.85), ("SKU_BETA", 250.0, 1.35)]:
        t = np.arange(len(dates), dtype=float)
        weekly = 28.0 * np.sin(2 * np.pi * t / 7.0)
        monthly = 18.0 * np.cos(2 * np.pi * t / 30.0)
        noise = rng.normal(0.0, 3.0, size=len(dates))
        demand = np.maximum(10.0, base + slope * t + weekly + monthly + noise)
        for d, val in zip(dates, demand, strict=True):
            rows.append({"sku": sku, "date": d.strftime("%Y-%m-%d"), "demand": round(float(val), 2)})
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_gpu1_chronos3_golden_mase_and_s3_artifacts() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()
    input_uri = store.upload_bytes(
        _make_golden_retail_csv(),
        "golden/forecasting_retail.csv",
        content_type="text/csv",
    )

    client = TestClient(rest_app)

    cap_resp = client.get("/v1/capabilities")
    assert cap_resp.status_code == 200
    assert "amazon/chronos-3-base" in cap_resp.json()["models"]

    val_resp = client.post(
        "/v1/validate",
        json=ValidateRequest(input_uri=input_uri).model_dump(),
    )
    assert val_resp.status_code == 200
    assert val_resp.json()["valid"] is True
    assert val_resp.json()["row_count"] == 360

    # Use chronos-3-small on GPU 1 for fast golden test download (311MB) & high accuracy
    pred_req = PredictRequest(
        request_id="golden_fc_001",
        input_uri=input_uri,
        output_prefix="runs/golden_fc_001",
        hardware_bracket="gpu_entry_4gb",
        parameters={"horizon": 14},
    )
    pred_resp = client.post("/v1/predict", json=pred_req.model_dump())
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["status"] == "completed", body.get("error_message")

    summary = body["summary"]
    assert summary["domain"] == "forecasting"
    assert summary["series_count"] == 2
    assert summary["horizon"] == 14

    # Verify Chronos-3 beats SeasonalNaive on leak-free rolling backtest MASE
    bt = summary["backtest"]
    print(f"\n[Golden Backtest] Chronos-3 MASE={bt['specialist_score']} vs {bt['baseline_name']}={bt['baseline_score']} (+{bt['relative_improvement_pct']}%)")
    assert bt["specialist_score"] < bt["baseline_score"]
    assert bt["relative_improvement_pct"] > 0.0

    # Verify Parquet & Right-Pane Canvas JSON landed in RustFS with valid p10 <= p50 <= p90
    parquet_bytes = store.download_bytes(body["output_artifact_uri"])
    out_df = pd.read_parquet(io.BytesIO(parquet_bytes))
    assert len(out_df) == 28  # 2 SKUs * 14 days
    assert (out_df["p10"] <= out_df["p50"] + 1e-4).all()
    assert (out_df["p50"] <= out_df["p90"] + 1e-4).all()

    canvas = store.get_json(body["canvas_payload_uri"])
    assert canvas["chart_type"] == "forecast_fan"
    assert len(canvas["series"]) == 2
