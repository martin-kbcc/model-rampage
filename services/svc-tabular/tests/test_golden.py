from __future__ import annotations

import io
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app


def _make_nonlinear_churn_csv_with_leaks(n_rows: int = 450) -> bytes:
    """Nonlinear SaaS churn table with two deliberate traps: UUID key + post-churn cancel date."""
    rng = np.random.default_rng(7)
    usage_drop = rng.uniform(-2.0, 2.0, size=n_rows)
    support_tickets = rng.uniform(-2.0, 2.0, size=n_rows)
    plan_tier = rng.choice(["starter", "growth", "scale"], size=n_rows)
    noise_col = rng.normal(0.0, 1.0, size=n_rows)

    # Strong XOR / radial interaction where linear LogisticRegression fails (~0.50 AUC)
    nonlinear_logit = 3.2 * (usage_drop * support_tickets) + np.where(plan_tier == "starter", 0.7, -0.3)
    prob = 1.0 / (1.0 + np.exp(-nonlinear_logit))
    churn = (prob > 0.52).astype(int)

    df = pd.DataFrame(
        {
            "customer_uuid": [f"usr_{i:05d}_abc" for i in range(n_rows)],
            "usage_drop_z": np.round(usage_drop, 4),
            "support_tickets_z": np.round(support_tickets, 4),
            "plan_tier": plan_tier,
            "random_noise": np.round(noise_col, 4),
            "post_churn_cancel_date": [
                "2026-11-15" if c == 1 else None for c in churn
            ],
            "churn": churn.astype(float),
        }
    )
    # Leave last 50 rows unlabeled as active customers to score zero-shot
    df.loc[n_rows - 50 :, "churn"] = np.nan

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_gpu1_tabicl_leakage_blocker_and_nonlinear_uplift() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()
    input_uri = store.upload_bytes(
        _make_nonlinear_churn_csv_with_leaks(),
        "golden/tabular_churn_leaks.csv",
        content_type="text/csv",
    )

    client = TestClient(rest_app)

    val_resp = client.post(
        "/v1/validate",
        json=ValidateRequest(input_uri=input_uri).model_dump(),
    )
    assert val_resp.status_code == 200
    assert val_resp.json()["valid"] is True

    pred_req = PredictRequest(
        request_id="golden_tab_001",
        input_uri=input_uri,
        output_prefix="runs/golden_tab_001",
        hardware_bracket="gpu_pro_24gb",
        parameters={"target_column": "churn"},
    )
    pred_resp = client.post("/v1/predict", json=pred_req.model_dump())
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["status"] == "completed", body.get("error_message")

    summary = body["summary"]
    assert summary["domain"] == "tabular"
    assert summary["problem_type"] == "binary"
    assert summary["rows_scored"] == 50

    # 1. Verify Kaggle-grade hygiene blocked BOTH the UUID key and the post-event cancel_date leak
    dropped = set(summary["leakage_columns_dropped"])
    print(f"\n[Hygiene Guard] Blocked columns: {sorted(dropped)}")
    assert "customer_uuid" in dropped
    assert "post_churn_cancel_date" in dropped

    # 2. Verify zero-shot TabICLv2 crushes linear LogisticRegression on nonlinear interactions
    vm = summary["validation_metric"]
    print(
        f"[Golden Validation] {summary['model_used']} {vm['metric_name']}={vm['specialist_score']} "
        f"vs {vm['baseline_name']}={vm['baseline_score']} (+{vm['relative_improvement_pct']}%)"
    )
    assert vm["specialist_score"] > 0.85
    assert vm["specialist_score"] > vm["baseline_score"]

    # 3. Verify true interaction drivers outrank random_noise
    top_two_feats = {d["feature"] for d in summary["top_drivers"][:2]}
    assert top_two_feats == {"usage_drop_z", "support_tickets_z"}

    # 4. Verify scored Parquet & Canvas JSON landed in RustFS
    out_df = pd.read_parquet(io.BytesIO(store.download_bytes(body["output_artifact_uri"])))
    assert len(out_df) == 50
    assert "predicted_probability" in out_df.columns

    canvas = store.get_json(body["canvas_payload_uri"])
    assert canvas["chart_type"] == "tabular_insights"
    assert len(canvas["preview_rows"]) == 50
