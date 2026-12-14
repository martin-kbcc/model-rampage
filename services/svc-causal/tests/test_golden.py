from __future__ import annotations

import io

from fastapi.testclient import TestClient
import numpy as np
import polars as pl
import torch

from causal_fixtures import build_confounded_promo_uplift_dataset
from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app


def test_gpu1_causalpfn_defeats_observational_confounding_and_isolates_persuadables_from_sure_things() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()

    gt_df = build_confounded_promo_uplift_dataset(n_historical=440, include_ground_truth=True, seed=42)
    true_cate = gt_df["true_cate"].to_numpy()
    true_ate = float(np.mean(true_cate))

    input_df = gt_df.drop(["true_cate", "true_y0"])
    csv_buf = io.StringIO()
    input_df.write_csv(csv_buf)
    uri = store.upload_bytes(csv_buf.getvalue().encode("utf-8"), "golden/confounded_promo_440.csv", content_type="text/csv")

    client = TestClient(rest_app)

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=uri).model_dump())
    assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

    pred_resp = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_causal_01",
            input_uri=uri,
            output_prefix="runs/golden_causal_01",
            hardware_bracket="gpu_pro_24gb",
            parameters={"value_per_outcome_unit": 250.0, "treatment_cost_per_unit": 25.0},
        ).model_dump(),
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["status"] == "completed", body.get("error_message")

    s = body["summary"]
    print(
        f"\n[CausalPFN Golden Benchmark]\n"
        f"  Naive Raw Diff -> {s['naive_diff_in_means']:+.4f} (MISLEADING NEGATIVE CONFOUNDING!)\n"
        f"  True Ground ATE-> {true_ate:+.4f}\n"
        f"  CausalPFN ATE  -> {s['ate_estimate']:+.4f} (confounding_detected={s['confounding_bias_detected']})\n"
        f"  Quadrants      -> Persuadables={s['persuadables_count']} | SureThings={s['sure_things_count']} | "
        f"LostCauses={s['lost_causes_count']} | DoNotDisturb={s['do_not_disturb_count']}\n"
        f"  Policy Profit  -> Optimal=${s['optimal_policy_net_gain']:,.2f} vs TreatAll=${s['treat_all_net_gain']:,.2f} "
        f"(Saved ${s['savings_vs_treat_all']:,.2f} / {s['budget_saved_pct']}% of promo budget!)"
    )

    # 1. Verify raw data was genuinely negatively confounded while CausalPFN recovered the true positive causal effect!
    assert s["naive_diff_in_means"] < -0.05
    assert s["ate_estimate"] > 0.04
    assert s["confounding_bias_detected"] is True

    # 2. Verify targeting Persuadables beats blanket Treat-All AND saves >35% of promo spend
    assert s["persuadables_count"] >= 40
    assert s["sure_things_count"] >= 40
    assert s["optimal_policy_net_gain"] > s["treat_all_net_gain"] + 1500.0
    assert s["budget_saved_pct"] >= 35.0

    # 3. Verify individual CATE correlation against ground-truth structural counterfactuals
    pq_df = pl.read_parquet(io.BytesIO(store.download_bytes(body["output_artifact_uri"])))
    assert pq_df.height == 440
    aligned = gt_df.select(["customer_id", "true_cate"]).join(
        pq_df.select(["entity_id", "cate_uplift"]),
        left_on="customer_id",
        right_on="entity_id",
    )
    corr = float(np.corrcoef(aligned["true_cate"].to_numpy(), aligned["cate_uplift"].to_numpy())[0, 1])
    print(f"[CausalPFN Golden Benchmark] Out-of-fold individual CATE Pearson r = {corr:.4f}")
    assert corr >= 0.55

    canvas = store.get_json(body["canvas_payload_uri"])
    assert len(canvas["sim_points"]) == 440
    assert len(canvas["customers"]) == 440
    sim_persuadables = sum(
        1 for u, _ in canvas["sim_points"]
        if (u * canvas["value_per_outcome_unit"] - canvas["treatment_cost_per_unit"]) > 0.0
    )
    assert sim_persuadables == s["persuadables_count"], (
        f"Canvas Persuadables ({sim_persuadables}) != Summary ({s['persuadables_count']})"
    )
