from __future__ import annotations

import io

from fastapi.testclient import TestClient
import polars as pl

from optimizer_fixtures import build_sku_replenishment_optimization_csv
from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app


def test_highs_milp_provably_optimizes_18sku_replenishment_under_hard_budget_and_space_caps() -> None:
    store = ArtifactStore()
    store.ensure_bucket()

    csv_bytes = build_sku_replenishment_optimization_csv()
    uri = store.upload_bytes(csv_bytes, "golden/sku_replenishment_18.csv", content_type="text/csv")

    client = TestClient(rest_app)

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=uri).model_dump())
    assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

    pred_resp = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_opt_01",
            input_uri=uri,
            output_prefix="runs/golden_opt_01",
            parameters={"total_budget": 45000.0, "secondary_limit": 82.0, "max_category_share": 0.45},
        ).model_dump(),
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["status"] == "completed", body.get("error_message")

    s = body["summary"]
    print(
        f"\n[HiGHS MILP Golden]\n"
        f"  Status & Gap   -> {s['solver_status']} (gap={s['optimality_gap_pct']}%, {body['execution_time_ms']} ms)\n"
        f"  Optimal Profit -> ${s['optimal_objective_value']:,.2f} vs Baseline ${s['baseline_objective_value']:,.2f} "
        f"(+${s['net_gain_vs_baseline']:,.2f} / +{s['improvement_vs_baseline_pct']}%)\n"
        f"  Budget Used    -> ${s['total_budget_used']:,.2f} / ${s['total_budget_limit']:,.2f}"
    )

    assert s["solver_status"] == "optimal"
    assert s["optimality_gap_pct"] <= 0.01
    assert s["total_budget_used"] <= 45000.0 + 1e-5
    assert s["optimal_objective_value"] > s["baseline_objective_value"]
    assert s["net_gain_vs_baseline"] > 1000.0

    pq_df = pl.read_parquet(io.BytesIO(store.download_bytes(body["output_artifact_uri"])))
    assert pq_df.height == 18

    # Verify exact integer quantities & strict lower/upper bound compliance on every SKU
    for row in pq_df.to_dicts():
        q = row["recommended_units"]
        assert abs(q - round(q)) < 1e-6, f"Non-integer quantity {q} on {row['item_id']}"
        assert row["min_bound"] - 1e-6 <= q <= row["max_bound"] + 1e-6

    assert pq_df["allocated_secondary_capacity"].sum() <= 82.0 + 1e-5

    # Verify Pareto sensitivity frontier is monotonically non-decreasing with budget
    canvas = store.get_json(body["canvas_payload_uri"])
    frontier = [pt["optimal_objective"] for pt in canvas["sensitivity_curve"]]
    assert len(frontier) == 8
    assert all(frontier[i] <= frontier[i + 1] + 1e-4 for i in range(len(frontier) - 1))
