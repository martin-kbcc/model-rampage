from __future__ import annotations

import io

from fastapi.testclient import TestClient
import polars as pl
import torch

from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from relational_fixtures import build_fintech_relational_zip
from service import rest_app


def test_gpu1_relicl_discovers_2hop_snowflake_and_crushes_single_table_tabiclv2() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()

    zip_bytes = build_fintech_relational_zip(n_labeled=320, n_unlabeled=40, seed=42)
    input_uri = store.upload_bytes(
        zip_bytes,
        "golden/fintech_4table_snowflake.zip",
        content_type="application/zip",
    )

    client = TestClient(rest_app)

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=input_uri).model_dump())
    assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

    pred_resp = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_rel_001",
            input_uri=input_uri,
            output_prefix="runs/golden_rel_001",
            hardware_bracket="gpu_pro_24gb",
        ).model_dump(),
    ).json()

    assert pred_resp["status"] == "completed", pred_resp.get("error_message")
    summary = pred_resp["summary"]

    print(
        f"\n[RelICL + TabICLv2 Golden] Tables={summary['tables_count']} ({summary['total_rows_across_tables']} total rows, "
        f"max_hop={summary['max_hop_depth']}) | Target={summary['target_table']}.{summary['target_column']}"
    )
    print(
        f"[RelICL + TabICLv2 Golden] Single-Table {summary['metric_name']}={summary['single_table_score']} -> "
        f"Multi-Table RelICL {summary['metric_name']}={summary['relicl_score']} "
        f"(Lift=+{summary['relative_lift_pct']}%)"
    )
    for e in summary["edges"]:
        print(f"  Edge (hop {e['hop_depth']}): {e['child_table']}.{e['fk_column']} -> {e['parent_table']}.{e['pk_column']} (fanout={e['mean_fanout']}x)")

    assert summary["tables_count"] == 4
    assert summary["max_hop_depth"] == 2
    assert len(summary["edges"]) == 3
    assert summary["relicl_score"] >= 0.88
    assert summary["relicl_score"] >= summary["single_table_score"] + 0.22
    assert summary["scored_entities_count"] == 40

    pq_uri = pred_resp["output_artifact_uri"]
    assert pq_uri and pq_uri.endswith("relational_predictions.parquet")
    df = pl.read_parquet(io.BytesIO(store.download_bytes(pq_uri)))
    assert df.height == 40
    assert "predicted_probability" in df.columns
    print(f"[RelICL + TabICLv2 Golden] Scored tail rows={df.height} | cols={df.columns}")
