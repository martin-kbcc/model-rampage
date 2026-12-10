from __future__ import annotations

import io
import polars as pl
import pytest

from app.concierge.sql_engine import execute_readonly_duckdb_sql
from app.concierge.tools import profile_tabular_artifact
from rampage_contracts import ArtifactStore


def test_smart_profiler_detects_cryptic_tail_target_and_leaks() -> None:
    store = ArtifactStore()
    store.ensure_bucket()

    # Cryptic enterprise column names: ind_attr_30d has 15 blank tail rows to score
    rows = []
    for i in range(65):
        labeled = i < 50
        y = (i % 2) if labeled else None
        rows.append(
            {
                "acct_guid": f"acc_{10000 + i}",
                "feat_alpha": float(i * 1.5),
                "feat_beta": "tier_a" if i % 3 == 0 else "tier_b",
                "evt_close_dt": "2026-11-01" if (labeled and y == 1) else None,
                "ind_attr_30d": y,
            }
        )
    buf = io.StringIO()
    pl.DataFrame(rows).write_csv(buf)
    uri = store.upload_bytes(buf.getvalue().encode("utf-8"), "smoke/cryptic_tail.csv", content_type="text/csv")

    prof = profile_tabular_artifact(store, uri)
    assert prof.suggested_domain == "tabular"
    assert prof.candidate_targets[0].column == "ind_attr_30d"
    assert prof.candidate_targets[0].confidence == "high"
    assert prof.candidate_targets[0].unlabeled_tail_rows == 15
    assert len(prof.tail_sample_rows) == 3

    joined_warnings = " | ".join(prof.hygiene_warnings)
    assert "acct_guid" in joined_warnings
    assert "evt_close_dt" in joined_warnings


def test_smart_profiler_detects_wide_time_series_panel() -> None:
    store = ArtifactStore()
    dates = ["2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04", "2026-10-05"]
    rows = [
        {
            "sku": "SKU_1",
            "date": d,
            "sales": 100.0 + idx * 5,
            "price": 19.99,
            "promo_email": 1,
            "promo_social": 0,
            "temp_c": 21.5,
            "humidity": 0.45,
            "foot_traffic": 310 + idx,
            "stock_level": 500,
        }
        for idx, d in enumerate(dates)
    ]
    buf = io.StringIO()
    pl.DataFrame(rows).write_csv(buf)
    uri = store.upload_bytes(buf.getvalue().encode("utf-8"), "smoke/wide_ts.csv", content_type="text/csv")

    prof = profile_tabular_artifact(store, uri)
    assert prof.column_count == 10
    assert prof.suggested_domain == "forecasting"
    assert prof.candidate_targets[0].column == "sales"


def test_duckdb_readonly_sql_over_dataset_and_predictions_plus_lockdown() -> None:
    store = ArtifactStore()
    raw_csv = "plan_tier,usage_drop_z\nstarter,1.2\nstarter,0.8\nscale,-0.5\n"
    ds_uri = store.upload_bytes(raw_csv.encode("utf-8"), "smoke/sql_ds.csv", content_type="text/csv")

    pred_buf = io.BytesIO()
    pl.DataFrame(
        {
            "plan_tier": ["starter", "scale"],
            "predicted_label": [1, 0],
            "predicted_probability": [0.91, 0.12],
        }
    ).write_parquet(pred_buf)
    pred_uri = store.upload_bytes(pred_buf.getvalue(), "smoke/sql_preds.parquet")

    res = execute_readonly_duckdb_sql(
        store=store,
        sql_query=(
            "SELECT d.plan_tier, COUNT(*) AS rows_n, ROUND(AVG(d.usage_drop_z), 2) AS avg_drop, "
            "MAX(p.predicted_probability) AS max_risk "
            "FROM dataset d JOIN predictions p USING (plan_tier) "
            "GROUP BY d.plan_tier ORDER BY max_risk DESC"
        ),
        dataset_uri=ds_uri,
        predictions_uri=pred_uri,
    )
    assert res.available_tables == ["dataset", "predictions"]
    assert res.rows[0]["plan_tier"] == "starter"
    assert res.rows[0]["avg_drop"] == 1.0
    assert res.rows[0]["max_risk"] == 0.91

    # Security 1: Block external filesystem reads (enable_external_access = False)
    with pytest.raises(Exception) as exc_fs:
        execute_readonly_duckdb_sql(
            store=store,
            sql_query="SELECT * FROM read_csv('/etc/hostname')",
            dataset_uri=ds_uri,
        )
    assert "disabled" in str(exc_fs.value).lower() or "permission" in str(exc_fs.value).lower()

    # Security 2: Block DDL/DML and config unlocks
    for bad_sql in ["DROP TABLE dataset", "SET enable_external_access = true", "COPY dataset TO '/tmp/x.csv'"]:
        with pytest.raises(ValueError):
            execute_readonly_duckdb_sql(store=store, sql_query=bad_sql, dataset_uri=ds_uri)
