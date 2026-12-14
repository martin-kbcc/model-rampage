from __future__ import annotations

import io
import zipfile

from fastapi.testclient import TestClient
import polars as pl

from coder_fixtures import build_sample_buggy_repo_zip
from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app


def test_gpu1_qwen3_coder_30b_a3b_4bit_indexes_zip_repo_repairs_all_failing_pytests_and_offloads_vram() -> None:
    store = ArtifactStore()
    store.ensure_bucket()

    repo_zip = build_sample_buggy_repo_zip()
    repo_uri = store.upload_bytes(
        repo_zip,
        "golden/sample_buggy_revenue_etl_repo.zip",
        content_type="application/zip",
    )

    client = TestClient(rest_app)

    # 1. Verify hardware profile defaults to 4-bit Qwen3-Coder-30B-A3B-Instruct on GPU-1
    prof_resp = client.get("/v1/coder-profiles")
    assert prof_resp.status_code == 200
    assert "30B-A3B" in prof_resp.json()["active"]["model_id"]

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=repo_uri).model_dump())
    assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

    # 2. Run Multi-File Bug Repair + Local AST & pytest Verification Sandbox on GPU-1
    pred_resp = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_coder_01",
            input_uri=repo_uri,
            output_prefix="runs/golden_coder_01",
            hardware_bracket="gpu_pro_24gb",
            parameters={
                "task_prompt": (
                    "Fix all bugs in this B2B invoice reconciliation repository so the entire pytest suite passes "
                    "(inclusive >= seat discount boundaries, mutable default dict leak on vip_promo, post-discount/post-credit "
                    "net taxable tax calculation, and safe effective_reduction_rate without ZeroDivisionError on full credit memos)."
                )
            },
        ).model_dump(),
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["status"] == "completed", body.get("error_message")

    s = body["summary"]
    print(
        f"\n[Qwen3-Coder-30B-A3B 4-bit Golden Benchmark]\n"
        f"  Model & Tier   -> {s['model_used']} ({s['hardware_profile']}) @ {s['generation_tok_per_s']} tok/s\n"
        f"  Repo Indexed   -> {s['repo_files_indexed']} files | Changed={s['files_changed_count']} (+{s['total_lines_added']} / -{s['total_lines_removed']} lines)\n"
        f"  Sandbox pytest -> Before: {s['initial_tests_passed']} passed, {s['initial_tests_failed']} failed "
        f"-> After: {s['sandbox_tests_passed']} passed, {s['sandbox_tests_failed']} failed (status={s['verification_status']}, self_repairs={s['self_repair_attempts']})"
    )

    assert s["initial_tests_failed"] >= 2
    assert s["syntax_checks_passed"] is True
    assert s["verification_status"] == "tests_passed"
    assert s["sandbox_tests_passed"] == 4
    assert s["sandbox_tests_failed"] == 0

    # Verify patched_repo.zip and code_changes.parquet artifacts in S3
    pq_df = pl.read_parquet(io.BytesIO(store.download_bytes(body["output_artifact_uri"])))
    assert pq_df.height >= 5
    patched_bytes = store.download_bytes(s["patched_archive_uri"])
    with zipfile.ZipFile(io.BytesIO(patched_bytes), "r") as zf:
        assert "src/invoice_reconciler.py" in zf.namelist()
        assert "src/tier_discounts.py" in zf.namelist()

    # 3. Verify POST /v1/offload sleeps/stops the 30B-A3B engine so peer GPU-1 specialists can reclaim VRAM anytime!
    off_resp = client.post("/v1/offload")
    assert off_resp.status_code == 200
    off_body = off_resp.json()
    print(f"[Qwen3-Coder-30B-A3B VRAM Offload] {off_body}")
    assert off_body["offloaded"] is True
