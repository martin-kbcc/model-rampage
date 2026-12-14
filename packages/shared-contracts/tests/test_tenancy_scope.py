from __future__ import annotations

import pytest

from rampage_contracts import (
    ArtifactStore,
    PredictRequest,
    TenantAccessDeniedError,
    tenant_storage_context,
)


def test_storage_scope_noop_locally_and_strict_cross_tenant_isolation_in_cloud_mode() -> None:
    store = ArtifactStore()
    store.ensure_bucket()

    # 1. Local default (enforce=False): paths stay untouched
    local_uri = store.upload_bytes(b"col\n1\n", "smoke/local_check.csv", content_type="text/csv")
    assert "/smoke/local_check.csv" in local_uri
    assert store.download_bytes(local_uri) == b"col\n1\n"

    # 2. Cloud Tenant A ("alice_uid"): writes automatically land under users/alice_uid/...
    with tenant_storage_context("alice_uid", enforce=True):
        alice_uri = store.upload_bytes(b"secret_revenue\n999\n", "uploads/q4.csv", content_type="text/csv")
        assert "/users/alice_uid/uploads/q4.csv" in alice_uri
        assert store.download_bytes(alice_uri) == b"secret_revenue\n999\n"

        req_a = PredictRequest(
            request_id="r1",
            input_uri=alice_uri,
            output_prefix="runs/r1",
        )
        assert req_a.output_prefix == "users/alice_uid/runs/r1"

    # 3. Cloud Tenant B ("bob_uid"): strictly blocked from reading or running PredictRequest on Alice's URI!
    with tenant_storage_context("bob_uid", enforce=True):
        with pytest.raises(TenantAccessDeniedError):
            store.download_bytes(alice_uri)

        with pytest.raises(TenantAccessDeniedError):
            PredictRequest(
                request_id="r2",
                input_uri=alice_uri,
                output_prefix="runs/r2",
            )
