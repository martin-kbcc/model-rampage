from __future__ import annotations

import json
import urllib.request

from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, SystemPromptPart, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.main import create_gateway_app


def _echo_system_context_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    collected_sys = []
    for m in messages:
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, SystemPromptPart):
                    collected_sys.append(p.content)
    joined = "\n".join(collected_sys)
    has_rule = "EXCLUDE_SANDBOX_MERCHANTS_RULE_99" in joined
    has_glossary = "gross_gmv_usd" in joined
    return ModelResponse(
        parts=[TextPart(content=f"Catalog context verified: rule={has_rule}, glossary={has_glossary}")]
    )


def test_data_hub_crud_versioning_multipart_and_at_slug_chat_injection() -> None:
    gateway = create_gateway_app(custom_model=FunctionModel(_echo_system_context_llm))
    client = TestClient(gateway)

    # 1. Storage backend health
    s_info = client.get("/v1/datasets/storage-info")
    assert s_info.status_code == 200
    assert s_info.json()["provider_id"] in {"rustfs_local", "cloudflare_r2", "aws_s3", "gcs_s3"}

    # 2. Upload dataset v1 with semantic metadata & column glossary
    csv_v1 = b"merchant_id,gross_gmv_usd,churn_flag\nM_1,1200.5,0\nM_2,410.0,1\nM_3,980.0,0\n"
    up_resp = client.post(
        "/v1/datasets/upload",
        files={"file": ("merchants_q3.csv", csv_v1, "text/csv")},
        data={
            "display_name": "Merchants Q3 Revenue",
            "slug": "merchants_q3_test",
            "description": "Quarterly merchant GMV and churn outcome ledger.",
            "business_rules": "EXCLUDE_SANDBOX_MERCHANTS_RULE_99: ignore test accounts under $10.",
            "default_target": "churn_flag",
            "column_glossary_json": json.dumps({"gross_gmv_usd": "Net settled USD volume excluding VAT"}),
            "tags_json": json.dumps(["finance", "churn"]),
        },
    )
    assert up_resp.status_code == 200, up_resp.text
    ds = up_resp.json()
    ds_id = ds["dataset_id"]
    slug = ds["slug"]
    assert ds["active_version"] == 1

    # 3. Upload v2 refresh and verify preview
    csv_v2 = csv_v1 + b"M_4,2500.0,0\nM_5,110.0,1\n"
    v2_resp = client.post(
        f"/v1/datasets/{ds_id}/versions",
        files={"file": ("merchants_q4.csv", csv_v2, "text/csv")},
        data={"notes": "Added Q4 cohort rows"},
    )
    assert v2_resp.status_code == 200
    assert v2_resp.json()["active_version"] == 2

    prev = client.get(f"/v1/datasets/{ds_id}/preview")
    assert prev.status_code == 200
    assert prev.json()["preview_kind"] == "tabular"
    assert prev.json()["total_rows"] == 5

    # 4. Chat using ONLY @slug (no artifact_uri passed!) and verify semantic rules + glossary reach the LLM!
    chat_resp = client.post(
        "/v1/chat",
        json={"message": f"Summarize business rules for @{slug} before scoring."},
    )
    assert chat_resp.status_code == 200, chat_resp.text
    assert "rule=True, glossary=True" in chat_resp.json()["reply"]

    # 5. Browser-direct SigV4 Multipart Upload -> Complete -> Catalog Registration
    mp_init = client.post(
        "/v1/datasets/multipart/init",
        json={"filename": "direct_mp.csv", "slug": "mp_direct_test", "content_type": "text/csv", "part_count": 1},
    ).json()
    mp_bytes = b"col_a,col_b\n10,20\n30,40\n"
    put_req = urllib.request.Request(mp_init["part_urls"][0]["upload_url"], data=mp_bytes, method="PUT")
    with urllib.request.urlopen(put_req) as resp:
        etag = resp.headers.get("ETag")

    mp_done = client.post(
        "/v1/datasets/multipart/complete",
        json={
            "key": mp_init["key"],
            "upload_id": mp_init["upload_id"],
            "parts": [{"part_number": 1, "etag": etag}],
            "filename": "direct_mp.csv",
            "display_name": "Multipart Direct CSV",
            "slug": "mp_direct_test",
            "description": "Uploaded directly via presigned SigV4 multipart URL",
        },
    )
    assert mp_done.status_code == 200
    mp_ds_id = mp_done.json()["dataset_id"]

    # 6. Cleanup & storage purge
    assert client.delete(f"/v1/datasets/{ds_id}").status_code == 200
    assert client.delete(f"/v1/datasets/{mp_ds_id}").status_code == 200
    print("\n[Phase 6 Data Hub] CRUD + Versioning + Multipart SigV4 + @slug Concierge Semantic Injection PASSED!")
