from __future__ import annotations

import io

from fastapi.testclient import TestClient
import polars as pl
import torch

from rag_fixtures import build_enterprise_knowledge_pack_zip
from rampage_contracts import ArtifactStore, PredictRequest, ValidateRequest
from service import rest_app


def test_gpu1_qwen3_hybrid_rag_retrieves_exact_clauses_chains_whisper_parquet_and_verifies_verbatim_quotes() -> None:
    assert torch.cuda.is_available(), "Expected GPU 1 (CUDA_VISIBLE_DEVICES=1) to be available!"

    store = ArtifactStore()
    store.ensure_bucket()

    pack_zip = build_enterprise_knowledge_pack_zip()
    pack_uri = store.upload_bytes(
        pack_zip,
        "golden/enterprise_knowledge_pack.zip",
        content_type="application/zip",
    )

    client = TestClient(rest_app)

    val_resp = client.post("/v1/validate", json=ValidateRequest(input_uri=pack_uri).model_dump())
    assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

    # 1. Query A: Contract Markdown Table + Legal Notification Clause
    q_msa = "What is the cybersecurity incident notification deadline in hours, and what fee credit percentage applies if monthly uptime drops below 99.50%?"
    res_a = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_rag_msa",
            input_uri=pack_uri,
            output_prefix="runs/golden_rag_msa",
            hardware_bracket="gpu_pro_24gb",
            parameters={"query": q_msa, "top_k": 4},
        ).model_dump(),
    ).json()
    assert res_a["status"] == "completed", res_a.get("error_message")
    sa = res_a["summary"]

    print(
        f"\n[Qwen3 Hybrid RAG Golden - Query A (MSA Contract)]\n"
        f"  Docs/Chunks    -> {sa['documents_indexed']} docs / {sa['total_chunks_indexed']} chunks (cache_hit={sa['index_cache_hit']})\n"
        f"  Top Rerank     -> {sa['top_rerank_score']:.4f} | Groundedness={sa['groundedness_score']:.4f} | Gen='{sa['generator_used']}'\n"
        f"  Top Citations  -> {[ (c['citation_tag'], c['doc_name'], c['rerank_score']) for c in sa['citations'] ]}\n"
        f"  Answer         -> {sa['synthesized_answer'][:240]}"
    )

    assert sa["documents_indexed"] == 5
    assert sa["top_rerank_score"] >= 0.45
    assert sa["groundedness_score"] >= 0.65
    top_docs_a = [c["doc_name"] for c in sa["citations"][:2]]
    assert "Master_Enterprise_MSA_2026.md" in top_docs_a
    assert "12" in sa["synthesized_answer"] and "25%" in sa["synthesized_answer"]

    # Guarantee every verbatim_quote is an exact character-offset substring of chunk_text!
    for cit in sa["citations"]:
        s_i, e_i = cit["quote_start_char"], cit["quote_end_char"]
        assert cit["chunk_text"][s_i:e_i] == cit["verbatim_quote"]

    # 2. Query B: Cross-Modal Whisper `audio_events.parquet` Transcript + Cold-Chain SOP Synthesis (plus S3 Vector Cache Hit!)
    q_cross = "Which error code tripped the Bay 3 chiller compressor on the incident call, which lot was moved in 11 minutes, and does 11 minutes require filing quarantine form QF-88B under the 18-minute SOP rule?"
    res_b = client.post(
        "/v1/predict",
        json=PredictRequest(
            request_id="golden_rag_crossmodal",
            input_uri=pack_uri,
            output_prefix="runs/golden_rag_crossmodal",
            hardware_bracket="gpu_pro_24gb",
            parameters={"query": q_cross, "top_k": 4},
        ).model_dump(),
    ).json()
    assert res_b["status"] == "completed", res_b.get("error_message")
    sb = res_b["summary"]

    print(
        f"\n[Qwen3 Hybrid RAG Golden - Query B (Whisper Parquet + SOP Cross-Modal)]\n"
        f"  S3 Cache Hit   -> {sb['index_cache_hit']} ({res_b['execution_time_ms']} ms)\n"
        f"  Top Citations  -> {[ (c['citation_tag'], c['doc_name'], c['location_label'], c['rerank_score']) for c in sb['citations'] ]}\n"
        f"  Answer         -> {sb['synthesized_answer'][:260]}"
    )

    assert sb["index_cache_hit"] is True
    cited_docs_b = {c["doc_name"] for c in sb["citations"]}
    assert "Bay3_Incident_Call_Transcript.parquet" in cited_docs_b
    assert "Warehouse_ColdChain_SOP_v4.txt" in cited_docs_b
    assert "E-407" in sb["synthesized_answer"] or any("E-407" in c["verbatim_quote"] for c in sb["citations"])

    pq_df = pl.read_parquet(io.BytesIO(store.download_bytes(res_b["output_artifact_uri"])))
    assert pq_df.height == 4
