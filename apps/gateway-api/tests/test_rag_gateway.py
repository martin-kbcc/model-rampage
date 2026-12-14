from __future__ import annotations

import io
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import polars as pl
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.concierge.tools import ServiceRegistryClient
from app.config import GatewaySettings
from app.main import create_gateway_app
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    PredictRequest,
    PredictResponse,
    RagCitationItem,
    RagKnowledgeSummary,
)


def _build_stub_rag_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-rag",
            display_name="Private Hybrid BM25 + Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B Citation RAG",
            domain="rag",
            models=["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Reranker-0.6B"],
            licenses=["Apache-2.0"],
            accepted_extensions=[".md", ".txt", ".pdf", ".parquet", ".csv", ".zip"],
            description="Private hybrid citation RAG service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        # Verify @MyData catalog_dataset_slugs were resolved into parameters["corpus_uris"]!
        extra = req.parameters.get("corpus_uris") or []
        assert len(extra) == 1 and extra[0].startswith("s3://")

        store = ArtifactStore()
        df = pl.DataFrame(
            {
                "citation_tag": ["C1", "C2"],
                "rank": [1, 2],
                "doc_name": ["Master_Enterprise_MSA_2026.md", "Bay3_Incident_Call_Transcript.parquet"],
                "source_modality": ["document", "audio_transcript"],
                "section_title": ["Section 9. Security Incident Notification", "Speaker_2 (Ch-R)"],
                "location_label": ["Passage 2", "11.0s – 22.6s"],
                "bm25_score": [0.92, 0.88],
                "dense_score": [0.84, 0.81],
                "rrf_score": [0.98, 0.95],
                "rerank_score": [0.964, 0.931],
                "verbatim_quote": [
                    "Vendor must notify Customer within 12 hours of detection.",
                    "Bay 3 chiller compressor tripped on bearing overheat code E-407.",
                ],
                "chunk_text": [
                    "In the event of a confirmed incident, Vendor must notify Customer within 12 hours of detection.",
                    "[11.0s-22.6s] Speaker_2 (Ch-R): Bay 3 chiller compressor tripped on bearing overheat code E-407.",
                ],
            }
        )
        pq_buf = io.BytesIO()
        df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/rag_citations.parquet")
        cv_uri = store.put_json(
            {"chart_type": "rag_citations", "citations": []},
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=92.4,
            summary=RagKnowledgeSummary(
                model_used="Hybrid BM25 + Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B",
                embedding_model="Qwen/Qwen3-Embedding-0.6B",
                reranker_model="Qwen/Qwen3-Reranker-0.6B",
                generator_used="Qwen/Qwen3-8B-FP8 (Local Grounded SLM)",
                query=str(req.parameters.get("query") or ""),
                synthesized_answer="Breach notice is due within 12 hours [C1], and Bay 3 tripped on error code E-407 [C2].",
                abstained_unanswerable=False,
                groundedness_score=0.972,
                top_rerank_score=0.964,
                documents_indexed=5,
                total_chunks_indexed=18,
                hybrid_candidates_evaluated=16,
                index_cache_hit=False,
                citations_parquet_uri=pq_uri,
                citations=[
                    RagCitationItem(
                        citation_tag="C1",
                        rank=1,
                        doc_name="Master_Enterprise_MSA_2026.md",
                        source_modality="document",
                        section_title="Section 9. Security Incident Notification",
                        location_label="Passage 2",
                        bm25_score=0.92,
                        dense_score=0.84,
                        rrf_score=0.98,
                        rerank_score=0.964,
                        verbatim_quote="Vendor must notify Customer within 12 hours of detection.",
                        quote_start_char=38,
                        quote_end_char=95,
                        chunk_text="In the event of a confirmed incident, Vendor must notify Customer within 12 hours of detection.",
                    )
                ],
            ),
        )

    return stub


def _rag_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_rag_knowledge_qa" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_rag_knowledge_qa",
                    args=json.dumps(
                        {
                            "query": "What is the breach notification deadline and Bay 3 chiller error code?",
                            "catalog_dataset_slugs": ["@extra_sop_notes"],
                        }
                    ),
                )
            ]
        )
    if "query_dataset_sql" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="query_dataset_sql",
                    args=json.dumps(
                        {
                            "sql_query": "SELECT citation_tag, doc_name, source_modality, rerank_score FROM dataset ORDER BY rank ASC"
                        }
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[
            TextPart(
                content="Grounded RAG confirmed a 12-hour breach notice [C1] and error code E-407 [C2] at 97.2% faithfulness."
            )
        ]
    )


def test_private_hybrid_rag_chains_mydata_collections_and_duckdb_citations_sql() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-rag": httpx.ASGITransport(app=_build_stub_rag_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_rag_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    # Save a secondary policy note in My Data (/v1/datasets/upload) to verify @slug multi-collection RAG chaining
    ds_resp = client.post(
        "/v1/datasets/upload",
        files={"file": ("extra_sop_notes.md", b"# Addendum\nBackup vault B holds 500 vials.", "text/markdown")},
        data={"display_name": "Extra SOP Notes", "slug": "extra_sop_notes"},
    )
    assert ds_resp.status_code == 200

    up_resp = client.post("/v1/uploads/sample-rag")
    assert up_resp.status_code == 200
    assert up_resp.json()["profile"]["suggested_domain"] == "rag"

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Search this knowledge pack and @extra_sop_notes for the breach deadline and Bay 3 chiller code, then audit citations via SQL.",
            "artifact_uri": up_resp.json()["artifact_uri"],
        },
    )
    assert chat_resp.status_code == 200, chat_resp.text
    body = chat_resp.json()
    assert "97.2%" in body["reply"]
    assert body["active_output_uri"].endswith("rag_citations.parquet")
    print("\n[Knowledge Pack ZIP + @MyData -> Hybrid Qwen3 RAG -> rag_citations.parquet -> DuckDB SQL] Chain PASSED!")
