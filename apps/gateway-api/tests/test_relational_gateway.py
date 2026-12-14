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
    RelationalEdgeInfo,
    RelationalSummary,
)


def _build_stub_relational_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-relational",
            display_name="RelICL Multi-Table TabICLv2 Engine",
            domain="relational",
            models=["RelICL-Graph-Harness", "TabICLv2"],
            licenses=["Apache-2.0", "MIT"],
            accepted_extensions=[".zip", ".sqlite", ".csv", ".parquet"],
            description="Multi-table relational prediction service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        assert req.input_uri.startswith("s3://") and req.input_uri.endswith(".zip"), req.input_uri
        assert "table_uris" not in req.parameters, req.parameters
        store = ArtifactStore()
        df = pl.DataFrame(
            {
                "account_id": ["ACC_1320", "ACC_1321", "ACC_1322"],
                "plan_tier": ["enterprise", "growth", "starter"],
                "predicted_label": ["1", "0", "1"],
                "predicted_probability": [0.94, 0.11, 0.88],
            }
        )
        pq_buf = io.BytesIO()
        df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/relational_predictions.parquet")

        cv_uri = store.put_json(
            {
                "chart_type": "relational_graph",
                "single_table_score": 0.56,
                "relicl_score": 0.94,
                "edges": [],
                "table_attributions": [],
                "preview_rows": [],
            },
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=812.0,
            summary=RelationalSummary(
                model_used="RelICL Multi-Table Graph Engine + TabICLv2",
                target_table="accounts",
                target_column="account_default",
                problem_type="binary",
                tables_count=4,
                total_rows_across_tables=3680,
                max_hop_depth=2,
                metric_name="ROC-AUC",
                single_table_score=0.56,
                relicl_score=0.94,
                relative_lift_pct=67.86,
                scored_entities_count=3,
                predictions_parquet_uri=pq_uri,
                edges=[
                    RelationalEdgeInfo(
                        child_table="order_disputes",
                        fk_column="order_id",
                        parent_table="orders",
                        pk_column="order_id",
                        hop_depth=2,
                    )
                ],
            ),
        )

    return stub


def _rel_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_relational_prediction" not in called:
        return ModelResponse(parts=[ToolCallPart(tool_name="run_relational_prediction", args=json.dumps({"target_table": "accounts", "target_column": "accounts.account_default", "table_uris": ["accounts.csv", "orders.csv", "order_disputes.csv", "support_tickets.csv"], "artifact_uri": "sample_fintech_4table_snowflake.zip"}))])
    if "query_dataset_sql" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="query_dataset_sql",
                    args=json.dumps(
                        {"sql_query": "SELECT account_id, predicted_probability FROM dataset WHERE predicted_probability >= 0.85 ORDER BY predicted_probability DESC"}
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[TextPart(content="RelICL lifted ROC-AUC from 0.56 to 0.94 (+67.86%); top high-risk accounts are ACC_1320 (0.94) and ACC_1322 (0.88).")]
    )


def test_relational_zip_relicl_chains_into_duckdb_sql() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-relational": httpx.ASGITransport(app=_build_stub_relational_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_rel_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    up_resp = client.post("/v1/uploads/sample-relational")
    assert up_resp.status_code == 200
    assert up_resp.json()["profile"]["suggested_domain"] == "relational"

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Predict account_default across all 4 tables with RelICL and list accounts with >=85% default probability via SQL.",
            "artifact_uri": up_resp.json()["artifact_uri"],
        },
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert "ACC_1320" in body["reply"]
    assert body["active_output_uri"].endswith("relational_predictions.parquet")
    print("\n[4-Table Snowflake ZIP -> RelICL + TabICLv2 -> relational_predictions.parquet -> DuckDB SQL] Chain PASSED!")
