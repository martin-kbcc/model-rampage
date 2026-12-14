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
    CausalCustomerItem,
    CausalSegmentBreakdown,
    CausalUpliftSummary,
    PredictRequest,
    PredictResponse,
)


def _build_stub_causal_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-causal",
            display_name="CausalPFN Zero-Shot Causal Uplift Engine",
            domain="causal",
            models=["vdblm/causalpfn"],
            licenses=["Apache-2.0"],
            accepted_extensions=[".csv", ".parquet"],
            description="Zero-shot in-context causal CATE/ATE uplift service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        store = ArtifactStore()
        df = pl.DataFrame(
            {
                "entity_id": ["CUST_101", "CUST_102", "CUST_103", "CUST_104"],
                "uplift_segment": [
                    "Persuadables (Target Now)",
                    "Sure Things (Save Budget)",
                    "Do-Not-Disturb (Backfire Risk)",
                    "Persuadables (Target Now)",
                ],
                "recommended_action": [
                    "Send Offer / Intervene",
                    "Hold Offer (Wins Naturally)",
                    "Do Not Contact (Negative Effect)",
                    "Send Offer / Intervene",
                ],
                "should_treat": [1, 0, 0, 1],
                "baseline_control_outcome": [0.34, 0.89, 0.51, 0.41],
                "treated_expected_outcome": [0.76, 0.90, 0.31, 0.75],
                "cate_uplift": [0.42, 0.01, -0.20, 0.34],
                "cate_ci_low": [0.28, -0.06, -0.33, 0.21],
                "cate_ci_high": [0.56, 0.08, -0.07, 0.47],
                "unit_cost": [25.0, 25.0, 25.0, 25.0],
                "unit_profit": [105.0, 2.5, -50.0, 85.0],
                "expected_net_profit_lift": [80.0, -22.5, -75.0, 60.0],
            }
        )
        pq_buf = io.BytesIO()
        df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/causal_uplift.parquet")
        cv_uri = store.put_json(
            {"chart_type": "causal_uplift", "segments": [], "policy_curve": [], "customers": []},
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=85.0,
            summary=CausalUpliftSummary(
                model_used="CausalPFN (In-Context Amortized Transformer)",
                treatment_column="promo_discount_sent",
                outcome_column="renewed",
                outcome_kind="binary",
                historical_rows_used=440,
                rows_scored=440,
                treated_rate_pct=48.2,
                ate_estimate=0.114,
                naive_diff_in_means=-0.142,
                confounding_bias_detected=True,
                value_per_outcome_unit=250.0,
                treatment_cost_per_unit=25.0,
                persuadables_count=162,
                sure_things_count=128,
                lost_causes_count=96,
                do_not_disturb_count=54,
                optimal_policy_net_gain=8420.0,
                treat_all_net_gain=1540.0,
                savings_vs_treat_all=6880.0,
                budget_saved_pct=63.2,
                qini_auc_score=0.412,
                uplift_parquet_uri=pq_uri,
                segments=[
                    CausalSegmentBreakdown(
                        segment="Persuadables (Target Now)",
                        count=162,
                        share_pct=36.8,
                        mean_uplift=0.31,
                        mean_baseline_outcome=0.42,
                        net_profit_impact=8420.0,
                        recommended_action="Send Offer / Intervene",
                    )
                ],
                top_persuadables=[
                    CausalCustomerItem(
                        entity_id="CUST_101",
                        uplift_segment="Persuadables (Target Now)",
                        recommended_action="Send Offer / Intervene",
                        baseline_control_outcome=0.34,
                        treated_expected_outcome=0.76,
                        cate_uplift=0.42,
                        cate_ci_low=0.28,
                        cate_ci_high=0.56,
                        expected_net_profit_lift=80.0,
                    )
                ],
            ),
        )

    return stub


def _causal_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_causal_uplift_analysis" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_causal_uplift_analysis",
                    args=json.dumps({"value_per_outcome_unit": 250.0, "treatment_cost_per_unit": 25.0}),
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
                            "sql_query": "SELECT uplift_segment, COUNT(*) AS accounts, SUM(expected_net_profit_lift) AS net_lift FROM dataset GROUP BY uplift_segment ORDER BY net_lift DESC"
                        }
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[
            TextPart(
                content="CausalPFN corrected the -14.2% confounding trap to a true +11.4% ATE, saving 63.2% of promo budget (+$6,880 vs Treat-All)."
            )
        ]
    )


def test_confounded_promo_csv_causalpfn_chains_into_duckdb_quadrant_sql() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-causal": httpx.ASGITransport(app=_build_stub_causal_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_causal_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    up_resp = client.post("/v1/uploads/sample-causal")
    assert up_resp.status_code == 200
    assert up_resp.json()["profile"]["suggested_domain"] == "causal"

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Estimate the true causal effect of our $25 renewal discount (worth $250 per renewal) and list Persuadables vs Sure Things via SQL.",
            "artifact_uri": up_resp.json()["artifact_uri"],
        },
    )
    assert chat_resp.status_code == 200, chat_resp.text
    body = chat_resp.json()
    assert "63.2%" in body["reply"]
    assert body["active_output_uri"].endswith("causal_uplift.parquet")
    print("\n[Confounded Promo CSV -> CausalPFN -> causal_uplift.parquet -> DuckDB SQL] Chain PASSED!")
