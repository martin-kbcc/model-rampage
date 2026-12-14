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
    OptimizationConstraintStatus,
    OptimizationDecisionItem,
    PredictRequest,
    PredictResponse,
    PrescriptiveOptimizationSummary,
)


def _build_stub_optimizer_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-optimizer",
            display_name="HiGHS Prescriptive MILP Optimizer",
            domain="optimization",
            models=["HiGHS-MILP-1.8"],
            licenses=["MIT"],
            accepted_extensions=[".csv", ".parquet"],
            hardware_bracket="cpu",
            description="Prescriptive MILP optimization service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        store = ArtifactStore()
        df = pl.DataFrame(
            {
                "item_id": ["SKU_201", "SKU_102", "SKU_401"],
                "label": ["Arabica Reserve 1kg", "Commercial Grinder X2", "Patio Heater Tower"],
                "category": ["Consumables", "Appliances", "Seasonal"],
                "min_bound": [40.0, 5.0, 0.0],
                "max_bound": [260.0, 34.0, 30.0],
                "recommended_units": [260.0, 34.0, 0.0],
                "baseline_units": [180.0, 34.0, 12.0],
                "delta_vs_baseline_units": [80.0, 0.0, -12.0],
                "unit_cost": [14.0, 260.0, 310.0],
                "unit_net_benefit": [13.46, 146.05, 74.95],
                "allocated_cost": [3640.0, 8840.0, 0.0],
                "expected_net_benefit": [3500.9, 4965.7, 0.0],
                "fulfillment_pct": [100.0, 100.0, 0.0],
                "allocation_status": ["full_demand", "full_demand", "skipped"],
            }
        )
        pq_buf = io.BytesIO()
        df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/optimal_plan.parquet")
        cv_uri = store.put_json(
            {"chart_type": "prescriptive_optimization", "decisions": [], "constraints": [], "sensitivity_curve": []},
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=14.2,
            summary=PrescriptiveOptimizationSummary(
                model_used="HiGHS Branch-and-Cut MILP Solver",
                solver_status="optimal",
                objective_sense="maximize",
                integer_decisions=True,
                num_decision_items=18,
                funded_items_count=16,
                full_demand_items_count=13,
                optimal_objective_value=32850.4,
                baseline_objective_value=27410.0,
                net_gain_vs_baseline=5440.4,
                improvement_vs_baseline_pct=19.85,
                total_budget_used=44982.0,
                total_budget_limit=45000.0,
                optimality_gap_pct=0.0,
                constraints=[
                    OptimizationConstraintStatus(
                        name="Total Budget (unit_cost_usd)",
                        used=44982.0,
                        limit=45000.0,
                        utilization_pct=99.96,
                        is_binding=True,
                        marginal_shadow_value=0.561,
                    )
                ],
                plan_parquet_uri=pq_uri,
                top_decisions=[
                    OptimizationDecisionItem(
                        item_id="SKU_102",
                        label="Commercial Grinder X2",
                        category="Appliances",
                        min_bound=5.0,
                        max_bound=34.0,
                        recommended_units=34.0,
                        unit_cost=260.0,
                        unit_net_benefit=146.05,
                        allocated_cost=8840.0,
                        expected_net_benefit=4965.7,
                        fulfillment_pct=100.0,
                        allocation_status="full_demand",
                    )
                ],
            ),
        )

    return stub


def _opt_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_prescriptive_optimization" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_prescriptive_optimization",
                    args=json.dumps({"total_budget": 45000.0, "secondary_limit": 82.0}),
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
                            "sql_query": "SELECT category, SUM(allocated_cost) AS spend, SUM(expected_net_benefit) AS profit FROM dataset GROUP BY category ORDER BY profit DESC"
                        }
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[
            TextPart(
                content="HiGHS MILP unlocked $32,850.40 optimal net profit (+$5,440.40 / +19.85% over baseline) within the $45,000 budget."
            )
        ]
    )


def test_prescriptive_milp_optimizer_chains_into_duckdb_category_sql() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-optimizer": httpx.ASGITransport(app=_build_stub_optimizer_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_opt_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    up_resp = client.post("/v1/uploads/sample-optimization")
    assert up_resp.status_code == 200
    assert up_resp.json()["profile"]["suggested_domain"] == "optimization"

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Find the optimal integer SKU replenishment quantities under a $45,000 budget and 82 m3 space cap, then summarize spend and profit by category via SQL.",
            "artifact_uri": up_resp.json()["artifact_uri"],
        },
    )
    assert chat_resp.status_code == 200, chat_resp.text
    body = chat_resp.json()
    assert "+19.85%" in body["reply"]
    assert body["active_output_uri"].endswith("optimal_plan.parquet")
    print("\n[SKU Replenishment CSV -> HiGHS MILP Optimizer -> optimal_plan.parquet -> DuckDB SQL] Chain PASSED!")
