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
    SensorRootCauseItem,
    TelemetrySummary,
)


def _build_stub_telemetry_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-telemetry",
            display_name="Datadog Toto Multivariate Telemetry Engine",
            domain="telemetry",
            models=["Datadog/Toto-Open-Base-1.0"],
            licenses=["Apache-2.0"],
            accepted_extensions=[".csv", ".parquet"],
            description="Multivariate telemetry service",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        store = ArtifactStore()
        df = pl.DataFrame(
            {
                "step_idx": [228, 232, 235],
                "timestamp": ["2026-12-10T12:48:00", "2026-12-10T12:52:00", "2026-12-10T12:55:00"],
                "sensor": ["db_lock_wait_ms", "api_p99_latency_ms", "checkout_error_rate_pct"],
                "observed": [85.4, 602.1, 14.3],
                "toto_p50": [4.3, 49.0, 0.16],
                "anomaly_prob": [0.999999, 0.999998, 0.999999],
                "surprise_log10": [8.4, 7.9, 8.2],
                "is_anomaly": [True, True, True],
            }
        )
        pq_buf = io.BytesIO()
        df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/telemetry_anomalies.parquet")

        cv_uri = store.put_json(
            {
                "chart_type": "telemetry_anomalies",
                "primary_root_cause_sensor": "db_lock_wait_ms",
                "sensor_tracks": [],
                "root_cause_ranking": [],
            },
            f"{req.output_prefix}/canvas.json",
        )
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=148.0,
            summary=TelemetrySummary(
                model_used="Datadog Toto-Open-Base-1.0 (Cross-Variate Student-T)",
                num_sensors=10,
                num_timesteps=320,
                horizon=24,
                prob_threshold=0.999,
                peak_anomaly_prob=0.999999,
                anomalous_sensors_count=3,
                primary_root_cause_sensor="db_lock_wait_ms",
                incident_start_timestamp="2026-12-10T12:48:00",
                peak_surprise_score=8.4,
                anomalies_parquet_uri=pq_uri,
                root_cause_ranking=[
                    SensorRootCauseItem(
                        sensor="db_lock_wait_ms",
                        rank_by_onset=1,
                        onset_step=228,
                        onset_timestamp="2026-12-10T12:48:00",
                        lead_steps=7,
                        peak_step=243,
                        peak_timestamp="2026-12-10T13:03:00",
                        peak_anomaly_prob=0.999999,
                        peak_surprise=8.4,
                        observed_at_peak=85.4,
                        expected_p50_at_peak=4.3,
                    )
                ],
            ),
        )

    return stub


def _tel_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_multivariate_telemetry_analysis" not in called:
        return ModelResponse(parts=[ToolCallPart(tool_name="run_multivariate_telemetry_analysis", args="{}")])
    if "query_dataset_sql" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="query_dataset_sql",
                    args=json.dumps(
                        {"sql_query": "SELECT sensor, MAX(anomaly_prob) AS max_prob FROM predictions WHERE is_anomaly GROUP BY sensor ORDER BY max_prob DESC"}
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[TextPart(content="Datadog Toto identified db_lock_wait_ms as root cause (P_anomaly=99.9999%), leading checkout errors by 7 minutes.")]
    )


def test_pure_toto_telemetry_chains_into_duckdb_predictions_sql() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-telemetry": httpx.ASGITransport(app=_build_stub_telemetry_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_tel_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    up_resp = client.post("/v1/uploads/sample-telemetry")
    assert up_resp.status_code == 200

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Find which sensor triggered the incident cascade and query peak anomaly probability per sensor.",
            "artifact_uri": up_resp.json()["artifact_uri"],
        },
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert "db_lock_wait_ms" in body["reply"]
    assert body["active_output_uri"].endswith("telemetry_anomalies.parquet")
    print("\n[10-Sensor CSV -> Pure Datadog Toto -> telemetry_anomalies.parquet -> DuckDB SQL] Chain PASSED!")
