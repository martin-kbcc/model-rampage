import socket
import time
from rampage_contracts import (
    ArtifactStore,
    BacktestMetrics,
    ForecastSummary,
    PredictRequest,
    PredictResponse,
)


def _wait_for_port(host: str, port: int, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.5):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"Service {host}:{port} did not become ready within {timeout_s}s")


def test_pydantic_discriminated_contracts() -> None:
    req = PredictRequest(
        request_id="req_001",
        input_uri="s3://rampage-store/uploads/sales.csv",
        output_prefix="runs/req_001",
        parameters={"horizon": 30},
        context_notes="Cyber Monday promo on Nov 30",
    )
    resp = PredictResponse(
        request_id=req.request_id,
        status="completed",
        output_artifact_uri="s3://rampage-store/runs/req_001/forecast.parquet",
        canvas_payload_uri="s3://rampage-store/runs/req_001/canvas.json",
        execution_time_ms=842.5,
        summary=ForecastSummary(
            model_used="amazon/chronos-3-base",
            series_count=12,
            horizon=30,
            frequency="1d",
            context_note_applied=req.context_notes,
            backtest=BacktestMetrics(
                metric_name="MASE",
                specialist_score=0.68,
                baseline_name="SeasonalNaive",
                baseline_score=1.00,
                relative_improvement_pct=32.0,
            ),
        ),
    )
    rehydrated = PredictResponse.model_validate_json(resp.model_dump_json())
    assert rehydrated.summary is not None
    assert rehydrated.summary.domain == "forecasting"
    assert rehydrated.summary.backtest.relative_improvement_pct == 32.0


def test_local_infra_ports_and_s3_roundtrip() -> None:
    for host, port in [("127.0.0.1", 5432), ("127.0.0.1", 6379), ("127.0.0.1", 9000)]:
        _wait_for_port(host, port)

    store = ArtifactStore()
    store.ensure_bucket()
    uri = store.put_json({"hello": "model-rampage", "storage": "rustfs"}, "smoke/layer1_check.json")
    assert uri == "s3://rampage-store/smoke/layer1_check.json"
    assert store.get_json(uri)["storage"] == "rustfs"

    upload_url, target_uri = store.presign_upload("uploads/demo.csv", content_type="text/csv")
    assert "http://localhost:9000/rampage-store/uploads/demo.csv" in upload_url
    assert target_uri == "s3://rampage-store/uploads/demo.csv"
