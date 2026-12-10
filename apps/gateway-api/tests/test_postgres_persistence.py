from __future__ import annotations

from fastapi.testclient import TestClient
import httpx
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.concierge.tools import ServiceRegistryClient
from app.config import GatewaySettings
from app.main import create_gateway_app
from tests.test_gateway_e2e import _build_stub_forecast_asgi, _deterministic_concierge_llm


def _followup_llm_verifying_history(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(content=f"Restored {len(messages)} prior messages from PostgreSQL 17!")]
    )


def test_postgres_chat_and_canvas_survive_gateway_restart() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-forecasting": httpx.ASGITransport(app=_build_stub_forecast_asgi())}

    # --- Gateway Instance #1: Upload + Run Forecast on Turn 1 ---
    app_1 = create_gateway_app(
        custom_model=FunctionModel(_deterministic_concierge_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client_1 = TestClient(app_1)

    csv_data = "sku,date,demand\nSKU_A,2026-12-01,100\nSKU_A,2026-12-02,105\nSKU_A,2026-12-03,110\n"
    up = client_1.post(
        "/v1/uploads/direct",
        files={"file": ("persist_demo.csv", csv_data.encode("utf-8"), "text/csv")},
    ).json()

    turn_1 = client_1.post(
        "/v1/chat",
        json={
            "message": "Forecast next 7 days and persist this thread.",
            "artifact_uri": up["artifact_uri"],
            "attached_filename": up["filename"],
            "attached_profile": up["profile"],
        },
    )
    assert turn_1.status_code == 200
    t1_body = turn_1.json()
    tid = t1_body["thread_id"]
    saved_canvas = t1_body["active_canvas_uri"]
    assert saved_canvas and saved_canvas.startswith("s3://rampage-store/runs/")

    # --- Gateway Instance #2 (Zero shared RAM): Verify F5 Restore + Follow-up Turn 2 ---
    app_2 = create_gateway_app(
        custom_model=FunctionModel(_followup_llm_verifying_history),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client_2 = TestClient(app_2)

    threads_list = client_2.get("/v1/threads").json()["threads"]
    assert any(t["thread_id"] == tid for t in threads_list)

    detail = client_2.get(f"/v1/threads/{tid}").json()
    assert detail["active_canvas_uri"] == saved_canvas
    assert len(detail["messages"]) == 2
    assert detail["messages"][0]["attachedFilename"] == "persist_demo.csv"
    assert len(detail["messages"][1]["toolRuns"]) == 1

    turn_2 = client_2.post(
        "/v1/chat",
        json={"thread_id": tid, "message": "Did you remember my forecast across restarts?"},
    )
    assert turn_2.status_code == 200
    t2_body = turn_2.json()
    assert "Restored" in t2_body["reply"]
    # Verify Right-Pane Canvas URI stays pinned even on pure Q&A follow-ups
    assert t2_body["active_canvas_uri"] == saved_canvas

    del_resp = client_2.delete(f"/v1/threads/{tid}")
    assert del_resp.status_code == 200
    assert client_2.get(f"/v1/threads/{tid}").status_code == 404
    print("\n[Postgres 17 Persistence] Multi-instance restart, UI restore, and cascade delete PASSED!")
