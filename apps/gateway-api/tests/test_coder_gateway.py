from __future__ import annotations

import io
import json
import zipfile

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
    CodeEngineeringSummary,
    CodeFileChangeItem,
    PredictRequest,
    PredictResponse,
)


def _build_stub_coder_asgi() -> FastAPI:
    stub = FastAPI()

    @stub.get("/v1/capabilities", response_model=CapabilitySpec)
    def caps() -> CapabilitySpec:
        return CapabilitySpec(
            service_id="svc-coder",
            display_name="Qwen3-Coder-30B-A3B 4-bit Private Software & Data Engineering Studio",
            domain="coding",
            models=["cyankiwi/Qwen3-Coder-30B-A3B-Instruct-AWQ-4bit"],
            licenses=["Apache-2.0"],
            accepted_extensions=[".zip", ".py", ".sql", ".ts", ".tsx"],
            description="Private repository indexing, patching, and sandbox verification studio",
        )

    @stub.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        store = ArtifactStore()
        z_buf = io.BytesIO()
        with zipfile.ZipFile(z_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("src/invoice_reconciler.py", b"# fixed net taxable tax & safe credit memo\n")
            zf.writestr("src/tier_discounts.py", b"# fixed >= boundaries & immutable overrides\n")
        patched_uri = store.upload_bytes(z_buf.getvalue(), f"{req.output_prefix}/patched_repo.zip")

        df = pl.DataFrame(
            {
                "file_path": ["src/invoice_reconciler.py", "src/tier_discounts.py"],
                "language": ["python", "python"],
                "change_type": ["modified", "modified"],
                "lines_added": [6, 5],
                "lines_removed": [3, 4],
                "syntax_valid": [True, True],
                "symbols_count": [2, 1],
                "unified_diff": ["@@ -30,2 +30,4 @@", "@@ -8,3 +8,4 @@"],
            }
        )
        pq_buf = io.BytesIO()
        df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(pq_buf.getvalue(), f"{req.output_prefix}/code_changes.parquet")
        cv_uri = store.put_json(
            {"chart_type": "code_studio", "files": []},
            f"{req.output_prefix}/canvas.json",
        )

        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=cv_uri,
            execution_time_ms=1420.0,
            summary=CodeEngineeringSummary(
                model_used="cyankiwi/Qwen3-Coder-30B-A3B-Instruct-AWQ-4bit",
                hardware_profile="GPU-1 24GB Full-Power MoE (4-bit AWQ · 30.5B / 3.3B Active)",
                task_prompt=str(req.parameters.get("task_prompt") or ""),
                solution_overview="Fixed >= tier cutoffs, mutable default dict leak, post-discount tax, and credit-memo zero division.",
                repo_files_indexed=5,
                context_files_selected=5,
                files_changed_count=2,
                total_lines_added=11,
                total_lines_removed=7,
                syntax_checks_passed=True,
                verification_status="tests_passed",
                initial_tests_passed=1,
                initial_tests_failed=3,
                sandbox_tests_passed=4,
                sandbox_tests_failed=0,
                self_repair_attempts=0,
                generation_tok_per_s=142.5,
                patched_archive_uri=patched_uri,
                changes_parquet_uri=pq_uri,
                file_changes=[
                    CodeFileChangeItem(
                        file_path="src/invoice_reconciler.py",
                        language="python",
                        change_type="modified",
                        lines_added=6,
                        lines_removed=3,
                        syntax_valid=True,
                        symbols_touched=["reconcile_invoice"],
                        unified_diff="@@ -30,2 +30,4 @@",
                    )
                ],
            ),
        )

    return stub


def _coder_to_sql_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    called = [
        part.tool_name
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ToolCallPart)
    ]
    if "run_code_engineering_studio" not in called:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="run_code_engineering_studio",
                    args=json.dumps({"task_prompt": "Fix all failing invoice reconciliation unit tests."}),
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
                            "sql_query": "SELECT file_path, change_type, lines_added, lines_removed FROM dataset WHERE change_type != 'unchanged' ORDER BY file_path"
                        }
                    ),
                )
            ]
        )
    return ModelResponse(
        parts=[
            TextPart(
                content="Qwen3-Coder-30B-A3B fixed 2 files (+11/-7 lines) and all 4/4 pytest tests now pass in the sandbox."
            )
        ]
    )


def test_private_code_studio_indexes_zip_repo_chains_duckdb_diff_sql_and_downloads_patched_zip() -> None:
    settings = GatewaySettings()
    services = settings.load_services()
    transports = {"svc-coder": httpx.ASGITransport(app=_build_stub_coder_asgi())}

    gateway = create_gateway_app(
        custom_model=FunctionModel(_coder_to_sql_llm),
        registry_client=ServiceRegistryClient(services=services, transports=transports),
    )
    client = TestClient(gateway)

    # Verify .zip repo WITH README.md + .py files classifies strictly as "coding" (not "rag" or "batch"!)
    up_resp = client.post("/v1/uploads/sample-coder")
    assert up_resp.status_code == 200
    assert up_resp.json()["profile"]["suggested_domain"] == "coding"

    chat_resp = client.post(
        "/v1/chat",
        json={
            "message": "Fix all failing pytest tests in this invoice reconciliation repo and summarize modified files via SQL.",
            "artifact_uri": up_resp.json()["artifact_uri"],
        },
    )
    assert chat_resp.status_code == 200, chat_resp.text
    body = chat_resp.json()
    assert "4/4 pytest" in body["reply"]
    assert body["active_output_uri"].endswith("code_changes.parquet")

    # Verify patched_repo.zip download endpoint works
    patched_uri = body["tool_runs"][0]["summary"]["patched_archive_uri"]
    dl_resp = client.get("/v1/uploads/download-archive", params={"uri": patched_uri})
    assert dl_resp.status_code == 200
    assert dl_resp.headers["content-type"] == "application/zip"
    print("\n[Buggy Repo ZIP -> Qwen3-Coder-30B-A3B Studio -> code_changes.parquet -> DuckDB SQL + Patched ZIP] Chain PASSED!")
