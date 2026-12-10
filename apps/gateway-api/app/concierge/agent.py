from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import uuid

from pydantic_ai import Agent, RunContext

from app.concierge.interpreter import ToolRunRecord
from app.concierge.sql_engine import execute_readonly_duckdb_sql
from app.concierge.tools import DatasetProfile, ServiceRegistryClient, profile_tabular_artifact
from app.config import GatewaySettings
from rampage_contracts import ArtifactStore, HardwareBracket

CONCIERGE_INSTRUCTIONS = """You are the Model Rampage Concierge—an expert AI guide orchestrating dedicated, MIT / Apache-2.0 / BSD-licensed non-LLM specialist foundation models and zero-copy analytical tools.

STRICT RULES:
1. PREDICTIVE & DOCUMENT TASKS: NEVER estimate forecasts, probabilities, regressions, or PDF table extractions yourself. Dispatch:
   - Unstructured documents (`.pdf`, `.docx`, `.pptx`, `.png`, `.jpg`) -> `run_document_extraction` (IBM Docling).
   - Time-series forecasting -> `run_time_series_forecast` (Chronos-3).
   - Tabular classification/regression -> `run_tabular_prediction` (TabICLv2).
2. MULTI-MODEL DOCUMENT CHAINING: When `run_document_extraction` extracts tables from a PDF/invoice, it saves each table as a typed `.parquet` URI in `summary.tables` and automatically promotes the primary table as the active dataset. You can IMMEDIATELY query any extracted `parquet_uri` with `query_dataset_sql`, forecast it with `run_time_series_forecast`, or score it with `run_tabular_prediction`!
3. SMART PROFILING: For `.csv` or `.parquet` datasets, call `inspect_uploaded_dataset` first to check `candidate_targets`, `unlabeled_tail_rows`, and `hygiene_warnings`.
4. EXPLORATORY DATA & RESULTS Q&A: Use `query_dataset_sql` (read-only DuckDB SQL over `dataset` and `predictions`) for sums, averages, filters, joins, and top-N rankings. You may pass `artifact_uri` to `query_dataset_sql` to query a specific extracted PDF table (`table_0.parquet`, `table_1.parquet`, etc.).
5. GROUNDED NUMBERS ONLY: Cite ONLY exact verified numbers from tool outputs and mention that the interactive visual explorer is open in the Right-Pane Canvas.
"""


@dataclass
class ConciergeDeps:
    store: ArtifactStore
    registry: ServiceRegistryClient
    hardware_bracket: HardwareBracket = "gpu_pro_24gb"
    active_artifact_uri: str | None = None
    active_output_uri: str | None = None
    recorded_runs: list[ToolRunRecord] = field(default_factory=list)


def build_openai_compatible_model(settings: GatewaySettings) -> Any:
    try:
        from pydantic_ai.models.openai import OpenAIChatModel as ModelCls
    except ImportError:
        from pydantic_ai.models.openai import OpenAIModel as ModelCls  # type: ignore[no-redef]

    try:
        from pydantic_ai.providers.openai import OpenAIProvider

        provider = OpenAIProvider(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
        return ModelCls(settings.llm_model, provider=provider)
    except ImportError:
        return ModelCls(
            settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
        )


def create_concierge_agent(model: Any) -> Agent[ConciergeDeps, str]:
    agent: Agent[ConciergeDeps, str] = Agent(
        model=model,
        deps_type=ConciergeDeps,
        system_prompt=CONCIERGE_INSTRUCTIONS,
    )

    @agent.tool
    async def list_specialist_capabilities(ctx: RunContext[ConciergeDeps]) -> list[dict[str, Any]]:
        """List all available zero-shot specialist microservices, models, licenses, and online status."""
        return await ctx.deps.registry.list_capabilities()

    @agent.tool
    def inspect_uploaded_dataset(
        ctx: RunContext[ConciergeDeps],
        artifact_uri: str | None = None,
    ) -> dict[str, Any]:
        """Inspect column roles, distributions, unlabeled scoring tails, ranked candidate targets, and hygiene/leak warnings."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No artifact_uri provided or attached to the session."}
        profile: DatasetProfile = profile_tabular_artifact(ctx.deps.store, target_uri)
        return profile.model_dump(mode="json")

    @agent.tool
    async def run_document_extraction(
        ctx: RunContext[ConciergeDeps],
        artifact_uri: str | None = None,
        do_ocr: bool | None = None,
        table_index: int | None = None,
    ) -> dict[str, Any]:
        """Extract structured Parquet tables and Markdown from a PDF, DOCX, PPTX, or invoice image via IBM Docling, promoting the primary Parquet table for immediate SQL, Chronos-3, or TabICLv2 analysis."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No document uploaded yet. Ask the user to attach a PDF, DOCX, or invoice image."}

        params: dict[str, Any] = {}
        if do_ocr is not None:
            params["do_ocr"] = do_ocr
        if table_index is not None:
            params["table_index"] = table_index

        resp = await ctx.deps.registry.predict(
            service_id="svc-documents",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_artifact_uri = resp.output_artifact_uri
            ctx.deps.active_output_uri = resp.output_artifact_uri

        record = ToolRunRecord.from_predict_response("svc-documents", resp)
        ctx.deps.recorded_runs.append(record)
        payload = record.model_dump()
        if resp.output_artifact_uri:
            payload["promoted_active_parquet_uri"] = resp.output_artifact_uri
            payload["active_table_profile"] = profile_tabular_artifact(
                ctx.deps.store, resp.output_artifact_uri
            ).model_dump(mode="json")
        return payload

    @agent.tool
    def query_dataset_sql(
        ctx: RunContext[ConciergeDeps],
        sql_query: str,
        artifact_uri: str | None = None,
        max_rows: int = 50,
    ) -> dict[str, Any]:
        """Run a read-only DuckDB SQL SELECT query over table `dataset` (active dataset or specific `artifact_uri` such as an extracted PDF table) and `predictions` (latest specialist output Parquet, if available)."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No dataset available yet. Upload a CSV/Parquet or extract a PDF table first."}

        try:
            preds_uri = ctx.deps.active_output_uri if ctx.deps.active_output_uri != target_uri else None
            res = execute_readonly_duckdb_sql(
                store=ctx.deps.store,
                sql_query=sql_query,
                dataset_uri=target_uri,
                predictions_uri=preds_uri,
                max_rows=max_rows,
            )
            ctx.deps.recorded_runs.append(
                ToolRunRecord(
                    service_id="duckdb-sql",
                    request_id=f"sql_{uuid.uuid4().hex[:10]}",
                    status="completed",
                    execution_time_ms=res.execution_time_ms,
                    summary={"model_used": f"DuckDB SQL ({res.row_count_returned} rows)"},
                )
            )
            return res.model_dump(mode="json")
        except Exception as exc:
            return {
                "error": f"{type(exc).__name__}: {exc}",
                "hint": "Write a single read-only DuckDB SELECT query against table `dataset` (or `predictions` if available).",
            }

    @agent.tool
    async def run_time_series_forecast(
        ctx: RunContext[ConciergeDeps],
        horizon: int = 14,
        artifact_uri: str | None = None,
        target_column: str | None = None,
        timestamp_column: str | None = None,
        id_column: str | None = None,
        context_notes: str | None = None,
    ) -> dict[str, Any]:
        """Run zero-shot probabilistic forecasting via Chronos-3 over the active CSV/Parquet dataset (including tables extracted from PDFs)."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No dataset uploaded yet. Ask the user to attach a file."}

        params: dict[str, Any] = {"horizon": horizon}
        if target_column:
            params["target_column"] = target_column
        if timestamp_column:
            params["timestamp_column"] = timestamp_column
        if id_column:
            params["id_column"] = id_column

        resp = await ctx.deps.registry.predict(
            service_id="svc-forecasting",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
            context_notes=context_notes,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri
        record = ToolRunRecord.from_predict_response("svc-forecasting", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    @agent.tool
    async def run_tabular_prediction(
        ctx: RunContext[ConciergeDeps],
        target_column: str,
        artifact_uri: str | None = None,
        problem_type: str | None = None,
    ) -> dict[str, Any]:
        """Run zero-shot tabular classification or regression via TabICLv2 over the active CSV/Parquet dataset (including tables extracted from PDFs)."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No dataset uploaded yet. Ask the user to attach a file."}

        params: dict[str, Any] = {"target_column": target_column}
        if problem_type in {"binary", "multiclass", "regression"}:
            params["problem_type"] = problem_type

        resp = await ctx.deps.registry.predict(
            service_id="svc-tabular",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        if resp.output_artifact_uri:
            ctx.deps.active_output_uri = resp.output_artifact_uri
        record = ToolRunRecord.from_predict_response("svc-tabular", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    return agent
