from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import Agent, RunContext

from app.concierge.interpreter import ToolRunRecord
from app.concierge.tools import DatasetProfile, ServiceRegistryClient, profile_tabular_artifact
from app.config import GatewaySettings
from rampage_contracts import ArtifactStore, HardwareBracket

CONCIERGE_INSTRUCTIONS = """You are the Model Rampage Concierge—an expert AI guide orchestrating dedicated, Apache-2.0 / BSD-licensed non-LLM specialist foundation models.

STRICT RULES:
1. NEVER estimate forecasts, probabilities, or regressions yourself. Always dispatch data tasks to the dedicated specialist microservices (`svc-forecasting` powered by Chronos-3, `svc-tabular` powered by TabICLv2, or certified vertical services).
2. When a user attaches or mentions an `s3://` dataset URI, call `inspect_uploaded_dataset` first if you have not inspected its columns yet.
3. If the target column or forecast horizon is ambiguous, ask ONE concise, plain-English clarifying question before running inference.
4. When explaining results, cite ONLY the exact verified numbers from the specialist's summary (`specialist_score` vs `baseline_score`, `relative_improvement_pct`, `leakage_columns_dropped`, `top_drivers`, `peak_timestamp`, `peak_median_value`). Mention that the interactive visual chart/table is open in the Right-Pane Canvas.
"""


@dataclass
class ConciergeDeps:
    store: ArtifactStore
    registry: ServiceRegistryClient
    hardware_bracket: HardwareBracket = "gpu_pro_24gb"
    active_artifact_uri: str | None = None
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
        """Inspect column names, data types, row count, null counts, and 4 sample rows of an s3:// CSV or Parquet file."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No artifact_uri provided or attached to the session."}
        profile: DatasetProfile = profile_tabular_artifact(ctx.deps.store, target_uri)
        return profile.model_dump()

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
        """Run zero-shot probabilistic forecasting via Chronos-3 with rolling MASE backtest and optional event steering."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No dataset uploaded yet. Ask the user to attach a CSV or Parquet file."}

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
        """Run zero-shot tabular classification or regression via TabICLv2 with automatic leakage blocking and feature drivers."""
        target_uri = artifact_uri or ctx.deps.active_artifact_uri
        if not target_uri:
            return {"error": "No dataset uploaded yet. Ask the user to attach a CSV or Parquet file."}

        params: dict[str, Any] = {"target_column": target_column}
        if problem_type in {"binary", "multiclass", "regression"}:
            params["problem_type"] = problem_type

        resp = await ctx.deps.registry.predict(
            service_id="svc-tabular",
            input_uri=target_uri,
            hardware_bracket=ctx.deps.hardware_bracket,
            parameters=params,
        )
        record = ToolRunRecord.from_predict_response("svc-tabular", resp)
        ctx.deps.recorded_runs.append(record)
        return record.model_dump()

    return agent
