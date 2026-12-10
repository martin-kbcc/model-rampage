from __future__ import annotations

import io
import uuid
from typing import Any

import httpx
import polars as pl
from pydantic import BaseModel

from app.config import RegisteredService
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    HardwareBracket,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    null_count: int
    n_unique: int


class DatasetProfile(BaseModel):
    artifact_uri: str
    row_count: int
    column_count: int
    columns: list[ColumnProfile]
    sample_rows: list[dict[str, Any]]
    suggested_domain: str


def profile_tabular_artifact(store: ArtifactStore, artifact_uri: str) -> DatasetProfile:
    """Profiles schema & sample headers in milliseconds via Polars without exposing full rows to the LLM."""
    raw = store.download_bytes(artifact_uri)
    lower = artifact_uri.lower()
    if lower.endswith(".parquet"):
        df = pl.read_parquet(io.BytesIO(raw))
    elif lower.endswith(".csv"):
        df = pl.read_csv(io.BytesIO(raw), infer_schema_length=2000, try_parse_dates=True)
    else:
        raise ValueError(f"Profiler expects .csv or .parquet, got: {artifact_uri}")

    cols: list[ColumnProfile] = []
    has_temporal = False
    for name, dtype in df.schema.items():
        dtype_str = str(dtype)
        if any(tok in dtype_str.lower() for tok in ("date", "time")) or name.lower() in {
            "date",
            "timestamp",
            "ds",
            "datetime",
        }:
            has_temporal = True
        cols.append(
            ColumnProfile(
                name=name,
                dtype=dtype_str,
                null_count=int(df[name].null_count()),
                n_unique=int(df[name].n_unique()),
            )
        )

    suggested = "forecasting" if (has_temporal and df.width <= 6) else "tabular"
    return DatasetProfile(
        artifact_uri=artifact_uri,
        row_count=df.height,
        column_count=df.width,
        columns=cols,
        sample_rows=df.head(4).to_dicts(),
        suggested_domain=suggested,
    )


class ServiceRegistryClient:
    """Calls independent BentoML/FastAPI inference microservices locally or in the cloud."""

    def __init__(
        self,
        services: dict[str, RegisteredService],
        transports: dict[str, httpx.AsyncBaseTransport] | None = None,
    ) -> None:
        self.services = services
        self._transports = transports or {}

    def _client(self, service_id: str) -> tuple[RegisteredService, httpx.AsyncClient]:
        if service_id not in self.services:
            raise KeyError(f"Service '{service_id}' is not enabled in services_registry.yaml")
        svc = self.services[service_id]
        transport = self._transports.get(service_id)
        client = httpx.AsyncClient(
            base_url=svc.base_url,
            timeout=svc.timeout_s,
            transport=transport,
        )
        return svc, client

    async def list_capabilities(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for sid, svc in self.services.items():
            _, client = self._client(sid)
            async with client:
                try:
                    resp = await client.get("/v1/capabilities")
                    resp.raise_for_status()
                    spec = CapabilitySpec.model_validate(resp.json())
                    results.append({**spec.model_dump(), "status": "online", "endpoint": svc.base_url})
                except Exception as exc:
                    results.append(
                        {
                            "service_id": sid,
                            "display_name": svc.display_name,
                            "domain": svc.domain,
                            "status": "offline",
                            "endpoint": svc.base_url,
                            "error": str(exc),
                        }
                    )
        return results

    async def validate(
        self,
        service_id: str,
        input_uri: str,
        parameters: dict[str, Any] | None = None,
    ) -> ValidateResponse:
        _, client = self._client(service_id)
        req = ValidateRequest(input_uri=input_uri, parameters=parameters or {})
        async with client:
            resp = await client.post("/v1/validate", json=req.model_dump())
            resp.raise_for_status()
            return ValidateResponse.model_validate(resp.json())

    async def predict(
        self,
        service_id: str,
        input_uri: str,
        hardware_bracket: HardwareBracket = "gpu_pro_24gb",
        parameters: dict[str, Any] | None = None,
        context_notes: str | None = None,
    ) -> PredictResponse:
        _, client = self._client(service_id)
        req_id = f"run_{uuid.uuid4().hex[:10]}"
        req = PredictRequest(
            request_id=req_id,
            input_uri=input_uri,
            output_prefix=f"runs/{req_id}",
            hardware_bracket=hardware_bracket,
            parameters=parameters or {},
            context_notes=context_notes,
        )
        async with client:
            resp = await client.post("/v1/predict", json=req.model_dump())
            resp.raise_for_status()
            return PredictResponse.model_validate(resp.json())
