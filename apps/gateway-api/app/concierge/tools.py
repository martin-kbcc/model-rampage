from __future__ import annotations

from datetime import date, datetime
import io
import math
import uuid
from typing import Any, Literal

import httpx
import numpy as np
import polars as pl
from pydantic import BaseModel, Field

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

SemanticRole = Literal[
    "identifier",
    "series_id",
    "timestamp",
    "binary_flag",
    "categorical",
    "numeric",
    "text",
    "constant",
]

ID_TOKENS = {"id", "uuid", "guid", "row_id", "index", "email", "phone"}
SERIES_ID_TOKENS = {"sku", "item_id", "series_id", "unique_id", "store_id", "product_id", "sensor_id"}
TEMPORAL_TOKENS = {"date", "timestamp", "ds", "datetime", "time", "observed_at"}
TABULAR_TARGET_TOKENS = {"target", "label", "churn", "y", "fraud", "default", "converted", "outcome", "class"}
FORECAST_TARGET_TOKENS = {"demand", "sales", "revenue", "value", "count", "quantity", "volume", "load"}


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    null_count: int
    null_pct: float = 0.0
    n_unique: int
    unlabeled_tail_rows: int = 0
    semantic_role: SemanticRole = "numeric"
    summary_stats: dict[str, Any] = Field(default_factory=dict)


class TargetCandidate(BaseModel):
    column: str
    inferred_task: Literal["forecasting", "binary", "multiclass", "regression"]
    confidence: Literal["high", "medium"]
    unlabeled_tail_rows: int = 0
    reason: str


class DatasetProfile(BaseModel):
    artifact_uri: str
    row_count: int
    column_count: int
    columns: list[ColumnProfile]
    sample_rows: list[dict[str, Any]]
    tail_sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    suggested_domain: str
    candidate_targets: list[TargetCandidate] = Field(default_factory=list)
    hygiene_warnings: list[str] = Field(default_factory=list)


def _json_clean_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, (datetime, date)):
                item[k] = v.isoformat()
            elif isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                item[k] = None
            else:
                item[k] = v
        cleaned.append(item)
    return cleaned


def _compute_trailing_nulls(s: pl.Series, row_count: int, null_count: int) -> int:
    if null_count == 0 or row_count == 0:
        return 0
    if null_count == row_count:
        return row_count
    return int(s.is_not_null().reverse().cast(pl.Int8).arg_max())


def _is_regular_time_axis(df: pl.DataFrame, col_name: str) -> bool:
    s = df[col_name]
    null_ratio = s.null_count() / max(df.height, 1)
    if null_ratio > 0.05:
        return False
    ts = s if s.dtype.is_temporal() else s.cast(pl.String).str.to_datetime(strict=False)
    uniq_ts = ts.drop_nulls().unique().sort()
    if uniq_ts.len() < 3:
        return False
    diffs = uniq_ts.to_physical().cast(pl.Int64).diff().drop_nulls()
    if diffs.len() == 0:
        return False
    vc = diffs.value_counts(sort=True)
    top_count = int(vc[vc.columns[1]][0])
    return (top_count / diffs.len()) >= 0.65


def profile_tabular_artifact(store: ArtifactStore, artifact_uri: str) -> DatasetProfile:
    """Smart Polars Semantic & Split Profiler: detects unlabeled tails, targets, leaks, and wide TS panels."""
    raw = store.download_bytes(artifact_uri)
    lower = artifact_uri.lower()
    doc_exts = (".pdf", ".docx", ".pptx", ".html", ".htm", ".png", ".jpg", ".jpeg")
    if lower.endswith(doc_exts):
        ext = "." + lower.rsplit(".", 1)[-1]
        kb = round(len(raw) / 1024.0, 1)
        return DatasetProfile(
            artifact_uri=artifact_uri,
            row_count=0,
            column_count=0,
            columns=[
                ColumnProfile(
                    name=f"unstructured_{ext.lstrip('.')}_document",
                    dtype=f"document ({kb} KB)",
                    null_count=0,
                    n_unique=1,
                    semantic_role="text",
                )
            ],
            sample_rows=[],
            suggested_domain="documents",
            hygiene_warnings=[
                "Unstructured document detected — call `run_document_extraction` (Docling) first to extract typed Parquet tables."
            ],
        )

    if lower.endswith(".parquet"):
        df = pl.read_parquet(io.BytesIO(raw))
    elif lower.endswith(".csv"):
        df = pl.read_csv(io.BytesIO(raw), infer_schema_length=5000, try_parse_dates=True)
    else:
        raise ValueError(f"Profiler expects .csv or .parquet, got: {artifact_uri}")

    n_rows = df.height
    cols: list[ColumnProfile] = []
    hygiene_warnings: list[str] = []
    regular_time_cols: list[str] = []
    has_row_uuid = False
    max_tail = 0

    for name, dtype in df.schema.items():
        s = df[name]
        dtype_str = str(dtype)
        low = name.lower()
        null_count = int(s.null_count())
        null_pct = round((null_count / max(n_rows, 1)) * 100.0, 2)
        non_null = s.drop_nulls()
        n_uniq = int(non_null.n_unique())
        tail_nulls = _compute_trailing_nulls(s, n_rows, null_count)
        max_tail = max(max_tail, tail_nulls)
        uniq_ratio = n_uniq / max(n_rows, 1)

        role: SemanticRole = "numeric"
        stats: dict[str, Any] = {}

        is_temp = dtype.is_temporal() or low in TEMPORAL_TOKENS
        if is_temp:
            role = "timestamp"
            if non_null.len() > 0:
                stats = {"min": str(non_null.min()), "max": str(non_null.max())}
            if _is_regular_time_axis(df, name):
                regular_time_cols.append(name)
        elif low in SERIES_ID_TOKENS and uniq_ratio <= 0.5:
            role = "series_id"
            vc = non_null.cast(pl.String).value_counts(sort=True).head(5)
            stats = {"top_series": {str(r[vc.columns[0]]): int(r[vc.columns[1]]) for r in vc.to_dicts()}}
        elif n_uniq <= 1 and null_count == 0:
            role = "constant"
            hygiene_warnings.append(f"Column '{name}' has a single constant value and carries zero signal.")
        elif (
            (dtype == pl.String and uniq_ratio > 0.92 and n_rows >= 20)
            or ((low in ID_TOKENS or low.endswith(("_id", "_uuid"))) and uniq_ratio > 0.95 and n_rows >= 20)
        ):
            role = "identifier"
            has_row_uuid = True
            hygiene_warnings.append(
                f"Column '{name}' is a unique row identifier ({uniq_ratio:.0%} unique) — exclude from features."
            )
        elif n_uniq == 2 and (dtype == pl.Boolean or dtype == pl.String or dtype.is_integer() or tail_nulls > 0):
            role = "binary_flag"
            vc = non_null.cast(pl.String).value_counts(sort=True).head(2)
            stats = {"class_counts": {str(r[vc.columns[0]]): int(r[vc.columns[1]]) for r in vc.to_dicts()}}
        elif dtype.is_numeric():
            role = "numeric"
            finite = non_null.cast(pl.Float64)
            finite = finite.filter(finite.is_finite())
            if finite.len() > 0:
                stats = {
                    "min": round(float(finite.min()), 4),
                    "p50": round(float(finite.median()), 4),
                    "max": round(float(finite.max()), 4),
                    "mean": round(float(finite.mean()), 4),
                }
        else:
            role = "categorical" if n_uniq <= max(30, n_rows // 5) else "text"
            vc = non_null.cast(pl.String).value_counts(sort=True).head(4)
            stats = {"top_values": {str(r[vc.columns[0]]): int(r[vc.columns[1]]) for r in vc.to_dicts()}}

        cols.append(
            ColumnProfile(
                name=name,
                dtype=dtype_str,
                null_count=null_count,
                null_pct=null_pct,
                n_unique=n_uniq,
                unlabeled_tail_rows=tail_nulls,
                semantic_role=role,
                summary_stats=stats,
            )
        )

    # Determine whether any non-temporal column has a clean contiguous unlabeled scoring tail
    tail_target_cols = [
        c
        for c in cols
        if c.semantic_role not in {"identifier", "series_id", "timestamp", "constant"}
        and c.unlabeled_tail_rows >= 3
        and c.null_count < n_rows
        and (c.unlabeled_tail_rows / max(c.null_count, 1)) >= 0.85
    ]

    has_explicit_tabular_target = any(
        c.name.lower() in TABULAR_TARGET_TOKENS and c.semantic_role in {"binary_flag", "categorical", "numeric"}
        for c in cols
    )
    has_numeric_value_col = any(c.semantic_role == "numeric" for c in cols)

    if regular_time_cols and has_numeric_value_col and not has_row_uuid and not tail_target_cols and not has_explicit_tabular_target:
        suggested = "forecasting"
    else:
        suggested = "tabular"

    # Rank candidate targets
    candidates: list[TargetCandidate] = []
    seen_targets: set[str] = set()

    def _infer_col_task(c: ColumnProfile) -> Literal["forecasting", "binary", "multiclass", "regression"]:
        if suggested == "forecasting":
            return "forecasting"
        if c.semantic_role == "binary_flag" or c.n_unique == 2:
            return "binary"
        if c.semantic_role == "categorical" or (c.n_unique <= 12 and "int" in c.dtype.lower()):
            return "multiclass"
        return "regression"

    for c in tail_target_cols:
        labeled_n = n_rows - c.null_count
        candidates.append(
            TargetCandidate(
                column=c.name,
                inferred_task=_infer_col_task(c),
                confidence="high",
                unlabeled_tail_rows=c.unlabeled_tail_rows,
                reason=(
                    f"Contains {c.unlabeled_tail_rows} contiguous unlabeled rows at the bottom waiting to be scored "
                    f"({labeled_n} labeled context rows)."
                ),
            )
        )
        seen_targets.add(c.name)

    target_vocab = FORECAST_TARGET_TOKENS if suggested == "forecasting" else (TABULAR_TARGET_TOKENS | {"price"})
    for c in cols:
        if c.name in seen_targets or c.semantic_role in {"identifier", "series_id", "timestamp", "constant", "text"}:
            continue
        if c.name.lower() in target_vocab:
            candidates.append(
                TargetCandidate(
                    column=c.name,
                    inferred_task=_infer_col_task(c),
                    confidence="high",
                    unlabeled_tail_rows=c.unlabeled_tail_rows,
                    reason=f"Column name '{c.name}' matches standard {suggested} target semantics.",
                )
            )
            seen_targets.add(c.name)

    if not candidates:
        for c in reversed(cols):
            if c.semantic_role in {"binary_flag", "numeric", "categorical"}:
                candidates.append(
                    TargetCandidate(
                        column=c.name,
                        inferred_task=_infer_col_task(c),
                        confidence="medium",
                        unlabeled_tail_rows=c.unlabeled_tail_rows,
                        reason="Rightmost non-identifier outcome column.",
                    )
                )
                break

    # Pre-run post-event missingness & target-clone leak check against top tabular candidate
    if suggested == "tabular" and candidates and n_rows >= 20:
        top_t = candidates[0].column
        t_series = df[top_t]
        labeled_df = df.filter(t_series.is_not_null())
        if labeled_df.height >= 20:
            t_col = labeled_df[top_t]
            if t_col.dtype.is_numeric():
                y_arr = t_col.cast(pl.Float64).to_numpy()
            else:
                _, y_inv = np.unique(t_col.cast(pl.String).to_list(), return_inverse=True)
                y_arr = y_inv.astype(float)
            y_std = float(np.std(y_arr))
            if y_std > 1e-8:
                for c in cols:
                    if c.name == top_t or c.semantic_role in {"identifier", "constant"}:
                        continue
                    s_lab = labeled_df[c.name]
                    null_mask = s_lab.is_null().cast(pl.Float64).to_numpy()
                    if 0.0 < float(np.std(null_mask)):
                        corr = abs(float(np.corrcoef(null_mask, y_arr)[0, 1]))
                        if corr >= 0.95:
                            hygiene_warnings.append(
                                f"Potential post-event missingness leak in '{c.name}' "
                                f"(null pattern correlates |r|={corr:.3f} with '{top_t}')."
                            )

    tail_rows = _json_clean_rows(df.tail(3).to_dicts()) if max_tail > 0 else []

    return DatasetProfile(
        artifact_uri=artifact_uri,
        row_count=n_rows,
        column_count=df.width,
        columns=cols,
        sample_rows=_json_clean_rows(df.head(4).to_dicts()),
        tail_sample_rows=tail_rows,
        suggested_domain=suggested,
        candidate_targets=candidates[:3],
        hygiene_warnings=hygiene_warnings,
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
