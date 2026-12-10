from __future__ import annotations

from typing import Annotated, Any, Literal
from pydantic import BaseModel, Field


class BacktestMetrics(BaseModel):
    metric_name: str = Field(..., description="Primary metric, e.g., MASE, WQL, ROC_AUC, RMSE")
    specialist_score: float
    baseline_name: str = Field(..., description="Comparison baseline, e.g., SeasonalNaive")
    baseline_score: float
    relative_improvement_pct: float


class ForecastSummary(BaseModel):
    domain: Literal["forecasting"] = "forecasting"
    model_used: str
    series_count: int
    horizon: int
    frequency: str
    context_note_applied: str | None = None
    backtest: BacktestMetrics
    peak_timestamp: str | None = None
    peak_median_value: float | None = None
    avg_p10_p90_band_width: float | None = None


class FeatureDriver(BaseModel):
    feature: str
    importance: float


class TabularSummary(BaseModel):
    domain: Literal["tabular"] = "tabular"
    model_used: str
    problem_type: Literal["binary", "multiclass", "regression"]
    target_column: str
    rows_scored: int
    leakage_columns_dropped: list[str] = Field(default_factory=list)
    validation_metric: BacktestMetrics
    top_drivers: list[FeatureDriver] = Field(default_factory=list)
    prediction_distribution: dict[str, float] = Field(default_factory=dict)


class ExtractedTableInfo(BaseModel):
    table_index: int
    page_number: int = 1
    row_count: int
    column_count: int
    columns: list[str] = []
    parquet_uri: str


class DocumentSummary(BaseModel):
    domain: Literal["documents"] = "documents"
    model_used: str
    page_count: int
    tables_extracted: int
    primary_table_uri: str | None = None
    primary_table_rows: int = 0
    primary_table_columns: list[str] = []
    markdown_uri: str | None = None
    tables: list[ExtractedTableInfo] = []


class VerticalSummary(BaseModel):
    domain: Literal["vertical"] = "vertical"
    vertical_name: str
    model_used: str
    license_spdx: str = "Apache-2.0"
    items_processed: int
    headline_findings: dict[str, Any] = Field(default_factory=dict)
    confidence_summary: dict[str, float] = Field(default_factory=dict)


DomainSummary = Annotated[
    ForecastSummary | TabularSummary | DocumentSummary | VerticalSummary,
    Field(discriminator="domain"),
]
