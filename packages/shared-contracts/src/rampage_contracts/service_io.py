from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from rampage_contracts.summaries import DomainSummary

HardwareBracket = Literal["cpu", "gpu_entry_4gb", "gpu_mid_12gb", "gpu_pro_24gb"]


class CapabilitySpec(BaseModel):
    service_id: str
    display_name: str
    domain: Literal["forecasting", "tabular", "vertical", "documents"]
    models: list[str]
    licenses: list[str]
    accepted_extensions: list[str]
    hardware_bracket: HardwareBracket = "gpu_pro_24gb"
    description: str


class ValidationIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str
    column: str | None = None


class ValidateRequest(BaseModel):
    input_uri: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ValidateResponse(BaseModel):
    valid: bool
    inferred_schema: dict[str, str] = Field(default_factory=dict)
    row_count: int | None = None
    issues: list[ValidationIssue] = Field(default_factory=list)


class PredictRequest(BaseModel):
    request_id: str
    input_uri: str
    output_prefix: str
    hardware_bracket: HardwareBracket = "gpu_pro_24gb"
    parameters: dict[str, Any] = Field(default_factory=dict)
    context_notes: str | None = None


class PredictResponse(BaseModel):
    request_id: str
    status: Literal["completed", "failed"]
    output_artifact_uri: str | None = None
    canvas_payload_uri: str | None = None
    execution_time_ms: float
    summary: DomainSummary | None = None
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
