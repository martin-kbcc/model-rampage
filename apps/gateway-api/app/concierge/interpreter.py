from __future__ import annotations

from typing import Any
from pydantic import BaseModel

from rampage_contracts import PredictResponse


class ToolRunRecord(BaseModel):
    service_id: str
    request_id: str
    status: str
    execution_time_ms: float
    output_artifact_uri: str | None = None
    canvas_payload_uri: str | None = None
    summary: dict[str, Any] | None = None
    warnings: list[str] = []
    error_message: str | None = None

    @classmethod
    def from_predict_response(cls, service_id: str, resp: PredictResponse) -> ToolRunRecord:
        return cls(
            service_id=service_id,
            request_id=resp.request_id,
            status=resp.status,
            execution_time_ms=resp.execution_time_ms,
            output_artifact_uri=resp.output_artifact_uri,
            canvas_payload_uri=resp.canvas_payload_uri,
            summary=resp.summary.model_dump() if resp.summary else None,
            warnings=resp.warnings,
            error_message=resp.error_message,
        )
