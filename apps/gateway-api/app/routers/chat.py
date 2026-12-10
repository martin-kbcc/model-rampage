from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.concierge.agent import ConciergeDeps
from app.concierge.interpreter import ToolRunRecord
from rampage_contracts import ArtifactStore, HardwareBracket

router = APIRouter(prefix="/v1/chat", tags=["chat"])

# Thread store holding pydantic-ai message_history & last attached artifact URI per thread
_THREADS: dict[str, dict[str, Any]] = {}


class ChatTurnRequest(BaseModel):
    thread_id: str | None = None
    message: str
    artifact_uri: str | None = None
    hardware_bracket: HardwareBracket = "gpu_pro_24gb"


class ChatTurnResponse(BaseModel):
    thread_id: str
    reply: str
    active_artifact_uri: str | None = None
    tool_runs: list[ToolRunRecord] = Field(default_factory=list)
    active_canvas_uri: str | None = None
    active_output_uri: str | None = None


async def _execute_turn(req: ChatTurnRequest, app_state: Any) -> ChatTurnResponse:
    tid = req.thread_id or f"thr_{uuid.uuid4().hex[:10]}"
    session = _THREADS.setdefault(tid, {"messages": [], "artifact_uri": None})
    if req.artifact_uri:
        session["artifact_uri"] = req.artifact_uri

    active_uri: str | None = session["artifact_uri"]
    deps = ConciergeDeps(
        store=ArtifactStore(),
        registry=app_state.registry_client,
        hardware_bracket=req.hardware_bracket,
        active_artifact_uri=active_uri,
    )

    prompt = req.message
    if req.artifact_uri:
        prompt = f"[User attached dataset: {req.artifact_uri}]\n{req.message}"

    result = await app_state.concierge_agent.run(
        prompt,
        deps=deps,
        message_history=session["messages"] or None,
    )
    session["messages"] = list(result.all_messages())
    reply_text = str(getattr(result, "output", getattr(result, "data", "")))

    latest_canvas = next(
        (r.canvas_payload_uri for r in reversed(deps.recorded_runs) if r.canvas_payload_uri),
        None,
    )
    latest_output = next(
        (r.output_artifact_uri for r in reversed(deps.recorded_runs) if r.output_artifact_uri),
        None,
    )

    return ChatTurnResponse(
        thread_id=tid,
        reply=reply_text,
        active_artifact_uri=active_uri,
        tool_runs=deps.recorded_runs,
        active_canvas_uri=latest_canvas,
        active_output_uri=latest_output,
    )


@router.post("", response_model=ChatTurnResponse)
async def chat_turn(req: ChatTurnRequest, request: Request) -> ChatTurnResponse:
    return await _execute_turn(req, request.app.state)


@router.post("/stream")
async def chat_turn_sse(req: ChatTurnRequest, request: Request) -> StreamingResponse:
    async def event_gen():
        yield f"data: {json.dumps({'type': 'status', 'text': 'Concierge routing request...'})}\n\n"
        turn = await _execute_turn(req, request.app.state)
        for run in turn.tool_runs:
            yield f"data: {json.dumps({'type': 'tool_run', 'run': run.model_dump()})}\n\n"
        yield f"data: {json.dumps({'type': 'final', 'response': turn.model_dump()})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")
