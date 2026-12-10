from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.concierge.agent import ConciergeDeps
from app.concierge.interpreter import ToolRunRecord
from app.db import load_thread_state, persist_chat_turn
from rampage_contracts import ArtifactStore, HardwareBracket

router = APIRouter(prefix="/v1/chat", tags=["chat"])


class ChatTurnRequest(BaseModel):
    thread_id: str | None = None
    message: str
    artifact_uri: str | None = None
    attached_filename: str | None = None
    attached_profile: dict[str, Any] | None = None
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
    existing = await load_thread_state(tid)

    prior_messages = existing["messages"] if existing else []
    prior_artifact = existing["active_artifact_uri"] if existing else None
    prior_canvas = existing["active_canvas_uri"] if existing else None
    prior_output = existing["active_output_uri"] if existing else None

    active_uri: str | None = req.artifact_uri or prior_artifact
    initial_output: str | None = None if req.artifact_uri else prior_output

    deps = ConciergeDeps(
        store=ArtifactStore(),
        registry=app_state.registry_client,
        hardware_bracket=req.hardware_bracket,
        active_artifact_uri=active_uri,
        active_output_uri=initial_output,
    )

    prompt = req.message
    if req.artifact_uri:
        prompt = f"[User attached dataset: {req.artifact_uri}]\n{req.message}"

    result = await app_state.concierge_agent.run(
        prompt,
        deps=deps,
        message_history=prior_messages or None,
    )
    reply_text = str(getattr(result, "output", getattr(result, "data", "")))

    final_active_uri = deps.active_artifact_uri or active_uri
    latest_canvas = (
        next((r.canvas_payload_uri for r in reversed(deps.recorded_runs) if r.canvas_payload_uri), None)
        or prior_canvas
    )
    latest_output = (
        deps.active_output_uri
        or next((r.output_artifact_uri for r in reversed(deps.recorded_runs) if r.output_artifact_uri), None)
        or initial_output
    )

    await persist_chat_turn(
        thread_id=tid,
        title_hint=req.message,
        active_artifact_uri=final_active_uri,
        active_canvas_uri=latest_canvas,
        active_output_uri=latest_output,
        all_pydantic_messages=list(result.all_messages()),
        user_message_id=f"usr_{uuid.uuid4().hex[:12]}",
        user_text=req.message,
        attached_filename=req.attached_filename,
        attached_profile=req.attached_profile,
        assistant_message_id=f"asst_{uuid.uuid4().hex[:12]}",
        assistant_text=reply_text,
        tool_runs=[r.model_dump() for r in deps.recorded_runs],
    )

    return ChatTurnResponse(
        thread_id=tid,
        reply=reply_text,
        active_artifact_uri=final_active_uri,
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
