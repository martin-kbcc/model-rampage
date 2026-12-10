from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.db import delete_saved_thread, get_thread_with_ui_messages, list_saved_threads

router = APIRouter(prefix="/v1/threads", tags=["threads"])


@router.get("")
async def get_threads(limit: int = 40) -> dict[str, list[dict[str, Any]]]:
    return {"threads": await list_saved_threads(limit=limit)}


@router.get("/{thread_id}")
async def get_thread_detail(thread_id: str) -> dict[str, Any]:
    detail = await get_thread_with_ui_messages(thread_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
    return detail


@router.delete("/{thread_id}")
async def remove_thread(thread_id: str) -> dict[str, Any]:
    existed = await delete_saved_thread(thread_id)
    if not existed:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
    return {"deleted": True, "thread_id": thread_id}
