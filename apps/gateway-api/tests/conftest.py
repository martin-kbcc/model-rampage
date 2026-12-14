from __future__ import annotations

import asyncio
import asyncpg
import pytest

from app.db import _normalize_dsn


async def _fetch_thread_ids() -> set[str]:
    conn = await asyncpg.connect(_normalize_dsn())
    try:
        rows = await conn.fetch("SELECT thread_id FROM chat_threads")
        return {r["thread_id"] for r in rows}
    except asyncpg.UndefinedTableError:
        return set()
    finally:
        await conn.close()


async def _delete_thread_ids(ids: list[str]) -> None:
    if not ids:
        return
    conn = await asyncpg.connect(_normalize_dsn())
    try:
        await conn.execute("DELETE FROM chat_threads WHERE thread_id = ANY($1::text[])", ids)
    finally:
        await conn.close()


@pytest.fixture(autouse=True)
def _cleanup_test_created_threads():
    before = asyncio.run(_fetch_thread_ids())
    yield
    after = asyncio.run(_fetch_thread_ids())
    leaked = list(after - before)
    if leaked:
        asyncio.run(_delete_thread_ids(leaked))
