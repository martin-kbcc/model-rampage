from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import asyncpg

try:
    from pydantic_ai.messages import ModelMessagesTypeAdapter
except ImportError:  # pragma: no cover
    from pydantic import TypeAdapter
    from pydantic_ai.messages import ModelMessage

    ModelMessagesTypeAdapter = TypeAdapter(list[ModelMessage])  # type: ignore[assignment]

_ACTIVE_POOL: asyncpg.Pool | None = None
_ACTIVE_LOOP: asyncio.AbstractEventLoop | None = None

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chat_threads (
    thread_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    active_artifact_uri TEXT,
    active_canvas_uri TEXT,
    active_output_uri TEXT,
    pydantic_messages JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_ui_messages (
    seq BIGSERIAL PRIMARY KEY,
    message_id TEXT NOT NULL UNIQUE,
    thread_id TEXT NOT NULL REFERENCES chat_threads(thread_id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    attached_filename TEXT,
    attached_profile JSONB,
    tool_runs JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chat_ui_messages_thread_seq
    ON chat_ui_messages(thread_id, seq);

CREATE TABLE IF NOT EXISTS specialist_runs (
    request_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES chat_threads(thread_id) ON DELETE CASCADE,
    service_id TEXT NOT NULL,
    status TEXT NOT NULL,
    input_artifact_uri TEXT,
    output_artifact_uri TEXT,
    canvas_payload_uri TEXT,
    execution_time_ms DOUBLE PRECISION NOT NULL,
    summary JSONB,
    warnings JSONB NOT NULL DEFAULT '[]'::jsonb,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_specialist_runs_thread_created
    ON specialist_runs(thread_id, created_at);
"""


def _normalize_dsn() -> str:
    raw = os.getenv("DATABASE_URL", "postgresql://rampage:rampage_pass@localhost:5432/rampage")
    return (
        raw.replace("postgresql+asyncpg://", "postgresql://", 1)
        .replace("postgres+asyncpg://", "postgresql://", 1)
    )


def _decode_jsonb(val: Any, default: Any) -> Any:
    if val is None:
        return default
    if isinstance(val, (str, bytes)):
        return json.loads(val)
    return val


async def get_pool() -> asyncpg.Pool:
    """Returns an event-loop-safe asyncpg pool and guarantees Postgres 17 tables exist."""
    global _ACTIVE_POOL, _ACTIVE_LOOP
    loop = asyncio.get_running_loop()
    if _ACTIVE_POOL is not None and _ACTIVE_LOOP is loop and not loop.is_closed():
        return _ACTIVE_POOL

    pool = await asyncpg.create_pool(dsn=_normalize_dsn(), min_size=1, max_size=10)
    async with pool.acquire() as conn:
        await conn.execute(SCHEMA_SQL)

    _ACTIVE_POOL = pool
    _ACTIVE_LOOP = loop
    return pool


def dump_pydantic_messages(messages: list[Any]) -> str:
    return ModelMessagesTypeAdapter.dump_json(messages).decode("utf-8")


def load_pydantic_messages(raw_jsonb: Any) -> list[Any]:
    if not raw_jsonb:
        return []
    if isinstance(raw_jsonb, (str, bytes)):
        parsed = ModelMessagesTypeAdapter.validate_json(raw_jsonb)
    else:
        parsed = ModelMessagesTypeAdapter.validate_python(raw_jsonb)
    return list(parsed)


async def load_thread_state(thread_id: str) -> dict[str, Any] | None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT thread_id, title, active_artifact_uri, active_canvas_uri,
                   active_output_uri, pydantic_messages
            FROM chat_threads
            WHERE thread_id = $1
            """,
            thread_id,
        )
    if row is None:
        return None
    return {
        "thread_id": row["thread_id"],
        "title": row["title"],
        "active_artifact_uri": row["active_artifact_uri"],
        "active_canvas_uri": row["active_canvas_uri"],
        "active_output_uri": row["active_output_uri"],
        "messages": load_pydantic_messages(row["pydantic_messages"]),
    }


async def persist_chat_turn(
    *,
    thread_id: str,
    title_hint: str,
    active_artifact_uri: str | None,
    active_canvas_uri: str | None,
    active_output_uri: str | None,
    all_pydantic_messages: list[Any],
    user_message_id: str,
    user_text: str,
    attached_filename: str | None,
    attached_profile: dict[str, Any] | None,
    assistant_message_id: str,
    assistant_text: str,
    tool_runs: list[dict[str, Any]],
) -> None:
    pool = await get_pool()
    clean_title = " ".join(title_hint.strip().split())[:64] or "Untitled Analysis"
    pyd_json = dump_pydantic_messages(all_pydantic_messages)
    profile_json = json.dumps(attached_profile) if attached_profile is not None else None
    runs_json = json.dumps(tool_runs)

    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO chat_threads (
                    thread_id, title, active_artifact_uri, active_canvas_uri,
                    active_output_uri, pydantic_messages, updated_at
                )
                VALUES ($1, $2, $3, $4, $5, $6::jsonb, NOW())
                ON CONFLICT (thread_id) DO UPDATE SET
                    active_artifact_uri = COALESCE($3, chat_threads.active_artifact_uri),
                    active_canvas_uri = COALESCE($4, chat_threads.active_canvas_uri),
                    active_output_uri = COALESCE($5, chat_threads.active_output_uri),
                    pydantic_messages = $6::jsonb,
                    updated_at = NOW()
                """,
                thread_id,
                clean_title,
                active_artifact_uri,
                active_canvas_uri,
                active_output_uri,
                pyd_json,
            )

            await conn.execute(
                """
                INSERT INTO chat_ui_messages (
                    message_id, thread_id, role, content, attached_filename, attached_profile
                )
                VALUES ($1, $2, 'user', $3, $4, $5::jsonb)
                """,
                user_message_id,
                thread_id,
                user_text,
                attached_filename,
                profile_json,
            )

            await conn.execute(
                """
                INSERT INTO chat_ui_messages (
                    message_id, thread_id, role, content, tool_runs
                )
                VALUES ($1, $2, 'assistant', $3, $4::jsonb)
                """,
                assistant_message_id,
                thread_id,
                assistant_text,
                runs_json,
            )

            for run in tool_runs:
                await conn.execute(
                    """
                    INSERT INTO specialist_runs (
                        request_id, thread_id, service_id, status, input_artifact_uri,
                        output_artifact_uri, canvas_payload_uri, execution_time_ms,
                        summary, warnings, error_message
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb, $10::jsonb, $11)
                    ON CONFLICT (request_id) DO NOTHING
                    """,
                    run["request_id"],
                    thread_id,
                    run["service_id"],
                    run["status"],
                    active_artifact_uri,
                    run.get("output_artifact_uri"),
                    run.get("canvas_payload_uri"),
                    float(run.get("execution_time_ms", 0.0)),
                    json.dumps(run["summary"]) if run.get("summary") is not None else None,
                    json.dumps(run.get("warnings") or []),
                    run.get("error_message"),
                )


async def list_saved_threads(limit: int = 40) -> list[dict[str, Any]]:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT thread_id, title, active_artifact_uri, active_canvas_uri,
                   active_output_uri, created_at, updated_at
            FROM chat_threads
            ORDER BY updated_at DESC
            LIMIT $1
            """,
            limit,
        )
    return [
        {
            "thread_id": r["thread_id"],
            "title": r["title"],
            "active_artifact_uri": r["active_artifact_uri"],
            "active_canvas_uri": r["active_canvas_uri"],
            "active_output_uri": r["active_output_uri"],
            "created_at": r["created_at"].isoformat(),
            "updated_at": r["updated_at"].isoformat(),
        }
        for r in rows
    ]


async def get_thread_with_ui_messages(thread_id: str) -> dict[str, Any] | None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        t_row = await conn.fetchrow(
            """
            SELECT thread_id, title, active_artifact_uri, active_canvas_uri,
                   active_output_uri, created_at, updated_at
            FROM chat_threads
            WHERE thread_id = $1
            """,
            thread_id,
        )
        if t_row is None:
            return None

        m_rows = await conn.fetch(
            """
            SELECT message_id, role, content, attached_filename,
                   attached_profile, tool_runs, created_at
            FROM chat_ui_messages
            WHERE thread_id = $1
            ORDER BY seq ASC
            """,
            thread_id,
        )

    return {
        "thread_id": t_row["thread_id"],
        "title": t_row["title"],
        "active_artifact_uri": t_row["active_artifact_uri"],
        "active_canvas_uri": t_row["active_canvas_uri"],
        "active_output_uri": t_row["active_output_uri"],
        "created_at": t_row["created_at"].isoformat(),
        "updated_at": t_row["updated_at"].isoformat(),
        "messages": [
            {
                "id": m["message_id"],
                "role": m["role"],
                "text": m["content"],
                "createdAt": m["created_at"].isoformat(),
                "attachedFilename": m["attached_filename"],
                "attachedProfile": _decode_jsonb(m["attached_profile"], None),
                "toolRuns": _decode_jsonb(m["tool_runs"], []),
            }
            for m in m_rows
        ],
    }


async def delete_saved_thread(thread_id: str) -> bool:
    pool = await get_pool()
    async with pool.acquire() as conn:
        deleted = await conn.fetchval(
            "DELETE FROM chat_threads WHERE thread_id = $1 RETURNING thread_id",
            thread_id,
        )
    return deleted is not None
