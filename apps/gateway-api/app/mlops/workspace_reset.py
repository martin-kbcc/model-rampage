from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
from typing import Any

import asyncpg

from app.concierge.tools import ServiceRegistryClient
from app.config import GatewaySettings
from app.db import _normalize_dsn
from app.mlops.batch_engine import _LIVE_EVENTS
from app.mlops.vram_manager import acquire_vram_lease
from rampage_contracts import ArtifactStore


def _match_tables_for_scope(all_tables: list[str], scope: str) -> list[str]:
    matched: list[str] = []
    for t in all_tables:
        low = t.lower()
        if scope == "chats" and (
            low.startswith(("chat_", "thread", "message", "specialist_run", "tool_run", "canvas_"))
        ):
            matched.append(t)
        elif scope == "datasets" and low.startswith("dataset"):
            matched.append(t)
        elif scope == "jobs" and low.startswith("batch_"):
            matched.append(t)
        elif scope == "models" and low.startswith(("saved_predictor", "finetune", "custom_model")):
            matched.append(t)
        elif scope == "pipelines" and low.startswith(("pipeline", "api_deployment", "drift_", "schedule")):
            matched.append(t)
    return matched


async def reset_workspace(
    *,
    chats: bool = True,
    datasets: bool = True,
    jobs: bool = True,
    models: bool = True,
    pipelines: bool = True,
    reclaim_vram: bool = True,
    registry: ServiceRegistryClient | None = None,
) -> dict[str, Any]:
    """
    Safely resets user state across Model Rampage workspaces while STRICTLY PROTECTING
    all 9 Foundation Specialist Microservices (:3001..:3009) and HuggingFace weight caches.
    """
    store = ArtifactStore()
    store.ensure_bucket()

    summary: dict[str, Any] = {
        "truncated_tables": [],
        "purged_s3_objects": {},
        "flushed_redis_keys": 0,
        "cleared_nvme_entries": 0,
        "vram_reclaim": None,
        "protected_foundation_engines": "9 specialists (:3001..:3009) & HuggingFace cache untouched",
    }

    scopes = [
        name
        for name, enabled in [
            ("chats", chats),
            ("datasets", datasets),
            ("jobs", jobs),
            ("models", models),
            ("pipelines", pipelines),
        ]
        if enabled
    ]

    # 1. Truncate matching PostgreSQL 17 tables
    conn = await asyncpg.connect(_normalize_dsn())
    try:
        rows = await conn.fetch("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        public_tables = [str(r["tablename"]) for r in rows]
        to_truncate: list[str] = []
        for sc in scopes:
            for tbl in _match_tables_for_scope(public_tables, sc):
                if tbl not in to_truncate:
                    to_truncate.append(tbl)
        if to_truncate:
            quoted = ", ".join(f'"{t}"' for t in to_truncate)
            await conn.execute(f"TRUNCATE TABLE {quoted} CASCADE")
            summary["truncated_tables"] = to_truncate
    finally:
        await conn.close()

    # 2. Purge corresponding S3 / R2 / RustFS prefixes (bucket stays alive)
    s3_prefixes: list[str] = []
    if chats:
        s3_prefixes.extend(["uploads/", "runs/"])
    if datasets:
        s3_prefixes.append("datasets/")
    if models:
        s3_prefixes.extend(["predictors/", "checkpoints/"])
    if pipelines:
        s3_prefixes.append("pipelines/")

    for pref in s3_prefixes:
        try:
            summary["purged_s3_objects"][pref] = store.delete_prefix(pref)
        except Exception:
            summary["purged_s3_objects"][pref] = 0

    # 3. Flush Redis batch keys + clear local NVMe staging cache (/tmp/rampage_nvme_cache/*)
    if jobs:
        _LIVE_EVENTS.clear()
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        try:
            import redis.asyncio as aioredis

            r = aioredis.from_url(redis_url, decode_responses=True)
            try:
                keys = await r.keys("rampage:batch:*")
                if keys:
                    summary["flushed_redis_keys"] = int(await r.delete(*keys))
            finally:
                await r.aclose()
        except Exception:
            pass

        nvme_root = Path(os.getenv("RAMPAGE_NVME_CACHE_DIR", "/tmp/rampage_nvme_cache")).resolve()
        if nvme_root.exists():
            removed = 0
            for child in nvme_root.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                removed += 1
            summary["cleared_nvme_entries"] = removed

    # 4. Reclaim GPU-1 VRAM from idle foundation engines without stopping them
    if models and reclaim_vram:
        reg = registry or ServiceRegistryClient(services=GatewaySettings().load_services())
        try:
            lease = await acquire_vram_lease(
                reg,
                target_service_id="__workspace_reset__",
                required_free_mb=999999.0,
                evict_all_other_idle=True,
            )
            summary["vram_reclaim"] = lease
        except Exception as exc:
            summary["vram_reclaim"] = {"error": str(exc)}

    return summary


def _cli_main() -> None:
    parser = argparse.ArgumentParser(
        description="Safely reset Model Rampage workspaces while protecting the 9 GPU-1 Foundation Engines."
    )
    parser.add_argument("--all", action="store_true", help="Wipe all 5 user workspaces (default if no scope flags given)")
    parser.add_argument("--chats", action="store_true", help="Wipe Workbench chat threads & run artifacts")
    parser.add_argument("--datasets", action="store_true", help="Wipe Data Hub catalog & S3/R2 dataset objects")
    parser.add_argument("--jobs", action="store_true", help="Wipe Batch jobs, Redis job state & /tmp/rampage_nvme_cache")
    parser.add_argument("--models", action="store_true", help="Wipe user Saved Predictors/Fine-Tuned checkpoints & offload GPU-1 VRAM")
    parser.add_argument("--pipelines", action="store_true", help="Wipe saved Pipelines & REST deployments")
    parser.add_argument("--no-vram-reclaim", action="store_true", help="Skip GPU-1 /v1/offload reclaim")
    args = parser.parse_args()

    any_specific = any([args.chats, args.datasets, args.jobs, args.models, args.pipelines])
    do_all = args.all or not any_specific

    res = asyncio.run(
        reset_workspace(
            chats=do_all or args.chats,
            datasets=do_all or args.datasets,
            jobs=do_all or args.jobs,
            models=do_all or args.models,
            pipelines=do_all or args.pipelines,
            reclaim_vram=not args.no_vram_reclaim,
        )
    )
    print("\n=== MODEL RAMPAGE WORKSPACE RESET COMPLETE ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    _cli_main()
