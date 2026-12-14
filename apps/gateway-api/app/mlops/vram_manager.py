from __future__ import annotations

import asyncio
import subprocess
import time
from typing import Any

import httpx

from app.concierge.tools import ServiceRegistryClient

def resolve_service_base_url(cfg: Any) -> str:
    """Extracts the resolved HTTP base URL from any ServiceConfig model, dataclass, or dict."""
    if isinstance(cfg, dict):
        for k in ("base_url", "url", "endpoint_url", "default_url"):
            if cfg.get(k):
                return str(cfg[k]).rstrip("/")
    for attr in ("base_url", "url", "endpoint_url", "service_url", "default_url"):
        val = getattr(cfg, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip().rstrip("/")
    for fn_name in ("resolved_url", "get_url"):
        fn = getattr(cfg, fn_name, None)
        if callable(fn):
            val = fn()
            if isinstance(val, str) and val.strip():
                return val.strip().rstrip("/")
    dump = cfg.model_dump() if hasattr(cfg, "model_dump") else (vars(cfg) if hasattr(cfg, "__dict__") else {})
    for v in dump.values():
        if isinstance(v, str) and v.startswith(("http://", "https://")):
            return v.rstrip("/")
    return ""


_SMI_CACHE: tuple[float, list[dict[str, Any]]] = (0.0, [])


def query_physical_gpus(ttl_s: float = 1.5) -> list[dict[str, Any]]:
    """Queries physical GPU-0 (vLLM) & GPU-1 (Specialists) memory, utilization, and temperature via nvidia-smi."""
    global _SMI_CACHE
    now = time.time()
    if now - _SMI_CACHE[0] < ttl_s and _SMI_CACHE[1]:
        return _SMI_CACHE[1]

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        )
        gpus: list[dict[str, Any]] = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                continue
            idx = int(parts[0])
            used = float(parts[2])
            total = max(1.0, float(parts[3]))
            free = float(parts[4])
            gpus.append(
                {
                    "gpu_index": idx,
                    "role": "GPU-0 · vLLM Concierge" if idx == 0 else f"GPU-{idx} · Foundation Specialists & Batch",
                    "name": parts[1],
                    "used_mb": round(used, 1),
                    "total_mb": round(total, 1),
                    "free_mb": round(free, 1),
                    "used_pct": round((used / total) * 100.0, 1),
                    "utilization_pct": float(parts[5]) if parts[5].replace(".", "").isdigit() else 0.0,
                    "temperature_c": float(parts[6]) if parts[6].replace(".", "").isdigit() else 0.0,
                }
            )
        _SMI_CACHE = (now, gpus)
        return gpus
    except Exception:
        return []


async def _fetch_service_health(
    service_id: str,
    cfg: Any,
    transport: httpx.AsyncBaseTransport | None,
) -> dict[str, Any]:
    base_url = resolve_service_base_url(cfg)
    display_name = str(getattr(cfg, "display_name", service_id))
    domain = str(getattr(cfg, "domain", "unknown"))
    try:
        async with httpx.AsyncClient(transport=transport, base_url=base_url or "http://local", timeout=1.8) as client:
            resp = await client.get("/v1/health")
            if resp.status_code == 200:
                body = resp.json()
                return {
                    "service_id": service_id,
                    "display_name": display_name,
                    "domain": domain,
                    "url": base_url,
                    "online": True,
                    **body,
                }
    except Exception:
        pass

    return {
        "service_id": service_id,
        "display_name": display_name,
        "domain": domain,
        "url": base_url,
        "online": False,
        "residency_state": "offline",
        "active_requests": 0,
        "total_predictions": 0,
        "offload_count": 0,
        "last_active_epoch_s": 0.0,
        "torch_allocated_mb": 0.0,
        "torch_reserved_mb": 0.0,
    }


async def get_cluster_vram_snapshot(registry: ServiceRegistryClient) -> dict[str, Any]:
    services_map = (getattr(registry, "services", None) or getattr(registry, "_services", None) or {})
    transports_map = (getattr(registry, "transports", None) or getattr(registry, "_transports", None) or {})

    tasks = [
        _fetch_service_health(sid, cfg, transports_map.get(sid))
        for sid, cfg in services_map.items()
        if getattr(cfg, "enabled", True)
    ]
    service_states = await asyncio.gather(*tasks) if tasks else []
    gpus = query_physical_gpus(ttl_s=1.0)

    resident_count = sum(
        1 for s in service_states if s.get("residency_state") in {"gpu_resident", "busy_gpu"}
    )
    specialist_reserved_mb = round(
        sum(float(s.get("torch_reserved_mb") or 0.0) for s in service_states), 1
    )
    return {
        "gpus": gpus,
        "services": list(service_states),
        "resident_specialists_count": resident_count,
        "specialist_reserved_mb": specialist_reserved_mb,
        "timestamp_s": round(time.time(), 3),
    }


async def offload_specialist_vram(
    registry: ServiceRegistryClient,
    service_id: str,
) -> dict[str, Any]:
    services_map = (getattr(registry, "services", None) or getattr(registry, "_services", None) or {})
    transports_map = (getattr(registry, "transports", None) or getattr(registry, "_transports", None) or {})
    cfg = services_map.get(service_id)
    if cfg is None:
        return {"service_id": service_id, "offloaded": False, "reason": "unknown_service"}

    base_url = resolve_service_base_url(cfg)
    transport = transports_map.get(service_id)
    async with httpx.AsyncClient(transport=transport, base_url=base_url or "http://local", timeout=10.0) as client:
        resp = await client.post("/v1/offload")
        resp.raise_for_status()
        return resp.json()


async def acquire_vram_lease(
    registry: ServiceRegistryClient,
    target_service_id: str,
    *,
    required_free_mb: float = 4096.0,
    evict_all_other_idle: bool = False,
) -> dict[str, Any]:
    """
    Smart LRU Model Paging:
    Before running a GPU-intensive batch or fine-tuning job on `target_service_id`,
    checks GPU-1 free memory and pages out least-recently-used idle specialists until
    `required_free_mb` is available (or all non-target idle models are offloaded).
    """
    snap = await get_cluster_vram_snapshot(registry)
    gpus = snap["gpus"]
    gpu1 = next((g for g in gpus if g["gpu_index"] == 1), gpus[-1] if gpus else None)
    free_mb = float(gpu1["free_mb"]) if gpu1 else 0.0

    idle_candidates = [
        s
        for s in snap["services"]
        if s["service_id"] != target_service_id
        and s.get("online")
        and int(s.get("active_requests") or 0) == 0
        and s.get("residency_state") == "gpu_resident"
    ]
    # Least-Recently-Used first
    idle_candidates.sort(key=lambda s: float(s.get("last_active_epoch_s") or 0.0))

    evicted: list[str] = []
    freed_total = 0.0

    for cand in idle_candidates:
        if not evict_all_other_idle and gpu1 is not None and (free_mb + freed_total) >= required_free_mb:
            break
        try:
            res = await offload_specialist_vram(registry, cand["service_id"])
            if res.get("offloaded"):
                evicted.append(cand["service_id"])
                freed_total += float(res.get("freed_mb") or 0.0)
        except Exception:
            pass

    return {
        "target_service_id": target_service_id,
        "evicted_services": evicted,
        "freed_mb": round(freed_total, 2),
        "gpu1_free_before_mb": round(free_mb, 1),
    }
