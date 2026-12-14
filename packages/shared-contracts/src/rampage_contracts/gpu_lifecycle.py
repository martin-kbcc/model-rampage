from __future__ import annotations

import gc
import os
import sys
import time
from typing import Any


def _query_process_torch_vram() -> dict[str, Any]:
    """Reads PyTorch CUDA memory stats ONLY if torch is already imported & CUDA is initialized (0 MB cold cost)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None or not hasattr(torch_mod, "cuda"):
        return {
            "cuda_initialized": False,
            "torch_allocated_mb": 0.0,
            "torch_reserved_mb": 0.0,
            "torch_max_allocated_mb": 0.0,
        }
    try:
        is_init = bool(torch_mod.cuda.is_initialized())
    except Exception:
        is_init = False
    if not is_init:
        return {
            "cuda_initialized": False,
            "torch_allocated_mb": 0.0,
            "torch_reserved_mb": 0.0,
            "torch_max_allocated_mb": 0.0,
        }
    alloc = round(float(torch_mod.cuda.memory_allocated()) / (1024.0 * 1024.0), 2)
    resv = round(float(torch_mod.cuda.memory_reserved()) / (1024.0 * 1024.0), 2)
    peak = round(float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    return {
        "cuda_initialized": True,
        "torch_allocated_mb": alloc,
        "torch_reserved_mb": resv,
        "torch_max_allocated_mb": peak,
    }


def _clear_pipeline_model_caches() -> list[str]:
    """Evicts module-level model caches (_MODEL_CACHE, _ENGINE_CACHE, etc.) in pipeline/service modules."""
    cleared: list[str] = []
    torch_mod = sys.modules.get("torch")

    def _move_to_cpu(obj: Any) -> None:
        if torch_mod is not None and isinstance(obj, torch_mod.nn.Module):
            try:
                obj.to("cpu")
            except Exception:
                pass
        elif isinstance(obj, dict):
            for v in obj.values():
                _move_to_cpu(v)

    for mod_name in ("pipeline", "service"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for attr_name in dir(mod):
            if any(tok in attr_name.upper() for tok in ("CACHE", "ENGINE", "LOADED_MODEL")):
                val = getattr(mod, attr_name, None)
                if isinstance(val, dict) and len(val) > 0:
                    _move_to_cpu(val)
                    val.clear()
                    cleared.append(f"{mod_name}.{attr_name}")
    return cleared


def install_gpu_lifecycle(app: Any, service_id: str) -> None:
    """Attaches in-flight request tracking, GET /v1/health, and POST /v1/offload to a FastAPI specialist."""
    if getattr(app.state, "_rampage_gpu_lifecycle_installed", False):
        return
    app.state._rampage_gpu_lifecycle_installed = True

    state: dict[str, Any] = {
        "service_id": service_id,
        "started_at_s": round(time.time(), 3),
        "last_active_epoch_s": round(time.time(), 3),
        "active_requests": 0,
        "total_predictions": 0,
        "offload_count": 0,
        "explicitly_offloaded": False,
    }

    @app.middleware("http")
    async def _track_inflight_predict(request, call_next):
        is_pred = request.url.path.rstrip("/").endswith("/v1/predict")
        if is_pred:
            state["active_requests"] += 1
            state["last_active_epoch_s"] = round(time.time(), 3)
            state["explicitly_offloaded"] = False
        try:
            resp = await call_next(request)
            if is_pred:
                state["total_predictions"] += 1
                state["last_active_epoch_s"] = round(time.time(), 3)
            return resp
        finally:
            if is_pred:
                state["active_requests"] = max(0, state["active_requests"] - 1)

    @app.get("/v1/health")
    def http_gpu_health() -> dict[str, Any]:
        vram = _query_process_torch_vram()
        if state["active_requests"] > 0:
            residency = "busy_gpu"
        elif vram["torch_allocated_mb"] >= 8.0 or (state["total_predictions"] > 0 and not state["explicitly_offloaded"]):
            residency = "gpu_resident"
        elif state["explicitly_offloaded"]:
            residency = "offloaded"
        else:
            residency = "cold"

        return {
            "service_id": service_id,
            "status": "ok",
            "pid": os.getpid(),
            "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES", "all"),
            "residency_state": residency,
            "active_requests": state["active_requests"],
            "total_predictions": state["total_predictions"],
            "offload_count": state["offload_count"],
            "last_active_epoch_s": state["last_active_epoch_s"],
            **vram,
        }

    @app.post("/v1/offload")
    def http_gpu_offload() -> dict[str, Any]:
        if state["active_requests"] > 0:
            return {
                "service_id": service_id,
                "offloaded": False,
                "reason": "busy_in_flight_requests",
                "freed_mb": 0.0,
                **_query_process_torch_vram(),
            }
        before = _query_process_torch_vram()
        cleared = _clear_pipeline_model_caches()
        gc.collect()
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and hasattr(torch_mod, "cuda"):
            try:
                if torch_mod.cuda.is_initialized():
                    torch_mod.cuda.empty_cache()
                    torch_mod.cuda.ipc_collect()
            except Exception:
                pass
        after = _query_process_torch_vram()
        state["explicitly_offloaded"] = True
        state["offload_count"] += 1
        freed = round(max(0.0, before["torch_reserved_mb"] - after["torch_reserved_mb"]), 2)
        return {
            "service_id": service_id,
            "offloaded": True,
            "cleared_caches": cleared,
            "freed_mb": freed,
            **after,
        }
