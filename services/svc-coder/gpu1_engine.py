from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import httpx

CONTAINER_NAME = "rampage-vllm-coder-gpu1"
LOCAL_CODER_PORT = int(os.getenv("CODER_LOCAL_VLLM_PORT", "8001"))

# 1-Variable Hardware Scaling Profiles (Override via CODER_PROFILE, CODER_MODEL_ID, or CODER_BACKEND_URL)
HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "gpu_24gb_moe_4bit": {
        "label": "GPU-1 24GB Full-Power MoE (4-bit AWQ · 30.5B / 3.3B Active)",
        "default_model": "cyankiwi/Qwen3-Coder-30B-A3B-Instruct-AWQ-4bit",
        "max_model_len": 16384,
    },
    "workstation_80b": {
        "label": "Workstation 64-80GB Hybrid MoE (Qwen3-Coder-Next 80B-A3B FP8)",
        "default_model": "Qwen/Qwen3-Coder-Next-FP8",
        "max_model_len": 65536,
    },
    "cluster_480b": {
        "label": "Enterprise Multi-GPU Cluster (Qwen3-Coder-480B-A35B-Instruct FP8)",
        "default_model": "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8",
        "max_model_len": 131072,
    },
}

PEER_GPU1_PORTS = (3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010, 3011, 3013, 3014)


def resolve_coder_profile() -> dict[str, Any]:
    prof_key = os.getenv("CODER_PROFILE", "gpu_24gb_moe_4bit").strip()
    base = HARDWARE_PROFILES.get(prof_key, HARDWARE_PROFILES["gpu_24gb_moe_4bit"])
    model_id = os.getenv("CODER_MODEL_ID", base["default_model"]).strip()
    remote_url = os.getenv("CODER_BACKEND_URL", "").strip()
    max_len = int(os.getenv("CODER_MAX_MODEL_LEN", str(base["max_model_len"])))
    return {
        "profile_id": prof_key,
        "profile_label": base["label"],
        "model_id": model_id,
        "remote_backend_url": remote_url or None,
        "local_vllm_url": f"http://127.0.0.1:{LOCAL_CODER_PORT}/v1",
        "max_model_len": max_len,
    }


def query_physical_gpu1_vram_mib() -> tuple[float, float, float]:
    """Returns `(used_mib, free_mib, total_mib)` for physical GPU-1 via host `nvidia-smi`."""
    if not shutil.which("nvidia-smi"):
        return (0.0, 24576.0, 24576.0)
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        rows = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
        target = rows[1] if len(rows) >= 2 else (rows[0] if rows else "")
        if target:
            parts = [float(x.strip()) for x in target.split(",")]
            return (parts[1], parts[2], parts[3])
    except Exception:
        pass
    return (0.0, 24576.0, 24576.0)


def offload_idle_gpu1_peers() -> list[int]:
    """Calls Phase 7 `POST /v1/offload` on all peer GPU-1 specialists (:3001..:3014) to clear GPU-1 VRAM before loading 30B-A3B."""
    offloaded_ports: list[int] = []
    with httpx.Client(timeout=4.0) as client:
        for port in PEER_GPU1_PORTS:
            try:
                r = client.post(f"http://127.0.0.1:{port}/v1/offload")
                if r.status_code == 200:
                    offloaded_ports.append(port)
            except Exception:
                continue
    return offloaded_ports


def _inspect_gpu0_vllm_image_and_hf_mount() -> tuple[str, list[str]]:
    """Reuses the exact locally cached `vllm/vllm-openai` image and HuggingFace cache volume from `rampage-vllm-gpu0`."""
    default_hf = str(Path.home() / ".cache" / "huggingface")
    Path(default_hf).mkdir(parents=True, exist_ok=True)
    image = os.getenv("CODER_VLLM_IMAGE", "vllm/vllm-openai:latest")
    mount_args = ["-v", f"{default_hf}:/root/.cache/huggingface"]

    if not shutil.which("docker"):
        return image, mount_args

    try:
        proc = subprocess.run(
            ["docker", "inspect", "rampage-vllm-gpu0"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            info = json.loads(proc.stdout)[0]
            cfg_img = (info.get("Config") or {}).get("Image")
            if cfg_img:
                image = cfg_img
            for m in info.get("Mounts") or []:
                if m.get("Destination") == "/root/.cache/huggingface":
                    if m.get("Type") == "volume" and m.get("Name"):
                        mount_args = ["-v", f"{m['Name']}:/root/.cache/huggingface"]
                    elif m.get("Source"):
                        mount_args = ["-v", f"{m['Source']}:/root/.cache/huggingface"]
                    break
    except Exception:
        pass
    return image, mount_args


def is_local_coder_engine_awake() -> bool:
    base = f"http://127.0.0.1:{LOCAL_CODER_PORT}"
    try:
        with httpx.Client(timeout=2.5) as client:
            r = client.get(f"{base}/v1/models")
            if r.status_code != 200:
                return False
            # Check if vLLM dev sleep mode reports sleeping
            sr = client.get(f"{base}/is_sleeping")
            if sr.status_code == 200 and sr.json().get("is_sleeping") is True:
                return False
            return True
    except Exception:
        return False


def offload_local_coder_engine() -> dict[str, Any]:
    """
    Releases GPU-1 VRAM occupied by `Qwen3-Coder-30B-A3B-Instruct-AWQ-4bit`:
      1) Tries sub-second vLLM `POST /sleep?level=1` (backs up 4-bit weights to CPU RAM, frees GPU-1 KV + weights).
      2) Verifies GPU-1 VRAM actually dropped; if not (or if older vLLM lacks sleep mode), stops `rampage-vllm-coder-gpu1`.
    """
    used_before, _, _ = query_physical_gpu1_vram_mib()
    base = f"http://127.0.0.1:{LOCAL_CODER_PORT}"
    method_used = "already_idle"

    try:
        with httpx.Client(timeout=12.0) as client:
            r = client.post(f"{base}/sleep", params={"level": 1})
            if r.status_code == 200:
                time.sleep(0.6)
                used_mid, _, _ = query_physical_gpu1_vram_mib()
                if used_before - used_mid >= 4000.0 or used_mid < 5000.0:
                    return {
                        "status": "sleeping_in_cpu_ram",
                        "vram_before_mib": round(used_before, 1),
                        "vram_after_mib": round(used_mid, 1),
                        "freed_mib": round(max(0.0, used_before - used_mid), 1),
                    }
    except Exception:
        pass

    if shutil.which("docker"):
        subprocess.run(
            ["docker", "stop", "-t", "4", CONTAINER_NAME],
            capture_output=True,
            text=True,
            check=False,
        )
        method_used = "container_stopped"

    time.sleep(0.4)
    used_after, _, _ = query_physical_gpu1_vram_mib()
    return {
        "status": method_used,
        "vram_before_mib": round(used_before, 1),
        "vram_after_mib": round(used_after, 1),
        "freed_mib": round(max(0.0, used_before - used_after), 1),
    }


def _launch_coder_container(model_id: str, max_model_len: int, gpu_util: float, enable_sleep: bool) -> None:
    image, mount_args = _inspect_gpu0_vllm_image_and_hf_mount()
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], capture_output=True, check=False)

    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        CONTAINER_NAME,
        "--gpus",
        '"device=1"',
        "--ipc=host",
        "-p",
        f"127.0.0.1:{LOCAL_CODER_PORT}:8000",
        *mount_args,
    ]
    if os.getenv("HF_TOKEN"):
        cmd.extend(["-e", f"HF_TOKEN={os.environ['HF_TOKEN']}"])
    if enable_sleep:
        cmd.extend(["-e", "VLLM_SERVER_DEV_MODE=1"])

    cmd.extend(
        [
            image,
            "--model",
            model_id,
            "--port",
            "8000",
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            f"{gpu_util:.2f}",
            "--max-num-seqs",
            "4",
            "--trust-remote-code",
        ]
    )
    if enable_sleep:
        cmd.append("--enable-sleep-mode")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to start {CONTAINER_NAME}: {proc.stderr.strip()}")


def ensure_coder_backend_ready(*, verbose: bool = True) -> dict[str, Any]:
    """
    Ensures the configured coding LLM backend is awake and ready:
      - If `CODER_BACKEND_URL` is set (e.g. 80B/480B remote cluster), uses it directly.
      - Otherwise offloads idle GPU-1 peer specialists (:3001..:3014), wakes sleeping vLLM or launches
        `rampage-vllm-coder-gpu1` on GPU-1 with desktop-safe VRAM headroom, streaming progress logs.
    """
    prof = resolve_coder_profile()
    if prof["remote_backend_url"]:
        return {
            "base_url": prof["remote_backend_url"].rstrip("/"),
            "api_key": os.getenv("CODER_API_KEY", os.getenv("LLM_API_KEY", "local-rampage-token")),
            "model_id": prof["model_id"],
            "hardware_profile": prof["profile_label"],
            "offloaded_peers": [],
        }

    base = f"http://127.0.0.1:{LOCAL_CODER_PORT}"
    if is_local_coder_engine_awake():
        return {
            "base_url": f"{base}/v1",
            "api_key": "local-rampage-token",
            "model_id": prof["model_id"],
            "hardware_profile": prof["profile_label"],
            "offloaded_peers": [],
        }

    # 1. Reclaim GPU-1 VRAM from idle foundation specialists (:3001..:3014) first!
    offloaded = offload_idle_gpu1_peers()
    time.sleep(0.5)

    # 2. If container is already running in sleep(level=1), wake it in <1s!
    try:
        with httpx.Client(timeout=15.0) as client:
            sr = client.get(f"{base}/is_sleeping")
            if sr.status_code == 200 and sr.json().get("is_sleeping") is True:
                if verbose:
                    print(f"[svc-coder GPU-1] Waking {prof['model_id']} from CPU RAM sleep...")
                wr = client.post(f"{base}/wake_up")
                if wr.status_code == 200 and is_local_coder_engine_awake():
                    return {
                        "base_url": f"{base}/v1",
                        "api_key": "local-rampage-token",
                        "model_id": prof["model_id"],
                        "hardware_profile": prof["profile_label"],
                        "offloaded_peers": offloaded,
                    }
    except Exception:
        pass

    # 3. Check if stopped container exists or launch fresh with desktop-safe gpu_memory_utilization
    _, free_mib, total_mib = query_physical_gpu1_vram_mib()
    # Reserve ~1,100 MiB safety margin for CUDA context & any desktop Xorg buffers on GPU-1
    safe_util = round(min(0.88, max(0.74, (free_mib - 1100.0) / max(total_mib, 1.0))), 2)
    if verbose:
        print(
            f"[svc-coder GPU-1] Offloaded {len(offloaded)} peer service(s); GPU-1 free={free_mib:.0f}/{total_mib:.0f} MiB -> "
            f"starting {prof['model_id']} (util={safe_util:.2f}, max_len={prof['max_model_len']})..."
        )

    _launch_coder_container(prof["model_id"], prof["max_model_len"], safe_util, enable_sleep=True)

    # Poll readiness (up to 30 min on first-time 15.5 GB download; prints concise log tail every 10s)
    deadline = time.time() + 1800.0
    retried_without_sleep = False
    last_log_line = ""
    last_print_t = 0.0

    while time.time() < deadline:
        if is_local_coder_engine_awake():
            if verbose:
                print(f"[svc-coder GPU-1] {prof['model_id']} is ONLINE on GPU-1 (:{LOCAL_CODER_PORT})!")
            return {
                "base_url": f"{base}/v1",
                "api_key": "local-rampage-token",
                "model_id": prof["model_id"],
                "hardware_profile": prof["profile_label"],
                "offloaded_peers": offloaded,
            }

        # Check if container exited unexpectedly (e.g., if older vLLM flag rejected --enable-sleep-mode)
        st = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER_NAME],
            capture_output=True,
            text=True,
            check=False,
        )
        is_running = st.stdout.strip().lower() == "true"
        logs_proc = subprocess.run(
            ["docker", "logs", "--tail", "8", CONTAINER_NAME],
            capture_output=True,
            text=True,
            check=False,
        )
        combined_logs = ((logs_proc.stdout or "") + "\n" + (logs_proc.stderr or "")).strip()

        if not is_running:
            if not retried_without_sleep and "enable-sleep-mode" in combined_logs:
                retried_without_sleep = True
                if verbose:
                    print("[svc-coder GPU-1] Retrying container launch without --enable-sleep-mode...")
                _launch_coder_container(prof["model_id"], prof["max_model_len"], safe_util, enable_sleep=False)
                time.sleep(2.0)
                continue
            raise RuntimeError(f"{CONTAINER_NAME} exited during startup:\n{combined_logs[-1200:]}")

        if verbose and (time.time() - last_print_t >= 10.0) and combined_logs:
            tail_ln = combined_logs.splitlines()[-1].strip()
            if tail_ln and tail_ln != last_log_line:
                print(f"  [vllm-coder-gpu1] {tail_ln[:140]}")
                last_log_line = tail_ln
                last_print_t = time.time()

        time.sleep(2.5)

    raise TimeoutError(f"Timed out waiting for {CONTAINER_NAME} ({prof['model_id']}) on :{LOCAL_CODER_PORT}.")
