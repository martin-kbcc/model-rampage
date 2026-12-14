from __future__ import annotations

from datetime import datetime, timedelta
import io
import math
import numpy as np
import polars as pl


def build_multivariate_cascade_csv(*, n_steps: int = 320, seed: int = 42) -> bytes:
    """
    Generates a 320-minute x 10-sensor microservice & database observability matrix:
      - 7 healthy coupled load/resource metrics (diurnal traffic wave + periodic GC memory cycle + noise)
      - 3 cascading incident metrics while ingress traffic remains completely normal:
          1. db_lock_wait_ms         (ROOT CAUSE: erupts at step 228..258, 4.2ms -> ~86ms)
          2. api_p99_latency_ms      (SECONDARY:  erupts at step 232..260, 48ms  -> ~605ms)
          3. checkout_error_rate_pct (SYMPTOM:    erupts at step 235..261, 0.16% -> ~14.4%)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=np.float64)
    start_dt = datetime(2026, 12, 10, 9, 0, 0)
    timestamps = [(start_dt + timedelta(minutes=int(i))).isoformat() for i in range(n_steps)]

    load_wave = np.sin(2.0 * math.pi * t / 80.0) + 0.35 * np.cos(2.0 * math.pi * t / 40.0)

    ingress_rps = 1200.0 + 185.0 * load_wave + rng.normal(0.0, 14.0, n_steps)
    app_cpu_pct = 42.0 + 7.2 * load_wave + rng.normal(0.0, 0.85, n_steps)
    jvm_heap_mb = 1850.0 + 210.0 * (1.0 - np.cos(2.0 * math.pi * t / 32.0)) + 35.0 * load_wave + rng.normal(0.0, 14.0, n_steps)
    redis_hit_rate_pct = 96.6 - 0.25 * load_wave + rng.normal(0.0, 0.08, n_steps)
    net_rx_mbps = 185.0 + 28.0 * load_wave + rng.normal(0.0, 2.4, n_steps)
    disk_read_iops = 640.0 + 92.0 * load_wave + rng.normal(0.0, 9.0, n_steps)
    worker_queue_depth = 14.0 + 3.1 * load_wave + rng.normal(0.0, 0.55, n_steps)

    db_lock_wait_ms = 4.2 + 0.55 * load_wave + rng.normal(0.0, 0.22, n_steps)
    api_p99_latency_ms = 48.0 + 6.5 * load_wave + rng.normal(0.0, 1.4, n_steps)
    checkout_error_rate_pct = np.clip(0.16 + 0.03 * load_wave + rng.normal(0.0, 0.025, n_steps), 0.02, None)

    for idx in range(228, min(n_steps, 259)):
        env = math.sin(math.pi * (idx - 227) / 32.0) ** 0.7
        db_lock_wait_ms[idx] += 82.0 * env + float(rng.normal(0.0, 2.2))

    for idx in range(232, min(n_steps, 261)):
        env = math.sin(math.pi * (idx - 231) / 30.0) ** 0.75
        api_p99_latency_ms[idx] += 555.0 * env + float(rng.normal(0.0, 10.0))

    for idx in range(235, min(n_steps, 262)):
        env = math.sin(math.pi * (idx - 234) / 28.0) ** 0.8
        checkout_error_rate_pct[idx] += 14.2 * env + float(rng.normal(0.0, 0.30))

    df = pl.DataFrame(
        {
            "timestamp": timestamps,
            "ingress_rps": np.round(ingress_rps, 2),
            "app_cpu_pct": np.round(app_cpu_pct, 2),
            "jvm_heap_mb": np.round(jvm_heap_mb, 2),
            "redis_hit_rate_pct": np.round(redis_hit_rate_pct, 3),
            "net_rx_mbps": np.round(net_rx_mbps, 2),
            "disk_read_iops": np.round(disk_read_iops, 2),
            "worker_queue_depth": np.round(worker_queue_depth, 2),
            "db_lock_wait_ms": np.round(db_lock_wait_ms, 3),
            "api_p99_latency_ms": np.round(api_p99_latency_ms, 2),
            "checkout_error_rate_pct": np.round(checkout_error_rate_pct, 3),
        }
    )
    buf = io.BytesIO()
    df.write_csv(buf)
    return buf.getvalue()
