from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel
import yaml


class RegisteredService(BaseModel):
    service_id: str
    domain: str
    display_name: str
    base_url: str
    timeout_s: float = 300.0
    enabled: bool = True


class GatewaySettings(BaseModel):
    llm_base_url: str = os.getenv("CONCIERGE_LLM_BASE_URL", "http://localhost:8000/v1")
    llm_api_key: str = os.getenv("CONCIERGE_LLM_API_KEY", "local-vllm")
    llm_model: str = os.getenv("CONCIERGE_LLM_MODEL", "Qwen/Qwen3-8B-FP8")
    registry_path: Path = Path(
        os.getenv(
            "SERVICES_REGISTRY_PATH",
            str(Path(__file__).resolve().parents[3] / "services_registry.yaml"),
        )
    )

    def load_services(self) -> dict[str, RegisteredService]:
        raw = yaml.safe_load(self.registry_path.read_text()) or {}
        out: dict[str, RegisteredService] = {}
        for sid, cfg in (raw.get("services") or {}).items():
            if not cfg.get("enabled", True):
                continue
            url = os.getenv(cfg["url_env"], cfg["default_url"]).rstrip("/")
            out[sid] = RegisteredService(
                service_id=sid,
                domain=cfg["domain"],
                display_name=cfg["display_name"],
                base_url=url,
                timeout_s=float(cfg.get("timeout_s", 300)),
                enabled=True,
            )
        return out
