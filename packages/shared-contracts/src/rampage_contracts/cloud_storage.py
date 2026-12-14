from __future__ import annotations

import inspect
import os
from typing import Any
import boto3
from botocore.config import Config


def detect_storage_provider(endpoint_url: str | None) -> dict[str, Any]:
    ep = (endpoint_url or "").strip()
    low = ep.lower()
    if not ep or "amazonaws.com" in low:
        return {
            "provider_id": "aws_s3",
            "display_name": "Amazon S3",
            "zero_egress": False,
            "endpoint_url": ep or "https://s3.amazonaws.com",
        }
    if "r2.cloudflarestorage.com" in low:
        return {
            "provider_id": "cloudflare_r2",
            "display_name": "Cloudflare R2 (Zero-Egress Multi-Cloud)",
            "zero_egress": True,
            "endpoint_url": ep,
        }
    if "storage.googleapis.com" in low:
        return {
            "provider_id": "gcs_s3",
            "display_name": "Google Cloud Storage (S3 Interop)",
            "zero_egress": False,
            "endpoint_url": ep,
        }
    return {
        "provider_id": "rustfs_local",
        "display_name": "RustFS Local NVMe S3",
        "zero_egress": True,
        "endpoint_url": ep,
    }


def build_cloud_agnostic_s3_client(
    endpoint_url: str | None,
    access_key: str | None,
    secret_key: str | None,
    region_name: str | None = None,
) -> Any:
    info = detect_storage_provider(endpoint_url)
    eff_region = region_name or os.getenv("S3_REGION") or (
        "auto" if info["provider_id"] == "cloudflare_r2" else "us-east-1"
    )
    addressing = os.getenv("S3_ADDRESSING_STYLE", "path")

    cfg_kwargs: dict[str, Any] = {
        "signature_version": "s3v4",
        "s3": {"addressing_style": addressing},
    }
    cfg_sig = inspect.signature(Config.__init__).parameters
    if "request_checksum_calculation" in cfg_sig:
        cfg_kwargs["request_checksum_calculation"] = "when_required"
    if "response_checksum_validation" in cfg_sig:
        cfg_kwargs["response_checksum_validation"] = "when_required"

    client_kwargs: dict[str, Any] = {
        "region_name": eff_region,
        "config": Config(**cfg_kwargs),
    }
    if endpoint_url:
        client_kwargs["endpoint_url"] = endpoint_url
    if access_key and secret_key:
        client_kwargs["aws_access_key_id"] = access_key
        client_kwargs["aws_secret_access_key"] = secret_key

    return boto3.client("s3", **client_kwargs)
