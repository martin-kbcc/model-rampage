from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError


@dataclass(frozen=True)
class S3Settings:
    endpoint_url: str | None
    public_endpoint_url: str | None
    access_key: str
    secret_key: str
    bucket: str
    region: str = "us-east-1"

    @classmethod
    def from_env(cls) -> S3Settings:
        endpoint = os.getenv("S3_ENDPOINT_URL", "http://localhost:9000") or None
        public_ep = os.getenv("S3_PUBLIC_ENDPOINT_URL", endpoint) or None
        return cls(
            endpoint_url=endpoint,
            public_endpoint_url=public_ep,
            access_key=os.getenv("S3_ACCESS_KEY", "rampage"),
            secret_key=os.getenv("S3_SECRET_KEY", "rampage_secret_key"),
            bucket=os.getenv("S3_BUCKET", "rampage-store"),
            region=os.getenv("S3_REGION", "us-east-1"),
        )


class ArtifactStore:
    """Unified S3/RustFS/R2 client passing s3:// URIs across decoupled microservices."""

    def __init__(self, settings: S3Settings | None = None) -> None:
        self.settings = settings or S3Settings.from_env()
        boto_cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"})
        self._client = boto3.client(
            "s3",
            endpoint_url=self.settings.endpoint_url,
            aws_access_key_id=self.settings.access_key,
            aws_secret_access_key=self.settings.secret_key,
            region_name=self.settings.region,
            config=boto_cfg,
        )
        self._public_client = boto3.client(
            "s3",
            endpoint_url=self.settings.public_endpoint_url,
            aws_access_key_id=self.settings.access_key,
            aws_secret_access_key=self.settings.secret_key,
            region_name=self.settings.region,
            config=boto_cfg,
        )

    def ensure_bucket(self, bucket: str | None = None) -> str:
        target_bucket = bucket or self.settings.bucket
        try:
            self._client.head_bucket(Bucket=target_bucket)
        except ClientError:
            try:
                self._client.create_bucket(Bucket=target_bucket)
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                if code not in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
                    raise
        return target_bucket

    def build_uri(self, object_key: str, bucket: str | None = None) -> str:
        target_bucket = bucket or self.settings.bucket
        return f"s3://{target_bucket}/{object_key.lstrip('/')}"

    @staticmethod
    def parse_uri(s3_uri: str) -> tuple[str, str]:
        parsed = urlparse(s3_uri)
        if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
            raise ValueError(f"Invalid S3 URI: {s3_uri!r}")
        return parsed.netloc, parsed.path.lstrip("/")

    def upload_bytes(
        self,
        data: bytes,
        object_key: str,
        content_type: str = "application/octet-stream",
    ) -> str:
        self._client.put_object(
            Bucket=self.settings.bucket,
            Key=object_key.lstrip("/"),
            Body=data,
            ContentType=content_type,
        )
        return self.build_uri(object_key)

    def download_bytes(self, s3_uri: str) -> bytes:
        bucket, key = self.parse_uri(s3_uri)
        resp = self._client.get_object(Bucket=bucket, Key=key)
        return resp["Body"].read()

    def upload_file(self, local_path: str | Path, object_key: str) -> str:
        self._client.upload_file(str(local_path), self.settings.bucket, object_key.lstrip("/"))
        return self.build_uri(object_key)

    def download_file(self, s3_uri: str, local_path: str | Path) -> Path:
        bucket, key = self.parse_uri(s3_uri)
        dest = Path(local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(bucket, key, str(dest))
        return dest

    def put_json(self, payload: dict[str, Any] | list[Any], object_key: str) -> str:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return self.upload_bytes(encoded, object_key, content_type="application/json")

    def get_json(self, s3_uri: str) -> Any:
        return json.loads(self.download_bytes(s3_uri).decode("utf-8"))

    def presign_upload(
        self,
        object_key: str,
        content_type: str = "application/octet-stream",
        expires_in: int = 3600,
    ) -> tuple[str, str]:
        clean_key = object_key.lstrip("/")
        url = self._public_client.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self.settings.bucket,
                "Key": clean_key,
                "ContentType": content_type,
            },
            ExpiresIn=expires_in,
        )
        return url, self.build_uri(clean_key)

    def presign_download(self, s3_uri: str, expires_in: int = 3600) -> str:
        bucket, key = self.parse_uri(s3_uri)
        return self._public_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=expires_in,
        )
