from __future__ import annotations
from .cloud_storage import build_cloud_agnostic_s3_client, detect_storage_provider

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



_NVME_CACHE_ROOT = "/tmp/rampage_nvme_cache"


def _resolve_sandboxed_nvme_file(uri: str):
    from pathlib import Path as _P
    import os as _os
    root = _P(_os.getenv("RAMPAGE_NVME_CACHE_DIR", _NVME_CACHE_ROOT)).resolve()
    target = _P(uri[7:]).resolve()
    if not target.is_relative_to(root):
        raise PermissionError(f"Local file:// URI must reside inside {root}, got {target}")
    return target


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

    def _s3_client_handle(self):
        for attr in ("client", "_client", "s3", "_s3"):
            val = getattr(self, attr, None)
            if val is not None and hasattr(val, "put_object"):
                return val
        raise AttributeError("ArtifactStore has no initialized S3 client attribute.")

    def _bucket_name(self) -> str:
        for attr in ("bucket", "bucket_name", "_bucket"):
            val = getattr(self, attr, None)
            if isinstance(val, str) and val:
                return val
        import os
        return os.getenv("S3_BUCKET", "rampage-store")

    def _split_s3_uri(self, uri: str) -> tuple[str, str]:
        if uri.startswith("s3://"):
            rest = uri[5:]
            bkt, _, key = rest.partition("/")
            return bkt, key
        return self._bucket_name(), uri.lstrip("/")

    def storage_backend_info(self) -> dict:
        import os
        ep = getattr(self, "endpoint_url", None) or os.getenv("S3_ENDPOINT_URL") or getattr(getattr(self._s3_client_handle(), "meta", None), "endpoint_url", None)
        info = detect_storage_provider(ep)
        info["bucket"] = self._bucket_name()
        info["region"] = os.getenv("S3_REGION", "auto" if info["provider_id"] == "cloudflare_r2" else "us-east-1")
        return info

    def head_artifact(self, uri: str) -> dict:
        if isinstance(uri, str) and uri.startswith("file://"):
            p = _resolve_sandboxed_nvme_file(uri)
            st = p.stat()
            return {"uri": uri, "bucket": "local_nvme", "key": str(p), "byte_size": int(st.st_size), "content_type": "application/octet-stream", "etag": f"{st.st_mtime_ns:x}", "last_modified": ""}
        bkt, key = self._split_s3_uri(uri)
        resp = self._s3_client_handle().head_object(Bucket=bkt, Key=key)
        lm = resp.get("LastModified")
        return {
            "uri": f"s3://{bkt}/{key}",
            "bucket": bkt,
            "key": key,
            "byte_size": int(resp.get("ContentLength", 0)),
            "content_type": str(resp.get("ContentType", "application/octet-stream")),
            "etag": str(resp.get("ETag", "")).strip('"'),
            "last_modified": lm.isoformat() if hasattr(lm, "isoformat") else str(lm or ""),
        }

    def delete_artifact(self, uri: str) -> bool:
        bkt, key = self._split_s3_uri(uri)
        self._s3_client_handle().delete_object(Bucket=bkt, Key=key)
        return True

    def delete_prefix(self, prefix: str) -> int:
        """Deletes all objects under `prefix` in the active S3/R2/RustFS bucket while keeping the bucket intact."""
        bkt = self._bucket_name()
        clean_prefix = prefix.lstrip("/")
        if not clean_prefix:
            raise ValueError("Refusing to delete empty root prefix; pass an explicit folder prefix.")
        s3 = self._s3_client_handle()
        deleted_total = 0
        continuation: str | None = None
        while True:
            kwargs = {"Bucket": bkt, "Prefix": clean_prefix, "MaxKeys": 1000}
            if continuation:
                kwargs["ContinuationToken"] = continuation
            resp = s3.list_objects_v2(**kwargs)
            contents = resp.get("Contents") or []
            if contents:
                objs = [{"Key": item["Key"]} for item in contents if "Key" in item]
                if objs:
                    s3.delete_objects(Bucket=bkt, Delete={"Objects": objs, "Quiet": True})
                    deleted_total += len(objs)
            if not resp.get("IsTruncated"):
                break
            continuation = resp.get("NextContinuationToken")
        return deleted_total

    def create_presigned_put(
        self,
        key: str,
        content_type: str = "application/octet-stream",
        expires_in: int = 3600,
    ) -> dict:
        bkt = self._bucket_name()
        clean_key = key.lstrip("/")
        url = self._s3_client_handle().generate_presigned_url(
            "put_object",
            Params={"Bucket": bkt, "Key": clean_key, "ContentType": content_type},
            ExpiresIn=expires_in,
        )
        return {
            "upload_url": url,
            "artifact_uri": f"s3://{bkt}/{clean_key}",
            "bucket": bkt,
            "key": clean_key,
            "content_type": content_type,
            "expires_in": expires_in,
        }

    def init_multipart_upload(
        self,
        key: str,
        content_type: str = "application/octet-stream",
        part_count: int = 1,
        expires_in: int = 3600,
    ) -> dict:
        bkt = self._bucket_name()
        clean_key = key.lstrip("/")
        s3 = self._s3_client_handle()
        mp = s3.create_multipart_upload(Bucket=bkt, Key=clean_key, ContentType=content_type)
        upload_id = mp["UploadId"]
        part_urls = [
            {
                "part_number": p_num,
                "upload_url": s3.generate_presigned_url(
                    "upload_part",
                    Params={
                        "Bucket": bkt,
                        "Key": clean_key,
                        "UploadId": upload_id,
                        "PartNumber": p_num,
                    },
                    ExpiresIn=expires_in,
                ),
            }
            for p_num in range(1, max(1, int(part_count)) + 1)
        ]
        return {
            "upload_id": upload_id,
            "artifact_uri": f"s3://{bkt}/{clean_key}",
            "bucket": bkt,
            "key": clean_key,
            "part_urls": part_urls,
        }

    def complete_multipart_upload(
        self,
        key: str,
        upload_id: str,
        parts: list[dict],
    ) -> str:
        bkt = self._bucket_name()
        clean_key = key.lstrip("/")
        normalized_parts = sorted(
            [
                {
                    "PartNumber": int(p["PartNumber"] if "PartNumber" in p else p["part_number"]),
                    "ETag": str(p["ETag"] if "ETag" in p else p["etag"]),
                }
                for p in parts
            ],
            key=lambda item: item["PartNumber"],
        )
        self._s3_client_handle().complete_multipart_upload(
            Bucket=bkt,
            Key=clean_key,
            UploadId=upload_id,
            MultipartUpload={"Parts": normalized_parts},
        )
        return f"s3://{bkt}/{clean_key}"

    def abort_multipart_upload(self, key: str, upload_id: str) -> None:
        bkt = self._bucket_name()
        clean_key = key.lstrip("/")
        self._s3_client_handle().abort_multipart_upload(
            Bucket=bkt,
            Key=clean_key,
            UploadId=upload_id,
        )

if not getattr(ArtifactStore, "_nvme_fastpath_bound", False):
    _orig_download_bytes = ArtifactStore.download_bytes
    _orig_head_artifact = ArtifactStore.head_artifact

    def _nvme_aware_download_bytes(self, uri: str, *args, **kwargs) -> bytes:
        if isinstance(uri, str) and uri.startswith("file://"):
            return _resolve_sandboxed_nvme_file(uri).read_bytes()
        return _orig_download_bytes(self, uri, *args, **kwargs)

    def _nvme_aware_head_artifact(self, uri: str, *args, **kwargs) -> dict:
        if isinstance(uri, str) and uri.startswith("file://"):
            p = _resolve_sandboxed_nvme_file(uri)
            st = p.stat()
            return {
                "uri": uri,
                "bucket": "local_nvme",
                "key": str(p),
                "byte_size": int(st.st_size),
                "content_type": "application/octet-stream",
                "etag": f"{st.st_mtime_ns:x}",
                "last_modified": "",
            }
        return _orig_head_artifact(self, uri, *args, **kwargs)

    ArtifactStore.download_bytes = _nvme_aware_download_bytes
    ArtifactStore.head_artifact = _nvme_aware_head_artifact
    ArtifactStore._nvme_fastpath_bound = True


def _install_artifact_store_tenancy_hooks() -> None:
    import functools
    import inspect as _insp
    from rampage_contracts.tenancy import scope_s3_key, verify_s3_uri_access

    if getattr(ArtifactStore, "_tenancy_wrapped", False):
        return

    _KEY_PARAMS = {"key", "s3_key", "object_key"}
    _URI_PARAMS = {"uri", "s3_uri", "artifact_uri", "input_uri"}

    for attr_name, attr_val in list(ArtifactStore.__dict__.items()):
        if attr_name.startswith("_") or not callable(attr_val):
            continue
        if isinstance(attr_val, (staticmethod, classmethod)):
            continue
        sig = _insp.signature(attr_val)
        tracked_keys = [p for p in sig.parameters if p in _KEY_PARAMS]
        tracked_uris = [p for p in sig.parameters if p in _URI_PARAMS]
        # Wrap every public ArtifactStore method to enforce s3:// URI ownership & key scoping

        def _make_wrapper(fn, p_sig, k_names, u_names):
            @functools.wraps(fn)
            def _wrapped(*args, **kwargs):
                bound = p_sig.bind(*args, **kwargs)
                for kn in k_names:
                    v = bound.arguments.get(kn)
                    if isinstance(v, str):
                        if v.startswith("s3://"):
                            verify_s3_uri_access(v)
                        else:
                            bound.arguments[kn] = scope_s3_key(v)
                for arg_val in bound.arguments.values():
                    if isinstance(arg_val, str) and arg_val.startswith('s3://'):
                        verify_s3_uri_access(arg_val)
                return fn(*bound.args, **bound.kwargs)

            return _wrapped

        setattr(ArtifactStore, attr_name, _make_wrapper(attr_val, sig, tracked_keys, tracked_uris))

    setattr(ArtifactStore, "_tenancy_wrapped", True)


_install_artifact_store_tenancy_hooks()
