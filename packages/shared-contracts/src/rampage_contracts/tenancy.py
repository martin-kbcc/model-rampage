from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
import re
from typing import Iterator


class TenantAccessDeniedError(PermissionError):
    """Raised when an authenticated tenant attempts to access another tenant's resource or S3/GCS URI."""


class GpuQuotaExceededError(RuntimeError):
    """Raised when a standard cloud user exceeds their daily serverless GPU execution quota."""

    def __init__(self, message: str, *, used: int, limit: int) -> None:
        super().__init__(message)
        self.used = used
        self.limit = limit


@dataclass(frozen=True)
class TenantStorageScope:
    owner_uid: str = "local"
    enforce: bool = False

    @property
    def safe_uid(self) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_.-]", "_", self.owner_uid.strip())
        return cleaned or "local"

    @property
    def user_prefix(self) -> str:
        return f"users/{self.safe_uid}"


DEFAULT_STORAGE_SCOPE = TenantStorageScope(owner_uid="local", enforce=False)
_STORAGE_SCOPE_VAR: ContextVar[TenantStorageScope] = ContextVar(
    "rampage_tenant_storage_scope",
    default=DEFAULT_STORAGE_SCOPE,
)


def get_storage_scope() -> TenantStorageScope:
    return _STORAGE_SCOPE_VAR.get()


def set_storage_scope(scope: TenantStorageScope) -> Token[TenantStorageScope]:
    return _STORAGE_SCOPE_VAR.set(scope)


def reset_storage_scope(token: Token[TenantStorageScope]) -> None:
    _STORAGE_SCOPE_VAR.reset(token)


@contextmanager
def tenant_storage_context(owner_uid: str, *, enforce: bool = True) -> Iterator[TenantStorageScope]:
    active_enforce = bool(enforce and owner_uid and owner_uid != "local")
    scope = TenantStorageScope(owner_uid=owner_uid or "local", enforce=active_enforce)
    tok = set_storage_scope(scope)
    try:
        yield scope
    finally:
        reset_storage_scope(tok)


def scope_s3_key(key: str, scope: TenantStorageScope | None = None) -> str:
    """Prefixes S3 object keys with `users/{uid}/` when multi-tenant cloud enforcement is active."""
    active = scope if scope is not None else get_storage_scope()
    if not active.enforce or active.owner_uid == "local":
        return key
    clean = key.strip("/")
    if clean.startswith("rag_cache/"):
        return clean
    prefix = f"{active.user_prefix}/"
    if clean.startswith(prefix):
        return clean
    if clean.startswith("users/"):
        raise TenantAccessDeniedError(
            f"Cross-tenant write blocked: key '{clean}' is outside workspace '{prefix}'."
        )
    return f"{prefix}{clean}"


def verify_s3_uri_access(uri: str | None, scope: TenantStorageScope | None = None) -> None:
    """Verifies an `s3://bucket/key` URI belongs to the active tenant when multi-tenant cloud enforcement is active."""
    if not uri or uri == "greenfield://empty":
        return
    active = scope if scope is not None else get_storage_scope()
    if not active.enforce or active.owner_uid == "local":
        return
    if not uri.startswith("s3://"):
        raise TenantAccessDeniedError(f"Disallowed storage URI scheme in multi-tenant mode: '{uri}'.")
    without_scheme = uri[len("s3://") :].split("?", 1)[0]
    parts = without_scheme.split("/", 1)
    key = parts[1].strip("/") if len(parts) == 2 else ""
    allowed_prefix = f"{active.user_prefix}/"
    if not (key.startswith(allowed_prefix) or key.startswith("public/")):
        raise TenantAccessDeniedError(
            f"Cross-tenant access denied: artifact '{uri}' does not belong to workspace '{allowed_prefix}'."
        )
