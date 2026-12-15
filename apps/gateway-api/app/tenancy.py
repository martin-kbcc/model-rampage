from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import asdict, dataclass
import re
from typing import Any, Awaitable, Callable, Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from rampage_contracts.tenancy import (
    GpuQuotaExceededError,
    TenantAccessDeniedError,
    get_storage_scope,
    tenant_storage_context,
)

# CPU-only foundation services consume 0 serverless GPU credits
CPU_ONLY_SERVICES = {"svc-optimizer"}


@dataclass(frozen=True)
class TenantContext:
    owner_uid: str = "local"
    email: str | None = None
    display_name: str | None = "Local Workstation"
    edition: Literal["local", "cloud"] = "local"
    is_admin: bool = True
    daily_gpu_limit: int | None = None
    daily_gpu_used: int = 0

    @property
    def safe_uid(self) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_.-]", "_", self.owner_uid.strip())
        return cleaned or "local"

    @property
    def slug_uid(self) -> str:
        cleaned = re.sub(r"[^a-z0-9_]+", "_", self.owner_uid.strip().lower()).strip("_")
        return cleaned or "local"


DEFAULT_LOCAL_TENANT = TenantContext()
_CURRENT_TENANT: ContextVar[TenantContext] = ContextVar(
    "rampage_gateway_tenant",
    default=DEFAULT_LOCAL_TENANT,
)

TenantResolver = Callable[[Request], Awaitable[TenantContext]]
GpuQuotaConsumer = Callable[[TenantContext, str], Awaitable[TenantContext]]
TenantOwnerBinder = Callable[[str, str, str, str | None], Awaitable[None]]


@dataclass
class TenancyHooks:
    tenant_resolver: TenantResolver | None = None
    gpu_quota_consumer: GpuQuotaConsumer | None = None
    tenant_owner_binder: TenantOwnerBinder | None = None


async def bind_current_tenant_resource(
    resource_kind: str,
    resource_id: str,
    slug: str | None = None,
) -> None:
    tenant = get_current_tenant()
    if tenant.edition == "local" or not resource_id:
        return
    hooks = _ACTIVE_HOOKS.get()
    if hooks and hooks.tenant_owner_binder is not None:
        await hooks.tenant_owner_binder(resource_kind, str(resource_id), tenant.owner_uid, slug)


_ACTIVE_HOOKS: ContextVar[TenancyHooks | None] = ContextVar("rampage_tenancy_hooks", default=None)

_FORBIDDEN_CLOUD_SQL_TOKENS = (
    "s3://",
    "gs://",
    "file://",
    "http://",
    "https://",
    "read_parquet",
    "read_csv",
    "read_json",
    "parquet_scan",
    "csv_scan",
    "glob(",
)


def get_current_tenant() -> TenantContext:
    return _CURRENT_TENANT.get()


def set_current_tenant(ctx: TenantContext) -> Token[TenantContext]:
    return _CURRENT_TENANT.set(ctx)


def reset_current_tenant(tok: Token[TenantContext]) -> None:
    _CURRENT_TENANT.reset(tok)


def encode_tenant_slug(slug: str) -> str:
    tenant = get_current_tenant()
    clean = (slug or "").strip()
    if tenant.edition == "local" or tenant.owner_uid == "local" or not clean:
        return clean
    prefix = f"t_{tenant.slug_uid}__"
    low = clean.lower()
    body = clean[len(prefix) :] if low.startswith(prefix) else clean
    clean_body = re.sub(r"[^a-z0-9_]+", "_", body.lower()).strip("_") or "dataset"
    return f"{prefix}{clean_body}"


def decode_tenant_slug(db_slug: str) -> tuple[str, bool]:
    tenant = get_current_tenant()
    raw = str(db_slug or "")
    if tenant.edition == "local" or tenant.owner_uid == "local":
        if raw.startswith("t_") and "__" in raw:
            return raw, False
        return raw, True
    prefix = f"t_{tenant.slug_uid}__"
    if raw.lower().startswith(prefix):
        return raw[len(prefix) :], True
    return raw, False


def validate_tenant_sql_query(sql_query: str) -> None:
    """Blocks direct bucket/filesystem scan escapes in DuckDB SQL when cloud multi-tenancy is enforced."""
    scope = get_storage_scope()
    if not scope.enforce:
        return
    low = (sql_query or "").lower()
    for tok in _FORBIDDEN_CLOUD_SQL_TOKENS:
        if tok in low:
            raise TenantAccessDeniedError(
                f"Direct file/bucket reader '{tok}' is disabled in multi-tenant SQL; query the bound `dataset` or `predictions` views."
            )


async def consume_gpu_quota_for_service(service_id: str) -> None:
    tenant = get_current_tenant()
    if tenant.edition == "local" or service_id in CPU_ONLY_SERVICES:
        return
    hooks = _ACTIVE_HOOKS.get()
    if hooks and hooks.gpu_quota_consumer is not None:
        updated = await hooks.gpu_quota_consumer(tenant, service_id)
        _CURRENT_TENANT.set(updated)


def install_tenancy_seam(app: FastAPI, hooks: TenancyHooks | None = None) -> TenancyHooks:
    active_hooks = hooks or TenancyHooks()
    app.state.tenancy_hooks = active_hooks

    @app.exception_handler(TenantAccessDeniedError)
    async def _handle_tenant_denied(_req: Request, exc: TenantAccessDeniedError) -> JSONResponse:
        return JSONResponse(
            status_code=403,
            content={"detail": str(exc), "code": "TENANT_ACCESS_DENIED"},
        )

    @app.exception_handler(GpuQuotaExceededError)
    async def _handle_quota_exceeded(_req: Request, exc: GpuQuotaExceededError) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={
                "detail": str(exc),
                "code": "DAILY_GPU_QUOTA_EXCEEDED",
                "daily_gpu_used": exc.used,
                "daily_gpu_limit": exc.limit,
            },
        )

    if not any(getattr(r, "path", None) == "/v1/me" for r in app.router.routes):

        @app.get("/v1/me")
        async def http_current_user() -> dict[str, Any]:
            return asdict(get_current_tenant())

    class _OpenCoreTenancyASGIMiddleware:
        def __init__(self, inner_app: Any) -> None:
            self.app = inner_app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope["type"] != "http":
                await self.app(scope, receive, send)
                return

            req = Request(scope, receive=receive)
            h_obj: TenancyHooks = getattr(app.state, "tenancy_hooks", active_hooks)
            h_tok = _ACTIVE_HOOKS.set(h_obj)
            try:
                if h_obj.tenant_resolver is not None:
                    tenant = await h_obj.tenant_resolver(req)
                else:
                    tenant = DEFAULT_LOCAL_TENANT

                t_tok = set_current_tenant(tenant)
                try:
                    with tenant_storage_context(
                        tenant.owner_uid,
                        enforce=(tenant.edition == "cloud"),
                    ):
                        await self.app(scope, receive, send)
                finally:
                    reset_current_tenant(t_tok)
            except TenantAccessDeniedError as exc:
                resp = JSONResponse(
                    status_code=403,
                    content={"detail": str(exc), "code": "TENANT_ACCESS_DENIED"},
                )
                await resp(scope, receive, send)
            except GpuQuotaExceededError as exc:
                resp = JSONResponse(
                    status_code=429,
                    content={
                        "detail": str(exc),
                        "code": "DAILY_GPU_QUOTA_EXCEEDED",
                        "daily_gpu_used": exc.used,
                        "daily_gpu_limit": exc.limit,
                    },
                )
                await resp(scope, receive, send)
            finally:
                _ACTIVE_HOOKS.reset(h_tok)

    app.add_middleware(_OpenCoreTenancyASGIMiddleware)
    return active_hooks
