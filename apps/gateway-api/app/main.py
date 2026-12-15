from __future__ import annotations
from app.tenancy import install_tenancy_seam
from app.routers.pipelines import router as pipelines_router
from app.routers.advisor import router as advisor_router
from app.routers.predictors import router as predictors_router
from app.routers.jobs import router as jobs_router
from app.routers.datasets import router as datasets_router

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.concierge.agent import build_openai_compatible_model, create_concierge_agent
from app.concierge.tools import ServiceRegistryClient
from app.config import GatewaySettings
from app.db import get_pool
from app.routers import artifacts, chat, threads, uploads


@asynccontextmanager
async def _lifespan(_: FastAPI):
    await get_pool()
    yield


def create_gateway_app(
    custom_model: Any | None = None,
    registry_client: ServiceRegistryClient | None = None,
) -> FastAPI:
    settings = GatewaySettings()
    app = FastAPI(
        title="Model Rampage - Concierge Gateway API",
        version="0.2.0",
        lifespan=_lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    services = settings.load_services()
    app.state.settings = settings
    app.state.registry_client = registry_client or ServiceRegistryClient(services)
    model = custom_model or build_openai_compatible_model(settings)
    app.state.concierge_agent = create_concierge_agent(model)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        caps = await app.state.registry_client.list_capabilities()
        return {"gateway": "ok", "database": "postgresql-17", "services": caps}

    app.include_router(uploads.router)
    app.include_router(artifacts.router)
    app.include_router(chat.router)
    app.include_router(threads.router)

    app.include_router(datasets_router)
    if registry_client is not None:
        app.state.registry = registry_client
    app.include_router(jobs_router)
    app.include_router(predictors_router)
    app.state.llm_model = custom_model
    app.include_router(advisor_router)
    if registry_client is not None:
        app.state.registry = registry_client
    app.include_router(pipelines_router)

    class _AtDatasetMentionASGIMiddleware:
        def __init__(self, inner_app):
            self.app = inner_app

        async def __call__(self, scope, receive, send):
            if (
                scope["type"] == "http"
                and scope.get("method") == "POST"
                and scope.get("path", "").split("?", 1)[0].rstrip("/") in ("/v1/chat", "/v1/chat/stream")
            ):
                chunks: list[bytes] = []
                more = True
                while more:
                    event = await receive()
                    if event["type"] == "http.request":
                        chunks.append(event.get("body", b""))
                        more = bool(event.get("more_body", False))
                    else:
                        more = False
                raw_body = b"".join(chunks)
                final_body = raw_body
                if raw_body and b"@" in raw_body:
                    try:
                        import json as _json
                        from app.catalog import resolve_catalog_dataset_for_turn

                        payload = _json.loads(raw_body)
                        msg = str(payload.get("message") or "")
                        if "@" in msg:
                            resolved_uri, ds = await resolve_catalog_dataset_for_turn(
                                msg, payload.get("artifact_uri")
                            )
                            if ds and resolved_uri:
                                payload["artifact_uri"] = resolved_uri
                                final_body = _json.dumps(payload).encode("utf-8")
                    except Exception:
                        final_body = raw_body

                sent_once = False

                async def _replay_receive():
                    nonlocal sent_once
                    if not sent_once:
                        sent_once = True
                        return {"type": "http.request", "body": final_body, "more_body": False}
                    return await receive()

                await self.app(scope, _replay_receive, send)
                return

            await self.app(scope, receive, send)

    app.add_middleware(_AtDatasetMentionASGIMiddleware)
    install_tenancy_seam(app)
    return app


app = create_gateway_app()
