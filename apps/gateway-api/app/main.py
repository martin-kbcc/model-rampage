from __future__ import annotations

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
    return app


app = create_gateway_app()
