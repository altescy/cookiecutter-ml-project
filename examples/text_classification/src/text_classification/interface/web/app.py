from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ...bootstrap.factory import build_container
from ...bootstrap.settings import AppSettings
from .routes import health, prediction


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.container = build_container(AppSettings())
    try:
        yield
    finally:
        del app.state.container


def create_app() -> FastAPI:
    app = FastAPI(lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(prediction.router)
    return app
