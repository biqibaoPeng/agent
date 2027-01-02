"""FastAPI application factory. Build resources only within the lifespan."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.middleware import configure_http
from api.routes import chat, evaluation, health, knowledge, operations, tickets
from echomind.bootstrap import Runtime
from echomind.config import Settings


def create_app(settings: Settings | None = None, *, client=None, chroma_client=None):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        async with Runtime.open(settings, client, chroma_client=chroma_client) as runtime:
            app.state.runtime = runtime
            try:
                yield
            finally:
                app.state.runtime = None

    app = FastAPI(title="EchoMind 智能客服", version="2.1.0", lifespan=lifespan)
    app.state.settings = settings
    configure_http(app, settings)
    for module in (health, chat, tickets, knowledge, operations, evaluation):
        app.include_router(module.router)
    return app
