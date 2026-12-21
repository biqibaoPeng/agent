"""Isolated app lifespan and storage for HTTP tests."""

import os
from contextlib import asynccontextmanager

import httpx
import pytest

import mcp.knowledge_base as knowledge
import memory.conversation_memory as memory
from core.settings import Settings

os.environ["ECHOMIND_MODE"] = "demo"


@asynccontextmanager
async def session(settings, client=None):
    from api.main import create_app

    app = create_app(settings, client=client)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
        ) as http:
            yield http, app.state.runtime


@pytest.fixture
async def demo(tmp_path):
    async with session(Settings(data_dir=tmp_path)) as resources:
        yield resources


@pytest.fixture
def local_embeddings(monkeypatch):
    # Use a real embedded Chroma collection without downloading MiniLM in pytest.
    original = knowledge.collection

    def local(client, name, _):
        return original(client, name, True)

    monkeypatch.setattr(knowledge, "collection", local)
    monkeypatch.setattr(memory, "collection", local)
