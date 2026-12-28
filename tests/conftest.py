"""Isolated app lifespan and storage for HTTP tests."""

import os
from contextlib import ExitStack, asynccontextmanager, contextmanager

import httpx
import pytest
from chromadb.api.shared_system_client import SharedSystemClient

import mcp.knowledge_base as knowledge
import memory.conversation_memory as memory
from core.settings import Settings

os.environ["ECHOMIND_MODE"] = "demo"


@contextmanager
def isolated_chroma_systems():
    """Release only the engines created in this test, after app lifespans exit."""
    # Chroma 0.6.3 caches one System per persistent directory. Dropping the
    # cache without stopping the System leaves SQLite and HNSW handles open.
    systems = SharedSystemClient._identifier_to_system
    existing = set(systems)
    try:
        yield
    finally:
        with ExitStack() as cleanup:
            for key in systems.keys() - existing:
                cleanup.callback(systems.pop, key)
                cleanup.callback(systems[key].stop)


@pytest.fixture(autouse=True)
def chroma_lifetime():
    with isolated_chroma_systems():
        yield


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
