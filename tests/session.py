"""Run HTTP tests with isolated application lifetimes and Chroma systems."""

from contextlib import ExitStack, asynccontextmanager, contextmanager

import httpx
from chromadb.api.shared_system_client import SharedSystemClient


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


@asynccontextmanager
async def session(settings, client=None):
    from api.factory import create_app

    app = create_app(settings, client=client)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
        ) as http:
            yield http, app.state.runtime
