"""Fixtures shared by the complete test suite."""

import os

import pytest

import echomind.memory.manager as memory
import echomind.retrieval.knowledge_base as knowledge
from echomind.config import Settings
from tests.session import isolated_chroma_systems, session

os.environ["ECHOMIND_MODE"] = "demo"


@pytest.fixture(autouse=True)
def chroma_lifetime():
    with isolated_chroma_systems():
        yield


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
