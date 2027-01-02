"""Architecture checks run on source, including imports in infrequently used branches."""

import ast
import json
from graphlib import TopologicalSorter
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from api.factory import create_app
from echomind import bootstrap
from echomind.config import Settings

ROOT = Path(__file__).resolve().parents[2]


def modules():
    for package in ("api", "echomind"):
        for path in (ROOT / package).rglob("*.py"):
            name = ".".join(path.relative_to(ROOT).with_suffix("").parts)
            yield name.removesuffix(".__init__"), path


def imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert not node.level, f"Use an explicit package import in {path}:{node.lineno}"
            yield node.module
            for alias in node.names:
                yield f"{node.module}.{alias.name}"


def test_runtime_is_acyclic_and_does_not_require_developer_code():
    files = dict(modules())
    graph = {}
    packages = {}
    for name, path in files.items():
        dependencies = set(imports(path))
        roots = {dep.split(".")[0] for dep in dependencies}
        assert not roots.intersection({"benchmarks", "tests", "scripts", "third_party"}), name
        if name.startswith("echomind."):
            assert "api" not in roots, name
        if name.startswith("api.routes."):
            assert "echomind.bootstrap" not in dependencies, name
        graph[name] = dependencies.intersection(files)
        group = name.split(".")[1] if name.startswith("echomind.") else name
        if name.startswith("echomind."):
            packages.setdefault(group, set()).update(
                dep.split(".")[1]
                for dep in graph[name]
                if dep.startswith("echomind.") and dep.split(".")[1] != group
            )
    # Acyclic Python imports can still hide a dependency cycle between two subsystems.
    assert set(TopologicalSorter(graph).static_order()) == files.keys()
    assert set(TopologicalSorter(packages).static_order()) == packages.keys()


def test_http_contract_matches_the_pre_migration_service():
    expected = json.loads(Path(__file__).with_name("openapi.json").read_bytes())
    app = create_app(Settings())
    assert app.openapi() == expected
    assert not hasattr(app.state, "runtime")


async def test_evaluation_uses_the_same_policy_with_separate_state(demo):
    _, runtime = demo
    chat = runtime.chat.pipeline
    first, second = (runtime.evaluator()._orchestrator for _ in range(2))
    for pipeline in (first, second):
        assert type(pipeline) is type(chat)
        assert pipeline.adaptive_retrieval == chat.adaptive_retrieval
        assert pipeline.guard_answer_failure == chat.guard_answer_failure
        assert pipeline.shipping_workflow is None
    for field in ("orch", "tools"):
        assert len({id(getattr(p, field)) for p in (first, second, chat)}) == 3
    assert len({id(p.orch.recognizer) for p in (first, second, chat)}) == 3


async def test_partial_startup_unwinds_resources_in_reverse_order(tmp_path, monkeypatch):
    closed = []
    original_knowledge = bootstrap.open_knowledge
    original_memory = bootstrap.MemoryManager.close

    async def tracked_knowledge(*args, **kwargs):
        kb = await original_knowledge(*args, **kwargs)
        original = kb.close

        def close():
            closed.append("knowledge")
            original()

        kb.close = close
        return kb

    async def tracked_memory(memory):
        closed.append("memory")
        await original_memory(memory)

    def unavailable(*args):
        raise OSError("no ticket store")

    monkeypatch.setattr(bootstrap, "open_knowledge", tracked_knowledge)
    monkeypatch.setattr(bootstrap.MemoryManager, "close", tracked_memory)
    monkeypatch.setattr(bootstrap, "TicketStore", unavailable)
    injected = AsyncMock()
    app = create_app(Settings(data_dir=tmp_path), client=injected)
    with pytest.raises(OSError, match="no ticket store"):
        async with app.router.lifespan_context(app):
            pytest.fail("an incomplete runtime must never accept traffic")
    assert closed == ["memory", "knowledge"]
    assert not hasattr(app.state, "runtime")
    injected.close.assert_not_called()
