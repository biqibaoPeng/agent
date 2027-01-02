import asyncio

import pytest

from echomind.tools.contracts import CircuitBreaker, Tool
from echomind.tools.manager import ToolManager


@pytest.mark.asyncio
async def test_tool_manager_supports_async_sync_cache_and_validation():
    manager = ToolManager(api_key="test-key", base_url="https://example.invalid")
    calls = {"count": 0}

    async def handler(params, context):
        calls["count"] += 1
        return [{"value": params["query"]}]

    manager.register(
        Tool(
            name="echo",
            description="test",
            handler=handler,
            schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            cache_ttl=60,
        )
    )

    first = await manager.call("echo", {"query": "hello"})
    second = await manager.call("echo", {"query": "hello"})
    invalid = await manager.call("echo", {})

    assert first.success and first.data == [{"value": "hello"}]
    assert second.cached
    assert calls["count"] == 1
    assert not invalid.success

    sync_manager = ToolManager(api_key="test-key", base_url="https://example.invalid")
    sync_manager.register(
        Tool(
            name="sync",
            description="test",
            handler=lambda params, context: {"ok": True},
            schema={"type": "object"},
        )
    )
    result = await sync_manager.call("sync", {})
    assert result.success and result.data == {"ok": True}


def test_circuit_breaker_allows_only_one_half_open_probe():
    breaker = CircuitBreaker(failure_threshold=1, recovery_s=0)
    assert breaker.allow()
    breaker.record_failure()
    assert breaker.state.value == "open"
    assert breaker.allow()
    assert not breaker.allow()
    breaker.record_success()
    assert breaker.allow()


async def test_cacheable_lookup_coalesces_and_cancels_only_waiter():
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def handler(params, context):
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return [{"query": params["query"]}]

    manager = ToolManager("")
    manager.register(Tool("search", "", handler, {}, cache_ttl=30))
    pending = [asyncio.create_task(manager.call("search", {"query": "退款"})) for _ in range(10)]
    await entered.wait()
    pending[-1].cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending.pop()
    release.set()
    results = await asyncio.gather(*pending)
    assert calls == 1
    assert sum(r.cached for r in results) == 8
    assert manager.get_stats()["search"]["cache_hits"] == 8
    results[0].data.clear()
    assert results[-1].data == [{"query": "退款"}]


async def test_invalidation_does_not_wait_for_old_generation():
    first = asyncio.Event()
    release = asyncio.Event()

    async def handler(params, context):
        if first.is_set():
            return "new"
        first.set()
        await release.wait()
        return "stale"

    manager = ToolManager("")
    manager.register(Tool("search", "", handler, {}, cache_ttl=30))
    pending = asyncio.create_task(manager.call("search", {}))
    await first.wait()
    manager.invalidate()
    current = await asyncio.wait_for(manager.call("search", {}), timeout=1)
    release.set()
    assert current.data == "new" and (await pending).data == "stale"
    assert (await manager.call("search", {})).data == "new"
