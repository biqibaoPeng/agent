import asyncio

import fakeredis
from fakeredis.aioredis import FakeRedis

from memory.conversation_memory import MsgRole


async def test_redis_recovery_and_order(demo):
    _, runtime = demo
    mem = runtime.memory
    server = fakeredis.FakeServer()
    mem._redis = FakeRedis(server=server, decode_responses=True)
    await mem.add_message("u", "c", MsgRole.USER, "start")
    server.connected = False
    await mem.add_turn("u", "c", "offline", "cached")
    assert mem.degraded
    assert [m.content for m in await mem._get_working_memory("u", "c")] == [
        "start",
        "offline",
        "cached",
    ]
    server.connected = True
    await mem.add_turn("u", "c", "online", "restored")
    assert not mem.degraded
    mem._local_working.clear()
    assert [m.content for m in await mem._get_working_memory("u", "c")] == [
        "start",
        "offline",
        "cached",
        "online",
        "restored",
    ]
    assert not await mem._get_working_memory("u2", "c")


async def test_compression_keeps_order_and_isolates_history(demo):
    _, runtime = demo
    mem = runtime.memory
    mem._redis = FakeRedis(decode_responses=True)
    for i in range(8):
        await mem.add_turn("u", "c", f"退款{i}", f"answer{i}")
    context = await mem.get_context("u", "c", "退款")
    assert [m.content for m in context.recent_messages] == [
        "退款5",
        "answer5",
        "退款6",
        "answer6",
        "退款7",
        "answer7",
    ]
    assert "退款0" in context.summary and "退款5" not in context.summary
    assert (await mem.get_context("u", "other", "退款")).relevant_history
    assert not (await mem.get_context("other", "c", "退款")).relevant_history
    key = mem._wm_key("u", "c")
    assert (
        0 < await mem._redis.ttl(key) <= 86400
        and 0 < await mem._redis.ttl(key + ":summary") <= 86400
    )
    await mem._redis.lpush(key, "invalid JSON")
    assert len(await mem._get_working_memory("u", "c")) == 6


async def test_serialized_turns_same_conversation(demo, monkeypatch):
    http, runtime = demo
    service = runtime.chat
    prior = service.pipeline.run
    events = []

    async def record(req):
        events.append((req.message, len(req.history)))
        await asyncio.sleep(0.02)
        return await prior(req)

    monkeypatch.setattr(service.pipeline, "run", record)
    requests = [
        http.post("/chat", json={"message": f"退款{i}", "conv_id": "same", "user_id": "alice"})
        for i in range(4)
    ]
    replies = await asyncio.gather(*requests)
    assert all(r.status_code == 200 for r in replies)
    assert [size for _, size in events] == [0, 2, 4, 6]
    history = await runtime.memory._get_working_memory("alice", "same")
    assert [m.content for m in history[::2]] == [text for text, _ in events]
    assert [m.role.value for m in history] == ["user", "assistant"] * 4


async def test_local_bounds_and_guest_isolation(demo):
    http, runtime = demo
    mem = runtime.memory
    mem.LOCAL_LIMIT = 3
    for i in range(5):
        await mem.add_turn(str(i), "c", "hi", "hey")
    assert len(mem._local_working) == 3
    assert not await mem._get_working_memory("0", "c")
    a, b = [
        (await http.post("/chat", json={"message": "你好"})).json()["conv_id"] for _ in range(2)
    ]
    assert a != b
    assert not await mem._get_working_memory("guest:" + a, b)
    assert len(await mem._get_working_memory("guest:" + a, a)) == 2


async def test_cold_redis_failure_does_not_replace_remote_history(demo):
    http, runtime = demo
    mem = runtime.memory
    server = fakeredis.FakeServer()
    mem._redis = FakeRedis(server=server, decode_responses=True)
    await mem.add_turn("alice", "cold", "old", "old response")
    mem._local_working.clear()  # newly started worker
    server.connected = False
    body = {"user_id": "alice", "conv_id": "cold", "message": "申请退款"}
    cached = (await http.post("/chat", json=body)).json()
    assert cached["degraded"]
    server.connected = True
    result = (await http.post("/chat", json={**body, "message": "那多久能到账"})).json()
    assert not result["degraded"] and result["agent_type"] == "billing"
    mem._local_working.clear()
    turns = await mem._get_working_memory("alice", "cold")
    assert [msg.content for msg in turns[::2]] == ["old", "申请退款", "那多久能到账"]


async def test_redis_pending_write_is_not_duplicated_after_ack_loss(demo):
    _, runtime = demo
    mem = runtime.memory
    server = fakeredis.FakeServer()
    mem._redis = FakeRedis(server=server, decode_responses=True)
    server.connected = False
    await mem.add_turn("alice", "ambiguous", "问", "答")
    key = mem._wm_key("alice", "ambiguous")
    pending = mem._local(key).pending
    server.connected = True
    await mem._redis.lpush(key, *(mem._encode(m) for m in pending))
    await mem.add_turn("alice", "ambiguous", "再问", "再答")
    mem._local_working.clear()
    assert [m.content for m in await mem._get_working_memory("alice", "ambiguous")] == [
        "问",
        "答",
        "再问",
        "再答",
    ]
