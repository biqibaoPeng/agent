"""The four-turn exercise in the learning guide is also an executable API example."""


async def test_contact_guidance_confirmation_and_duplicate_in_one_session(demo):
    client, _ = demo
    ids = set()

    async def send(message):
        response = await client.post("/chat", json={"message": message, "conv_id": "lesson-01"})
        item = response.raise_for_status().json()
        assert item["conv_id"] == "lesson-01"
        assert item["request_id"] == response.headers["X-Request-ID"]
        assert item["request_id"] not in ids
        ids.add(item["request_id"])
        assert not item["degraded"]
        return item

    mixed = await send("物流还没到，退款可以吗")
    assert mixed["agents"] == ["billing", "general"]
    assert "shipping_guidance" in mixed["trace"]
    assert "knowledge_search" in mixed["trace"]
    assert mixed["ticket_id"] is None

    inquiry = await send("怎么联系人工客服")
    assert "handoff_guidance" in inquiry["trace"]
    assert inquiry["intent"] == "query" and not inquiry["escalated"]
    assert inquiry["ticket_id"] is None

    first = await send("请转人工处理")
    second = await send("请转人工处理")
    assert first["ticket_id"] and second["ticket_id"] == first["ticket_id"]
    for request in (first, second):
        assert request["escalated"]
        assert "create_ticket" in request["trace"]
        assert "knowledge_search" not in request["trace"]
    ticket = (await client.get("/tickets/" + first["ticket_id"])).raise_for_status().json()
    assert ticket["status"] == "open"
    assert len(ticket["events"]) == 1
