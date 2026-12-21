import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.intent_recognizer import IntentCategory, IntentRecognizer


@pytest.mark.asyncio
async def test_context_aware_cache_and_fused_confidence(monkeypatch):
    recognizer = IntentRecognizer(api_key="test-key", base_url="https://example.invalid")

    async def fake_llm(message, history):
        return {"intent": IntentCategory.QUERY, "confidence": 1.4, "reasoning": "test"}

    monkeypatch.setattr(recognizer, "_llm_recognize", fake_llm)

    first = await recognizer.recognize(
        "它什么时候到？", history=[{"role": "user", "content": "订单 #1"}]
    )
    same = await recognizer.recognize(
        "它什么时候到？", history=[{"role": "user", "content": "订单 #1"}]
    )
    different = await recognizer.recognize(
        "它什么时候到？", history=[{"role": "user", "content": "退款 #1"}]
    )

    assert first.intent is IntentCategory.QUERY
    assert 0.0 <= first.confidence <= 1.0
    assert same is first
    assert different is not first
    assert recognizer.cache_hits == 1
    assert recognizer.cache_misses == 2


def test_pattern_fallback_clamps_invalid_confidence():
    recognizer = IntentRecognizer(api_key="test-key", base_url="https://example.invalid")
    result = recognizer._vote(
        {"intent": IntentCategory.QUERY, "confidence": 99},
        {"intent": IntentCategory.OTHER, "confidence": 0},
        {"intent": IntentCategory.OTHER, "confidence": 0},
    )
    assert result is IntentCategory.QUERY


@pytest.mark.parametrize(
    "message,previous,expected",
    [
        ("查询工单 " + "401" + "a" * 29, "转人工", "query"),
        ("那多久能到账？", "我要退款", "billing"),
        ("那配送要多久？", "申请退款", "query"),
        ("那还要等多久", "转人工", "query"),
        ("不需要转人工，想查退款进度", "我要人工客服", "billing"),
        ("不紧急，如何修改密码", "找经理", "account"),
        ("请转接人工", "密码忘记了", "escalation"),
    ],
)
async def test_no_implicit_handoff(message, previous, expected):
    result = await IntentRecognizer("").recognize(message, [{"role": "user", "content": previous}])
    assert result.intent.value == expected


async def test_unrelated_turn_cannot_inherit_escalation():
    rec = IntentRecognizer("")
    history = [{"role": "user", "content": "紧急，请转人工"}]
    for message in (
        "谢谢",
        "不用转人工了",
        "不要转人工",
        "暂时没有别的事",
        "不想找人工",
        "不用联系人工客服",
    ):
        result = await rec.recognize(message, history)
        assert result.intent != IntentCategory.ESCALATION, message


@pytest.mark.asyncio
async def test_shipping_rule_prefers_billing_even_with_refinement_enabled(monkeypatch):
    recognizer = IntentRecognizer(
        api_key="test-key", base_url="https://example.invalid", intent_strategy="dynamic"
    )

    async def fail_if_called(*args, **kwargs):
        raise AssertionError("high-signal contrastive case should not call the provider")

    monkeypatch.setattr(recognizer, "_llm_recognize", fail_if_called)
    result = await recognizer.recognize("物流还没到，退款可以吗？")
    assert result.intent is IntentCategory.BILLING
    assert result.confidence == 0.96
    assert "contrastive" in result.reasoning


@pytest.mark.parametrize(
    "message,expected",
    [
        ("普通快递几天到", IntentCategory.QUERY),
        ("我想改收货地址", IntentCategory.REQUEST),
        ("申请退款", IntentCategory.BILLING),
        ("物流还没到，退款可以吗", IntentCategory.BILLING),
    ],
)
@pytest.mark.asyncio
async def test_refinement_is_narrow_and_preserves_unrelated_labels(message, expected):
    result = await IntentRecognizer("").recognize(message)
    assert result.intent is expected


def model_client(*answers):
    def reply(value):
        if isinstance(value, BaseException):
            return value
        raw = value if isinstance(value, str) else json.dumps(value)
        return SimpleNamespace(content=[{"type": "text", "text": raw}])

    return SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(side_effect=list(map(reply, answers))))
    )


def prompts(client):
    return [call.kwargs["messages"][0]["content"] for call in client.messages.create.call_args_list]


async def test_alias_round_trip_cache_and_stable_taxonomy():
    client = model_client(
        {"query": "delivery_status_lookup", "billing": "refund_request"},
        {
            "intent": "query_delivery_status_lookup",
            "confidence": 0.98,
            "entities": {"order_id": ["A"]},
        },
        {"query": "order_info"},
        {"intent": "query_delivery_status_lookup", "confidence": 0.98},
    )
    recognizer = IntentRecognizer("", client=client, intent_strategy="dynamic")
    history = [{"role": "user", "content": "上一轮的私密消息"}]
    message = "我的包裹现在到哪里了？"
    result = await recognizer.recognize(message, history)
    assert result.intent is IntentCategory.QUERY
    assert result.entities == {"order_id": ["A"]}
    assert not result.provider_failed
    assert await recognizer.recognize(message, history) is result
    refine, classify = prompts(client)
    assert "上一轮的私密消息" not in refine and "上一轮的私密消息" in classify
    assert "query_delivery_status_lookup" in classify
    assert recognizer.dynamic_stats["refinement_successes"] == 1

    other = await recognizer.recognize("我想查订单进度")
    assert other.provider_failed and other.intent is IntentCategory.QUERY
    assert "query_delivery_status_lookup" not in prompts(client)[-1]
    assert recognizer.cache_stats["size"] == 1


@pytest.mark.parametrize(
    "mapping",
    [
        "invalid",
        {},
        [],
        {"made_up": "new_label"},
        {"query": "billing"},
        {"query": "same", "billing": "same"},
        {"query": "invalid!"},
        {"query": 0},
        {"query": "x" * 65},
        TimeoutError(),
    ],
)
async def test_refinement_failure_retries_and_uses_original_prompt(mapping):
    answer = {"intent": "query", "confidence": 0.98}
    client = model_client(mapping, answer, {"query": "query"}, answer)
    rec = IntentRecognizer("", client=client, intent_strategy="dynamic")
    base = model_client(answer)
    message = "我想查一下订单状态"
    await IntentRecognizer("", client=base).recognize(message)
    first = await rec.recognize(message)
    assert not first.provider_failed and first.intent is IntentCategory.QUERY
    assert prompts(client)[1] == prompts(base)[0]
    assert rec.cache_stats["size"] == 0
    await rec.recognize(message)
    assert rec.dynamic_stats["refinement_fallbacks"] == 1
    assert rec.dynamic_stats["refinement_successes"] == 0
    assert rec.dynamic_stats["refinement_unchanged"] == 1
    assert rec.cache_stats["size"] == 1


async def test_retrieval_tracks_learn_and_priority_shortcuts():
    client = model_client(asyncio.CancelledError())
    rec = IntentRecognizer("", client=client, intent_strategy="dynamic", dynamic_top_k=3)
    for message in ("转人工", "查询工单进度", "紧急，请帮忙", "申请包裹退款"):
        await rec.recognize(message)
    assert not any(rec.dynamic_stats.values())
    client.messages.create.assert_not_awaited()
    text = "更新联系电话"
    assert len(await rec._retrieve_intent_examples(text)) == 3
    rec.learn(text, IntentCategory.ACCOUNT)
    assert (await rec._retrieve_intent_examples(text))[0] == (text, "account")
    with pytest.raises(asyncio.CancelledError):
        await rec.recognize(text)


async def test_demo_uses_zero_calls_and_no_unannounced_aliases():
    demo = IntentRecognizer("", intent_strategy="dynamic")
    assert (await demo.recognize("查询订单")).intent is IntentCategory.QUERY
    assert not any(demo.dynamic_stats.values())
    client = model_client({"intent": "not_billing", "confidence": 0.99})
    rec = IntentRecognizer("", client=client)
    result = await rec.recognize("查询订单")
    assert result.provider_failed and result.intent is IntentCategory.QUERY
    assert not any(rec.dynamic_stats.values())


def test_bad_strategy_is_rejected_early():
    with pytest.raises(ValueError, match="unknown intent strategy"):
        IntentRecognizer("", intent_strategy="typo")


async def test_retrieval_strategy_preserves_labels_and_uses_one_call():
    answer = {"intent": "account", "confidence": 0.97}
    client = model_client(answer, answer)
    rec = IntentRecognizer("", client=client, intent_strategy="retrieval", dynamic_top_k=3)
    message = "怎么修改绑定电话"
    await rec.recognize(message)
    rec.learn(message, IntentCategory.ACCOUNT)
    result = await rec.recognize(message)
    assert result.intent is IntentCategory.ACCOUNT and not result.provider_failed
    first, second = prompts(client)
    assert first != second
    assert second.count("→ 意图:") == 3
    assert f'消息: "{message}" → 意图: account' in second
    assert ", ".join(cat.value for cat in IntentCategory) in second
    assert rec.dynamic_stats["retrievals"] == 2
    assert rec.dynamic_stats["refinement_attempts"] == 0
    assert await rec.recognize(message) is result and client.messages.create.await_count == 2


async def test_concurrent_refinements_do_not_share_temporary_names(monkeypatch):
    """Both requests return the same short name for different business categories."""
    ready = asyncio.Event()
    prompts_seen = []

    async def retrieve(message):
        return [(message, "billing" if message == "发票抬头" else "account")]

    async def create(*, messages, **kwargs):
        prompt = messages[0]["content"]
        label = "billing" if "发票抬头" in prompt else "account"
        if "You name customer support intents" in prompt:
            reply = {label: "details"}
        else:
            prompts_seen.append(prompt)
            if len(prompts_seen) == 2:
                ready.set()
            await asyncio.wait_for(ready.wait(), timeout=2)
            reply = {"intent": f"{label}_details", "confidence": 0.99}
        return SimpleNamespace(content=[json.dumps(reply)])

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    rec = IntentRecognizer("", client=client, intent_strategy="dynamic")
    monkeypatch.setattr(rec, "_retrieve_intent_examples", retrieve)
    a, b = await asyncio.gather(rec.recognize("发票抬头"), rec.recognize("修改昵称"))
    assert (a.intent, b.intent) == (IntentCategory.BILLING, IntentCategory.ACCOUNT)
    assert not a.provider_failed and not b.provider_failed
    for prompt in prompts_seen:
        if "发票抬头" in prompt:
            assert "billing_details" in prompt and "account_details" not in prompt
        else:
            assert "account_details" in prompt and "billing_details" not in prompt
    assert rec.dynamic_stats["refinement_successes"] == 2
