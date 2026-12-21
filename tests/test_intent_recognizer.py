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
async def test_dynamic_label_refinement_prefers_billing_for_shipping_refund(monkeypatch):
    recognizer = IntentRecognizer(api_key="test-key", base_url="https://example.invalid")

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
