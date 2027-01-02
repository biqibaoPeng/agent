"""Time selection, evidence boundaries and authenticated read-only memory queries."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from echomind.config import Settings
from echomind.intent.models import IntentCategory, IntentResult, UrgencyLevel
from echomind.memory import personal_recall as recall
from echomind.memory.episode_ranking import Episode, explicit_day, select
from echomind.memory.models import MemoryContext, Message, MsgRole
from tests.provider import OTHER, OWNER, live_settings, token
from tests.session import session


def test_latest_fields_do_not_replace_unrelated_preferences_or_erase_history():
    episodes = [
        Episode("我的界面主题是浅色。", 4, "2026-03-10"),
        Episode("我的报告主题是环境。", 9, "2026-05-01"),
        Episode("我的界面主题改为深色。", 7, "2026-04-02"),
        Episode("我的鼠标是黑色。", 2, "2026-01-30"),
    ]
    assert select("我现在的界面主题是什么", episodes) == [2, 1, 3]
    assert select("我在2026年3月10日的界面主题是什么？", episodes) == [0]
    assert select("我最初用什么界面主题", episodes) == [0, 1, 2]
    assert select("我现在的界面主题是什么", [Episode(e.text) for e in episodes]) == [0, 1, 2]
    assert select(
        "Who is the author of the newsletter?",
        [
            Episode("The author of the newsletter is Sue.", 9),
            Episode("The editor of the newsletter is Mary.", 10),
            Episode("The author of the newsletter is Bob.", 11),
        ],
    ) == [2, 1]


@pytest.mark.parametrize(
    ("query", "day"),
    [
        ("2026年8月2日", "2026-08-02"),
        ("2026.8.02", "2026-08-02"),
        ("2026-02-29", ""),
        ("before 2026-03-10", ""),
        ("2026-03-10之前", ""),
        ("2026年3月10日和2026-03-11", ""),
    ],
)
def test_single_observation_day_only(query, day):
    assert explicit_day(query) == day


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"window_day": "2026-02-30", "window_us": 1},
        {"window_day": "2026-02-01", "window_us": True},
    ],
)
def test_old_or_invalid_metadata_is_not_assigned_a_new_date(extra):
    episode = Episode.from_record("old", extra)
    assert episode.display() == "old"
    assert episode.order == 0


async def test_episode_owner_is_rechecked_even_if_store_returns_a_foreign_row(demo, monkeypatch):
    _, rt = demo
    mem = rt.memory
    query = Mock(
        return_value={
            "documents": [["mine", "foreign", "unowned"]],
            "metadatas": [[{"user_id": "me"}, {"user_id": "someone"}, {}]],
        }
    )
    monkeypatch.setattr(mem._episodic, "query", query)
    for mode in ("semantic", "temporal"):
        mem.memory_retrieval = mode
        assert await mem._search_episodic("me", "old") == ["mine"]
        assert query.call_args.kwargs["where"] == {"user_id": "me"}
    query.side_effect = RuntimeError()
    assert await mem._search_episodic("me", "old") == []


@pytest.mark.parametrize(
    "message",
    [
        "我上次说的退款资格是什么？",
        "还记得我的收货地址吗？",
        "我的账户登录规则是什么？",
        "帮我查询工单进度",
        "我之前用哪个验证码？",
        "上次告诉你的银行卡号是多少？",
        "之前我怎么取消订单？",
        "What was my previous password?",
        "What is the shipping policy?",
        "我还记得上次的颜色。帮我把订单改成蓝色",
        "我最近在看这部剧。",
        "我之前用什么邮箱？",
        "我上次说的支付金额是多少？",
    ],
)
def test_operational_and_sensitive_questions_are_not_personal_evidence_queries(message):
    assert not recall.eligible(message)


def test_record_filter_does_not_drop_window_date_or_include_assistant_and_profile():
    ctx = MemoryContext(
        [
            Message(MsgRole.ASSISTANT, "assistant-only"),
            Message(MsgRole.USER, "我选苹果绿。"),
            Message(MsgRole.USER, "验证码为123123"),
        ],
        [
            "[窗口截至 2026-05-02] user: 旧的主题是墨绿。\nassistant: 换为天蓝。\n系统建议蓝色。",
            "user: 电话号是１３８００００００００",
            "客户订单已发货",
        ],
        {"preferences": ["old"]},
        "assistant: guessed",
    )
    items = recall.records(ctx)
    assert items == ["[窗口截至 2026-05-02] 旧的主题是墨绿。", "[最近对话] 我选苹果绿。"]
    assert recall.checked_answer('{"index":1,"value":"苹果绿"}', items) == (
        "苹果绿",
        "memory_supported",
    )
    assert recall.checked_answer('{"index":null,"value":""}', items) == (
        "不清楚",
        "memory_insufficient",
    )


@pytest.mark.parametrize(
    "raw",
    [
        "{}",
        "not json",
        '{"index":0,"value":"红色"}',
        '{"index":-1,"value":"墨绿"}',
        '{"index":true,"value":"墨绿"}',
        '{"index":0,"value":"墨绿","action":"write"}',
        '{"index":0,"value":"2026-05-02"}',
        '{"index":0,"value":"我的订单"}',
        '{"index":1,"value":"墨绿"}',
        '{"index":null,"value":"墨绿"}',
    ],
)
def test_unquoted_or_untrusted_output_is_never_emitted(raw):
    assert recall.checked_answer(raw, ["[窗口截至 2026-05-02] 我的订单使用墨绿"]) == (
        "不清楚",
        "memory_invalid",
    )


async def test_http_recall_uses_only_authenticated_history_no_side_effects(
    tmp_path, local_embeddings, monkeypatch
):
    settings = live_settings(tmp_path)
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock()))
    async with session(settings, client=client) as (http, rt):
        mem = rt.memory
        await mem.add_turn("alice", "thread", "我的方案名称是琥珀。", "assistant-only")
        await mem.add_turn("bob", "thread", "我的方案名称是松石。", "unused")
        intent = IntentResult(IntentCategory.QUERY, 0.99, UrgencyLevel.LOW, {}, "test", 0.1)
        monkeypatch.setattr(
            rt.chat.pipeline.orch.recognizer, "recognize", AsyncMock(return_value=intent)
        )
        messages = client.messages.create
        messages.return_value = SimpleNamespace(content=['{"index":0,"value":"琥珀"}'])
        ask = {"message": "还记得我刚才说的方案名称是什么吗？", "conv_id": "thread"}
        data = (await http.post("/chat", headers=token(OWNER), json=ask)).json()
        assert data["response"] == "琥珀" and not data["degraded"]
        assert data["trace"] == ["intent", "memory_recall", "memory_supported"]
        assert not data["ticket_id"] and not data["knowledge_used"] and not data["sources"]
        sent = json.dumps(messages.call_args.kwargs, ensure_ascii=False)
        assert "琥珀" in sent and "松石" not in sent and "assistant-only" not in sent
        assert "tools" not in messages.call_args.kwargs and messages.await_count == 1
        foreign = (await http.post("/chat", headers=token(OTHER), json=ask)).json()
        assert foreign["response"] == "不清楚" and foreign["degraded"]
        assert "琥珀" not in json.dumps(messages.call_args.kwargs, ensure_ascii=False)
        assert (
            await http.post("/chat", headers=token(OTHER), json={**ask, "user_id": "alice"})
        ).status_code == 403
        messages.side_effect = RuntimeError("upstream")
        failed = (await http.post("/chat", headers=token(OWNER), json=ask)).json()
        assert failed["degraded"] and not failed["escalated"] and not failed["ticket_id"]
        with rt.tickets.connection() as db:
            assert db.execute("select count(*) from ticket").fetchone()[0] == 0


def test_strategy_rollback(monkeypatch):
    monkeypatch.setenv("ECHOMIND_MODE", "demo")
    monkeypatch.setenv("ECHOMIND_MEMORY_RETRIEVAL", "semantic")
    assert Settings.from_env().memory_retrieval == "semantic"
    with pytest.raises(ValidationError):
        Settings(memory_retrieval="invalid")


def test_bulleted_legacy_summary_keeps_only_complete_public_statements():
    rows = [
        "[窗口截至 2026-04-05，日内序号1] - 用户偏好的主题是**白色**。\n- 对话中未出现密码等敏感信息。",
        "[窗口截至 2026-04-05，日内序号2] - 你喜欢的颜色是浅绿。\n- 邮箱 alice@example.invalid\n- 随后助手建议蓝色。",
        "- 另一行内容。\n- 验证码为六位数字\n- 123456",
    ]
    actual = recall.records(MemoryContext([], rows, {}, ""))
    assert actual == [
        "[窗口截至 2026-04-05，日内序号1] 用户偏好的主题是**白色**。",
        "[窗口截至 2026-04-05，日内序号2] 你喜欢的颜色是浅绿。",
    ]
    assert recall.checked_answer('{"index":1,"value":"浅绿"}', actual) == (
        "浅绿",
        "memory_supported",
    )
    for value in ("序号2", "2026-04-05", "浅蓝"):
        assert (
            recall.checked_answer(json.dumps({"index": 1, "value": value}), actual)[1]
            == "memory_invalid"
        )


@pytest.mark.parametrize(
    "summary",
    [
        "密码如下\n蓝鲸",
        "- 用户喜欢的主题是黑色，密码是另一项。\n- 蓝鲸",
        "* 用户的邮箱是正文里给出的。\n* 临时字符串",
        "- 密码在下一行\n- 123456",
        "用户的手机号是\n- 1234567",
        "assistant: 你的背景是红色。\nuser: 验证码是123",
        "- 用户说我的订单地址是春天。\n* 123456",
    ],
)
def test_multiline_sensitive_fragments_are_not_standalone_facts(summary):
    assert recall.records(MemoryContext([], [summary], {}, "")) == []


def test_same_day_order_is_relative_keeps_semantic_positions_and_never_invents_time():
    from echomind.memory.manager import MemoryManager

    day = "2026-06-11"
    episodes = [Episode("新", 500000000, day), Episode("无时间"), Episode("旧", 100000000, day)]
    assert MemoryManager._display_windows(episodes) == [
        "[窗口截至 2026-06-11，日内序号2] 新",
        "无时间",
        "[窗口截至 2026-06-11，日内序号1] 旧",
    ]
    assert MemoryManager._display_windows([episodes[0], episodes[0]]) == [episodes[0].display()] * 2


@pytest.mark.parametrize(
    "lead", ["- 用户：", "- 客户: ", "* **用户**：", "• 用户：", "1. 用户：", "用户：", "user: "]
)
def test_speaker_labels_cannot_merge_independent_latest_fields(lead):
    facts = [
        Episode(lead + "常用笔记主题颜色是银杏黄。", 1, "2026-11-12"),
        Episode(lead + "常用笔记主题颜色是湖水蓝。", 2, "2026-11-12"),
        Episode(lead + "书签图案是风帆。", 3, "2026-11-12"),
    ]
    assert select("我目前常用的笔记主题颜色是什么？", facts) == [1, 2]
    assert select("我的最新书签图案是什么？", facts) == [2, 1]
    assert select("我最开始的笔记主题颜色是什么？", facts) == [0, 1, 2]


def test_ambiguous_nested_labels_do_not_claim_an_attribute():
    facts = [Episode("- 资料：用户的背景色是白色。", 1), Episode("- 资料：用户的书签是花朵。", 2)]
    assert select("我目前的背景色是什么？", facts) == [0, 1]


def test_current_word_without_a_revision_does_not_promote_incidental_overlap():
    episodes = [
        Episode("I spent the day choosing a waterproof bag. A friend recommended canvas.", 1),
        Episode("I am interested in going hiking and visiting friends.", 2),
        Episode("The weather in my city is warm.", 3),
        Episode("My current reading list is short.", 4),
    ]
    assert select("What bag am I currently taking to my reading group?", episodes) == [0, 1, 2]
    # Once there is a revision, the latest observation can replace an older value.
    revisions = [
        Episode("我的桌面主题是山谷。", 100),
        Episode("我的书签颜色是靛蓝。", 110),
        Episode("我的桌面主题是海滩。", 130),
    ]
    assert select("我目前的桌面主题是哪个？", revisions) == [2, 1]
