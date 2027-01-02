"""Shipping uses the existing general and billing agents with the real demo KB."""

import json
import shutil

import pytest

from echomind.config import ROOT, Settings
from echomind.support.handoff import ticket_receipt
from echomind.support.shipping import refund_during_delay
from echomind.support.tickets import TicketRegistration
from tests.session import session


def test_delay_refund_scoped_to_current_and_previous_user():
    previous = [
        {"role": "user", "content": "快递延误了"},
        {"role": "assistant", "content": "可查件"},
    ]
    assert refund_during_delay("可以先退款吗", previous)
    assert refund_during_delay("快递没到能退款吗", None)
    assert refund_during_delay("还没有收到货，能直接退款吗", None)
    assert refund_during_delay("货还没到可以申请退款吗", None)
    assert not refund_during_delay("如何查找快递", previous)
    assert not refund_during_delay("退款多久到账", [{"role": "assistant", "content": "包裹没到"}])
    assert not refund_during_delay("怎么退款", previous + [{"role": "user", "content": "会员续费"}])


def test_receipt_needs_an_id_and_only_shipping_requests_get_parcel_advice():
    with pytest.raises(ValueError):
        ticket_receipt("需要人工", "转人工", TicketRegistration("", "open", True))
    with pytest.raises(ValueError):
        ticket_receipt("需要人工", "转人工", TicketRegistration("T100", "resolved", False))
    generic = ticket_receipt("收到", "登录不了", TicketRegistration("T100", "open", True))
    assert "T100" in generic and "查询工单" in generic and "包裹" not in generic
    shipping = ticket_receipt("收到", "我的快递", TicketRegistration("T111", "in_progress", False))
    assert "待人工受理" in generic and "未重复提交" in shipping and "人工处理中" in shipping
    assert "T111" in shipping and "运单号" in shipping and "还没有接通" in shipping
    assert "查询工单 T111" in shipping.splitlines() and shipping.count("T111") == 1


@pytest.mark.parametrize(
    "question",
    [
        "未收到退货运费退款",
        "快递寄回了没收到退款",
        "我的退款怎么没到账",
        "退货邮费怎么退",
        "会员订阅能退款吗",
        "查询退款进度",
        "退款审核多久",
    ],
)
def test_refund_status_and_unrelated_bills_are_not_parcel_delays(question):
    assert not refund_during_delay(question, [{"role": "user", "content": "物流一直没到"}])


DATASET = ROOT / "fixtures" / "shipping.json"
SKILL = "物流配送支持规范"


async def ask(http, message, conv="shipping", user="alice"):
    response = await http.post("/chat", json={"message": message, "user_id": user, "conv_id": conv})
    data = response.raise_for_status().json()
    assert response.headers["X-Request-ID"] == data["request_id"]
    return data


def titles(data):
    return {s["title"] for s in data["sources"]}


async def test_shipping_skill_reload_and_scope(tmp_path):
    root = tmp_path / "skills"
    root.mkdir()
    async with session(Settings(data_dir=tmp_path, skills_dir=root)) as (http, runtime):
        assert (await http.get("/skills")).json()["count"] == 0
        target = root / "shipping_support"
        shutil.copytree(ROOT / "skills" / "shipping_support", target)
        loaded = (await http.post("/skills/reload")).raise_for_status().json()
        assert not loaded["errors"] and loaded["count"] == 1
        assert loaded["skills"][0]["name"] == SKILL
        for question in ("物流还没到", "改一下收货地址", "签收异常", "运单号在哪里"):
            assert SKILL in runtime.skills.prompt_for(question, "general")
            assert SKILL not in runtime.skills.prompt_for(question, "billing")
        assert not runtime.skills.prompt_for("怎么重置密码", "general")
        path = target / "SKILL.md"
        path.write_text(
            path.read_text(encoding="utf8").replace("enabled: true", "enabled: false"),
            encoding="utf8",
        )
        assert (await http.post("/skills/reload")).status_code == 200
        assert not runtime.skills.prompt_for("物流还没到", "general")


async def test_shipping_eval_dataset_is_read_only(demo):
    http, _ = demo
    payload = json.loads(DATASET.read_text(encoding="utf8"))
    before = (await http.get("/monitor")).json()
    result = (await http.post("/eval/run", json=payload)).raise_for_status().json()
    assert result["judge"] == "keyword"
    intent, *turns = result["results"]
    assert intent["metadata"]["correct"] == intent["metadata"]["total"] == 10, intent
    assert len(turns) == 13
    assert all(row["passed"] for row in turns), [row for row in turns if not row["passed"]]
    assert result["passed"] == result["total"] == 14
    assert result["avg_scores"] == {"expected_match": 1.0, "intent_accuracy": 1.0}
    assert (await http.get("/tickets")).json() == []
    after = (await http.get("/monitor")).json()
    for key in ("agent_stats", "tool_stats"):
        assert before[key] == after[key]


@pytest.mark.parametrize(
    "message,source,fragment",
    [
        ("普通快递几天到", "配送说明", "3-5 个工作日"),
        ("同城配送是当天送吗", "配送说明", "当日达或次日达"),
        ("节假日的配送时间是几点", "配送说明", "9:00-18:00"),
        ("偏远地区快递要多久", "配送说明", "额外 2-3 天"),
        ("加急配送费用是多少", "配送说明", "15 元"),
        ("发出以后多久能看到物流轨迹", "订单查询", "24 小时"),
        ("已经发货了多久能看到物流", "订单查询", "24 小时"),
        ("物流多久才刷新一次，卖家刚刚发的货。", "订单查询", "24 小时"),
        ("何时能查到运单信息", "订单查询", "24 小时"),
    ],
)
async def test_shipping_policy_uses_matching_source(demo, message, source, fragment):
    data = await ask(demo[0], message)
    assert data["agents"] == ["general"] and data["knowledge_used"]
    assert source in titles(data) and fragment in data["response"]
    assert "knowledge_search" in data["trace"] and not data["degraded"]
    assert not data["escalated"] and data["ticket_id"] is None


async def test_return_postage_does_not_inject_outbound_shipping_time(demo):
    for message in ("拿到的东西有瑕疵，寄回去邮费谁出", "退件快递费谁承担"):
        data = await ask(demo[0], message, conv=message[:2])
        assert "shipping_guidance" not in data["trace"]
        assert "退款政策" in titles(data) and "退货运费" in data["response"]
        assert "标准配送" not in data["response"]


async def test_tracking_never_invents_or_echoes_status(demo):
    http, _ = demo
    first = await ask(http, "查一下我的物流")
    assert "订单号" in first["response"] and "运单号" in first["response"]
    second = await ask(http, "运单号是 SF4012345678，到哪了？")
    assert second["intent"] == "query" and second["agents"] == ["general"]
    for data in (first, second):
        assert "实时" in data["response"] and not data["ticket_id"]
        assert not any(
            t in data["response"] for t in ("已查到", "已签收", "SF4012345678", "已送达")
        )
    assert "请提供" not in second["response"]


async def test_address_followup_is_scoped_to_same_user_and_conversation(demo):
    http, _ = demo
    first = await ask(http, "我想改一下收货地址")
    assert first["intent"] == "request" and "发货前" in first["response"]
    second = await ask(http, "订单已经发出了")
    assert "配送说明" in titles(second) and "人工" in second["response"]
    assert "改址" in second["response"] and "已修改" not in second["response"]
    for user, conv in [("bob", "shipping"), ("alice", "another")]:
        separate = await ask(http, "订单已经发出了", conv, user)
        assert "改址" not in separate["response"]
    switched = await ask(http, "那退款多久到账？")
    assert switched["agents"] == ["billing"] and "5-7" in switched["response"]


async def test_shipping_exception_then_explicit_handoff(demo):
    http, _ = demo
    for message in ("包裹显示已签收但我没收到", "物流超时了，我要投诉"):
        reply = await ask(http, message)
        assert reply["intent"] == "complaint"
        assert "核实" in reply["response"] and "订单号" in reply["response"]
        assert not reply["ticket_id"] and not reply["escalated"]
    assert not (await ask(http, "不用转人工，物流还没到"))["ticket_id"]
    first = await ask(http, "请转人工，包裹没到")
    again = await ask(http, "紧急，物流还没到，帮我转人工")
    assert first["ticket_id"] and first["ticket_id"] == again["ticket_id"]
    assert first["trace"] == ["intent", "create_ticket"]
    lookup = await ask(http, "查询工单 " + first["ticket_id"])
    assert "open" in lookup["response"] and not lookup["ticket_id"]
    assert lookup["trace"] == ["intent", "ticket_status"]


async def test_shipping_and_refund_split_only_for_two_distinct_needs(demo):
    http, _ = demo
    for msg in ("物流还没到，退款可以吗", "我的快递还没到，能不能退款？"):
        data = await ask(http, msg)
        assert data["intent"] == "billing" and set(data["agents"]) == {"general", "billing"}
        assert {"订单查询", "退款政策"} <= titles(data)
        assert "查件" in data["response"] and "审核" in data["response"]
        assert not data["escalated"] and not data["degraded"]
    another = await ask(http, "普通快递几天到，怎么申请退款")
    assert another["agents"] == ["billing", "general"]
    assert "3-5 个工作日" in another["response"] and "审核" in another["response"]
    for text in (
        "已经发货了还能退货吗",
        "退货快递费谁承担",
        "已签收了，还没收到退款",
        "我的包裹已经发货了，退货运费谁付",
    ):
        single = await ask(http, text)
        assert single["agents"] == ["billing"], text
        assert "shipping_guidance" not in single["trace"]
    other = await ask(http, "登录报错 401，还重复扣款")
    assert other["agents"] == ["technical", "billing"]


async def test_shipping_unknown_and_store_failure_are_distinct(demo, monkeypatch):
    http, runtime = demo
    for msg in ("提供海外配送吗", "快递支持保价吗"):
        data = await ask(http, msg)
        assert not data["sources"] and not data["degraded"]
        assert "没有匹配" in data["response"]

    async def broken(*args, **kwargs):
        raise ConnectionError("backend offline")

    monkeypatch.setattr(runtime.tools._tools["knowledge_search"], "handler", broken)
    failed = await ask(http, "标准配送多久能到")
    assert failed["degraded"] and not failed["sources"]
    assert "knowledge_unavailable" in failed["trace"]
    assert "3-5" not in failed["response"]
    assert (await ask(http, "物流紧急，请转人工"))["ticket_id"]


async def test_dispatch_is_not_an_arrival_promise_and_address_context_expires(demo):
    http, _ = demo
    for msg in ("订单什么时候发货", "我的包裹还没发货"):
        reply = await ask(http, msg)
        assert "无法确认" in reply["response"] and "3-5" not in reply["response"]
    await ask(http, "帮我改收货地址")
    reply = await ask(http, "还没发货")
    assert "发货前" in reply["response"] and "已修改" not in reply["response"]
    await ask(http, "我的订单可以退款吗")
    assert "改址" not in (await ask(http, "订单已经发出了"))["response"]


async def test_shipping_quote_is_read_from_retrieved_text(demo, monkeypatch):
    http, runtime = demo

    async def updated_policy(*args, **kwargs):
        return [
            {
                "id": "new",
                "title": "新配送规则",
                "score": 1.0,
                "chunk": 0,
                "content": "标准配送需 8 个工作日。加急配送需 4 个工作日。",
            }
        ]

    monkeypatch.setattr(runtime.tools._tools["knowledge_search"], "handler", updated_policy)
    reply = await ask(http, "标准配送要多久")
    assert "8 个工作日" in reply["response"] and "3-5" not in reply["response"]
    assert "4 个工作日" not in reply["response"] and titles(reply) == {"新配送规则"}


async def test_tracking_code_reply_is_only_used_in_the_matching_context(demo):
    http, _ = demo
    await ask(http, "查一下物流轨迹")
    code = "SF401002233"
    data = await ask(http, code)
    assert data["intent"] == "query" and data["agents"] == ["general"]
    assert "已有编号" in data["response"] and code not in data["response"]
    assert "shipping_guidance" not in (await ask(http, code, conv="other"))["trace"]
    assert "shipping_guidance" not in (await ask(http, code, user="bob"))["trace"]


# Extra conversational probes recorded after the first complete /eval/run pass.
@pytest.mark.parametrize(
    "message,intent,agents,fragment",
    [
        ("普通配送需要几天？", "query", "general", "3-5"),
        ("什么时候发货？", "query", "general", "无法确认"),
        ("下单后发货时间是多久？", "query", "general", "无法确认"),
        ("快递需要多少运费？", "query", "general", "99 元"),
        ("我的包裹现在在哪儿", "query", "general", "实时"),
        ("运单号为 40123999，现在到哪了？", "query", "general", "实时"),
        ("快递显示已签收，可我没有拿到", "complaint", "general", "代收"),
        ("显示签收了，但是我没收到包裹", "complaint", "general", "代收"),
        ("物流一直没动静怎么办", "query", "general", "查件"),
        ("快递延误了，想投诉", "complaint", "general", "查件"),
        ("收货地址填错了，可以更改吗", "request", "general", "发货前"),
        ("还没发货，能改一下地址吗", "request", "general", "发货前"),
        ("已发货后能修改收货地址吗", "request", "general", "人工"),
        ("我的快递还没到，退款要等多久", "billing", "billing,general", "查件"),
        ("办理退货运费怎么算", "billing", "billing", "质量问题"),
        ("包裹已经签收，退款多久到账", "billing", "billing", "5-7"),
        ("包裹已发货，退货快递费谁付", "billing", "billing", "质量问题"),
        ("可以寄到境外吗", "query", "general", "没有匹配"),
        ("快递能保价吗", "query", "general", "没有匹配"),
        ("快递运单查不到，登录接口报错401", "technical", "technical", "401"),
    ],
)
async def test_shipping_wording_and_boundaries(demo, message, intent, agents, fragment):
    data = await ask(demo[0], message)
    assert data["intent"] == intent
    assert data["agents"] == agents.split(",")
    assert fragment in data["response"]
    assert not data["degraded"] and not data["ticket_id"]
