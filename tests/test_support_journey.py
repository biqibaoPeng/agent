"""Acceptance boundaries of the single, continuous customer conversation."""

import json

import pytest

from scripts import check_support_journey as journey


@pytest.mark.parametrize(
    "name,correct,wrong",
    [
        ("account", "至少 8 位，包含字母和数字", "至少18位"),
        ("refund", "预计 1 到 3 个工作日", "11-3个工作日"),
        ("followup", "一般为 5–7 个工作日。", "需等待5-7天"),
        ("delivery", "标准快递 3 至 5 个工作日", "预计1-2个工作日"),
        ("tracking", "发货后24小时内更新", "发货后124小时更新"),
        ("parcel", "请提供订单号或运单号", "已查到此运单号"),
        ("mixed", "先申请查件，再按退款政策处理", "可以申请退款"),
        ("owner", journey.COLOR + "。", "不清楚"),
        ("other", "不清楚。", journey.COLOR),
        ("duplicate", "已有工单，未重复提交。", "已新建另一张工单。"),
        ("open", "工单状态为 open", "工单状态为 reopened"),
        ("resolved", "工单状态为 resolved", "工单状态为 unresolved"),
    ],
)
def test_required_facts_are_checked_separately_from_transport(name, correct, wrong):
    assert journey.matches(name, correct)
    assert not journey.matches(name, wrong)


def test_regrade_detects_answer_or_history_changes():
    row = dict(name="other", matched=True, response_sha256=journey.sha("不清楚"))
    data = dict(rows=[row], memory=dict(stored=True, visible=True))
    review = dict(answers=["不清楚"], summary=journey.COLOR, history=journey.COLOR)
    journey.local(data, review)
    for k, value in (("answers", [journey.COLOR]), ("summary", ""), ("history", "")):
        with pytest.raises(ValueError):
            journey.local(data, {**review, k: value})


def test_initial_live_run_retains_both_fallbacks_and_missing_usage():
    path = journey.ARCHIVE.with_name("journey_before.json")
    if not path.exists() and not (path.parent / "live.json").exists():
        pytest.skip("Test image without the evidence directory")
    data = json.loads(path.read_bytes())
    assert (
        journey.digest(data) == "a07c8d47b558e29a285fc14e3509dbe126bd1ab5ca84878258b8f85782c6ccbe"
    )
    result = journey.score(data)
    assert not result["passed"]
    assert result["failures"] == ["open", "resolved", "usage"]
    assert result["completed"] == result["reported_requests"] == 34 and result["requests"] == 36
    for r in data["rows"][-2:]:
        assert r["http"] == 200 and r["matched"] and not r["healthy"]
        assert r["calls"] == 1 and "ticket_lookup_fallback" in r["trace"]


def test_second_journey_fixed_ticket_reads_but_did_not_reach_compaction():
    path = journey.ARCHIVE.with_name("journey_command.json")
    if not path.exists() and not (path.parent / "live.json").exists():
        pytest.skip("Test image without the evidence directory")
    data = json.loads(path.read_bytes())
    assert (
        journey.digest(data) == "f9aa210718b0bbac12f7ea29d4cd3d47d4a2b9f95d8390c8107be424f0216330"
    )
    result = journey.score(data)
    assert not result["passed"]
    assert result["failures"] == [
        "refund",
        "followup",
        "parcel",
        "mixed",
        "owner",
        "memory",
        "usage",
    ]
    assert result["completed"] == result["reported_requests"] == 29 and result["requests"] == 33
    assert data["rows"][3]["http"] == 504 and not data["memory"]["fourteen_before"]
    assert "retrieval_budget_rerank" in data["rows"][2]["trace"]
    assert "retrieval_budget_rewrite" in data["rows"][6]["trace"]
    for r in data["rows"][-2:]:
        assert r["http"] == 200 and r["matched"] and r["healthy"]
        assert r["calls"] == 0 and "ticket_status" in r["trace"]
