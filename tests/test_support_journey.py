"""Acceptance boundaries of the single, continuous customer conversation."""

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
