"""The last attribute has to be explicitly asked for and quoted verbatim."""

import json

import pytest

from echomind.memory.episode_subjects import linked_target
from echomind.memory.personal_recall import checked_answer

Q = "我上次说的阅读小组的例会时间是什么？"
A = "[窗口截至 2026-05-03] 我的阅读小组是白桦组。"
B = "[窗口截至 2026-06-11] 白桦组的例会时间是周五。"


def test_reader_must_quote_the_final_field_and_may_abstain():
    records = [A, B]
    target = linked_target(Q, records)
    assert target == (1, "周五")
    for n, s, status in (
        (0, "白桦组", "memory_invalid"),
        (1, "白桦组", "memory_invalid"),
        (1, "周", "memory_invalid"),
        (None, "", "memory_insufficient"),
        (1, "周五", "memory_supported"),
    ):
        reply = checked_answer(json.dumps(dict(index=n, value=s)), records, target=target)
        assert reply == ("周五" if status == "memory_supported" else "不清楚", status)


@pytest.mark.parametrize(
    "q,records",
    [
        (Q, [A]),
        (Q, [B, A]),
        (Q, [A, B.replace("白桦组", "白杨组")]),
        (Q, [A, B.replace("周五", "密码")]),
        (Q, [A, B, "[最近对话] 我换到云杉组了。"]),
        (Q, [A, B.removeprefix("[窗口截至 2026-06-11] ")]),
        (Q.replace("例会时间", "例会时间的颜色"), [A, B]),
        (Q.replace("例会时间", "成员姓名"), [A, B]),
        (Q + "请帮我设置提醒", [A, B]),
        (Q, [A, B.replace("周五", "阅读小组"), A]),
    ],
)
def test_never_presume_a_complete_path(q, records):
    assert linked_target(q, records) is None
