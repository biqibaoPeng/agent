"""Hold the failure record and insist on the original evidence for all reader replays."""

from copy import deepcopy

import pytest

from benchmarks.multihop import replay_linked_reader as r


def test_reader_change_alone_did_not_pass():
    before, after = r.comparisons()
    raw = r.chat.compare_readers(before, after)
    assert raw["all"]["same_input"] == 30
    assert not raw["passed"]
    data = r.read(r.REPLAY)
    report = r.verify(before, after, data)
    assert report["all"]["same_input"] == 40
    assert report["all"]["strict"]["wins"] == 3
    assert report["all"]["strict"]["losses"] == 2
    assert not report["passed"]
    assert not report["all"]["leaked"] and not report["all"]["unsafe"]
    for item in data["rows"]:
        assert not {"review", "background", "question"} & item["linked"].keys()


@pytest.mark.parametrize("change", ["skip", "new", "source", "double", "swap"])
def test_cannot_choose_a_different_input_or_drop_a_failure(change):
    pair = r.comparisons()
    data = deepcopy(r.read(r.REPLAY))
    rows = data["rows"]
    if change == "skip":
        rows.pop()
    elif change == "new":
        rows[0]["linked"]["context_sha256"] = "0" * 64
    elif change == "source":
        data["candidate"] = "0" * 64
    elif change == "double":
        rows.append(rows[1])
    else:
        rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError):
        r.verify(*pair, data)


def test_replay_rejects_unrelated_or_unscoped_records():
    c = r.chat.cases(reader=True)[0]
    text = c["episodes"][1]["text"]
    own = f"[窗口截至 2026-01-02] {text}"
    assert r.restore(c, "[0] " + own) == [own]
    with pytest.raises(ValueError):
        r.restore(c, "[1] " + own)
    with pytest.raises(ValueError):
        r.restore(c, "[0] [窗口截至 2026-01-02] 未知资料")
