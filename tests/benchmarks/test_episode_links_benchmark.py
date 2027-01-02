import json

import pytest

from benchmarks.multihop import episode_links_benchmark as links


def data():
    return json.loads(links.ARCHIVE.read_bytes())


def test_separate_transfer_and_deduplicated_reading_subset():
    report = data()
    scores = links.verify(report)
    assert scores["passed"]
    assert scores["lme"]["n"] == 419 and scores["lme"]["changed"] == 0
    assert scores["sh_transfer"]["any3"]["losses"] == 0
    assert scores["mh_transfer"]["n"] == 300
    assert [scores["mh_transfer"]["any3"][a] for a in links.ARMS] == [19, 40, 140]
    assert scores["mh_transfer"]["any3"]["losses"] == 2
    assert scores["mh_transfer"]["capped"] == 70
    assert scores["mh_unique"]["n"] == 274
    rows = links.joined(report)
    sampled = links.samples(rows)
    transfer = {r["question_sha256"] for r in sampled[:75]}
    assert len(transfer) == 75 and not transfer.intersection(
        r["question_sha256"] for r in rows[500:700]
    )
    for length in links.LENGTHS[1:]:
        assert len(links.subset(sampled, "mh", length)) == 20
        assert len(links.subset(sampled, "sh", length)) == 5
    assert all("6k-" in r["key"] for r in sampled[75:])


@pytest.mark.parametrize(
    "change", ["answer", "source", "missing", "caps", "repeated", "fields", "budget"]
)
def test_out_of_budget_or_inconsistent_links_are_not_accepted(change):
    report = data()
    first = report["rows"][0]
    if change == "answer":
        first["hits"] = []
    if change == "source":
        report["links"] = "new-rank"
    if change == "missing":
        report["rows"].pop()
    if change == "caps":
        first["lookups"] = [9999]
    if change == "repeated":
        first["pool_only"] = [0, 0]
    if change == "fields":
        first["question"] = "unexpected"
    if change == "budget":
        first["linked"] = [0, 1, 2, 3]
    with pytest.raises(ValueError):
        links.verify(report)
