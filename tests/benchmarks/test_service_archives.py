"""Check paired result archives using the actual offline entry points."""

import json

import pytest

from benchmarks.multihop import benchmark_linked_recall as chat
from benchmarks.retrieval import check_minilm_batches as mini
from benchmarks.service import verify_service_journeys as runs


def journeys():
    return tuple(runs.read(runs.ARCHIVE / name) for name in (runs.SHIPPING, runs.MIXED))


def test_two_different_dialog_sets_and_journey():
    data, journey = journeys()
    totals = runs.verify(data, journey)
    assert (totals["chat_keywords"], totals["judged_turns"], totals["intents"]) == (11, 13, 10)
    assert totals["requests"] == 110
    assert totals["mixed"]["turns"] == 14 and totals["mixed"]["requests"] == 30
    assert not totals["mixed"]["failures"]
    assert any(t["chat_sha"] != t["evaluation"]["answer_sha"] for t in data["rows"])


@pytest.mark.parametrize(
    "what", ["rubric", "calls", "source", "keyword", "answer", "intent", "ticket", "order"]
)
def test_cannot_silently_change_shipping_answers_or_scores(what):
    data, journey = journeys()
    turn = data["rows"][0]
    if what == "rubric":
        turn["evaluation"]["scores"]["overall"] = 0
    elif what == "calls":
        data["overview"]["completed"] -= 1
    elif what == "source":
        journey["code"] = "0" * 64
    elif what == "keyword":
        turn["matched"] = not turn["matched"]
    elif what == "answer":
        turn["response"] = "not for publication"
    elif what == "intent":
        data["intents"][0]["predicted"] = "unrecognized"
    elif what == "ticket":
        journey["ticket"]["other"] = 200
    else:
        data["rows"].reverse()
    with pytest.raises(ValueError):
        runs.verify(data, journey)


@pytest.mark.parametrize("name", ["linked_chat", "linked_chat_confirm"])
def test_linked_service_baselines(name):
    data = json.loads(chat.ARCHIVE.with_name(name + ".json").read_bytes())
    result = chat.verify(data)
    assert result["passed"] and result["all"]["strict"]["wins"] == 9
    assert result["all"]["strict"]["losses"] == 0
    assert result["chains"]["complete"]["linked"] == 12
    for arm in chat.ARMS:
        assert result["all"]["tokens"][arm]["completed"] == 50
    data["rows"][0]["linked"]["answer_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Unverified answer"):
        chat.verify(data)


def test_measurement_does_not_hide_one_different_embedding():
    data = json.loads(mini.ARCHIVE.read_bytes())
    result = mini.summary(data)
    assert result["n"] == 4081 and result["batches"] == 132
    data["splits"]["boundaries"]["identical"] -= 1
    with pytest.raises(ValueError, match="Embedding drift"):
        mini.summary(data)
