"""Audit tests operate on archived, redacted synthetic cases. Never contact a provider."""

import json
from copy import deepcopy

import pytest

from benchmarks.memory import verify_memory_reliability as audit
from benchmarks.multihop import benchmark_linked_recall as bench


def test_two_distinct_suites_and_the_original_misses():
    result = audit.summary()
    pair = result["linked_paired"]
    assert pair["strict"]["n"] == 50 and pair["strict"]["before"] == 34
    assert pair["causes"] == {"abstained": 1, "incomplete": 2, "invalid": 13}
    assert len(pair["fixed"]) + len(pair["remaining"]) == 16
    assert pair["strict"]["after"] == 34 + len(pair["fixed"]) - len(pair["regressions"])
    assert result["historical_70_paired"]["strict"]["n"] == 70
    assert result["before"]["no_call"] == result["after"]["no_call"] == 8
    assert result["full_70"]["no_call"] == 16
    assert result["paired_arms"]["final"]["calendar"]["n"] == 20
    assert result["paired_arms"]["final"]["original"]["linked"] == result["after"]["strict"]
    assert result["original_gates"] == {
        "before": False,
        "reader": False,
        "reader_full": False,
        "values": False,
        "final": True,
    }
    assert pair["same_context"] == 50
    assert (pair["strict"]["wins"], pair["strict"]["losses"]) == (16, 0)
    assert result["full_70"]["strict"] == 70


def test_graph_recovery_counts_repeated_questions_separately():
    result = audit.graph_recovery()
    assert result["questions_per_build"] == 24 and result["builds"] == 6
    assert (result["before"], result["after"], result["before_empty"]) == (130, 144, 14)


def test_malformed_superset_cannot_be_used_for_the_original_cases():
    before = audit.load("reliability_before")
    extended = audit.load("linked_service")
    extended["rows"][40] = extended["rows"][20]
    with pytest.raises(ValueError, match="Missing original rows"):
        audit.compare(before, extended, original=True)


def test_changed_receipt_id_and_mixed_run_are_rejected(tmp_path):
    data = audit.load("reliability_before")
    row = data["rows"][0]["temporal"]
    path = tmp_path / "00-temporal.json"
    path.write_text(json.dumps([["0" * 64, 0, "linked"], row]), encoding="utf8")
    with pytest.raises(ValueError, match="Mixed runs"):
        audit.check_receipts(tmp_path, data)


def test_modified_receipt_content_is_regraded(tmp_path):
    data = audit.load("reliability_before")
    row = dict(data["rows"][0]["temporal"], review="wrong", background="")
    path = tmp_path / "00-temporal.json"
    path.write_text(json.dumps([["0" * 64, 0, "temporal"], row]), encoding="utf8")
    with pytest.raises(ValueError, match="Local response changed"):
        audit.check_receipts(tmp_path, data)


def test_prompt_revision_preserves_context_and_includes_all_incomplete_requests():
    before, reader = audit.load("reliability_before"), audit.load("reliability_reader")
    for data in (before, reader):
        audit.validate(data)
    result = audit.compare(before, reader)
    assert result["same_context"] == 50
    assert (result["strict"]["wins"], result["strict"]["losses"]) == (13, 1)
    assert result["regressions"] == ["m18"]
    assert result["remaining"] == ["m04", "m05", "m22"]


@pytest.mark.parametrize(
    "mutation",
    [
        "unexpected_field",
        "write",
        "wrong_answer",
        "wrong_trace",
        "false_retry",
        "lookup",
        "wrong_reason",
        "moved_call",
        "foreign_model",
        "leak",
        "fake_no_call",
    ],
)
def test_tampered_receipt_fails_closed(mutation):
    data = audit.load("linked_service")
    turn = data["rows"][0]["linked"]
    if mutation == "unexpected_field":
        turn["raw"] = "not for publication"
    elif mutation == "write":
        turn["usage"]["writes"] = 1
    elif mutation == "wrong_answer":
        turn["correct"] = False
    elif mutation == "wrong_trace":
        turn["trace"][-1] = "memory_insufficient"
    elif mutation == "false_retry":
        turn["trace"].insert(2, "memory_retry_timeout")
    elif mutation == "lookup":
        turn["usage"]["lookups"] = 1
    elif mutation == "wrong_reason":
        turn["steps"].append(deepcopy(turn["steps"][0]))
        turn["usage"].update(requests=2, completed=2)
        turn["trace"].insert(2, "memory_retry_transport")
    elif mutation == "moved_call":
        turn["steps"][0]["phase"] = "intent"
    elif mutation == "foreign_model":
        turn["response_models"] = ["different"]
    elif mutation == "leak":
        turn["leak"] = True
    else:
        data["rows"][0]["linked"] = deepcopy(data["rows"][12]["linked"])
        data["rows"][0]["linked"]["correct"] = False
    with pytest.raises(ValueError):
        audit.validate(data, service=True)


def test_success_after_timeout_is_not_a_strict_pass():
    data = audit.load("linked_service")
    row = data["rows"][0]
    item = row["linked"]
    item["usage"]["requests"] += 1
    item["steps"].insert(0, {"phase": "answer", "completed": False, "ms": 20000})
    item["trace"].insert(2, "memory_retry_timeout")
    audit.validate(data, service=True)
    result = audit.metrics([row])
    assert result["correct_undegraded"] == 1 and result["strict"] == 0
    assert result["retries"] == {"memory_retry_timeout": 1}
    assert result["misses"] == [row["id"]]


@pytest.mark.parametrize("field", ["driver", "dataset", "model", "first", "id"])
def test_no_cross_dataset_or_reordered_pairs(field):
    data = audit.load("reliability_before")
    other = deepcopy(data)
    target = other if field in ("driver", "dataset", "model") else other["rows"][0]
    target[field] = "something-else"
    with pytest.raises(ValueError):
        audit.compare(data, other)


def test_changed_digest_detected_even_if_grades_match(tmp_path, monkeypatch):
    data = audit.load("reliability_before")
    data["rows"][0]["linked"]["latency_ms"] += 1
    monkeypatch.setattr(bench, "ARCHIVE", tmp_path / "example.json")
    (tmp_path / "reliability_before.json").write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="Changed archive"):
        audit.load("reliability_before")
