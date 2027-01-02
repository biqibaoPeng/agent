"""Check the complete Live runs and the independent batches after restart."""

import json

import pytest

from benchmarks.archives import baseline
from benchmarks.ranking import answer_quality as study
from benchmarks.shipping import resume_shipping_eval as continuation
from benchmarks.shipping import verify_shipping_snapshot as shipping
from echomind.evaluation.evaluator import EndToEndEvaluator
from echomind.evaluation.models import QualityScores


def read(name="shipping_continuation"):
    return json.loads((study.ARCHIVE.parent / "reads" / f"{name}.json").read_bytes())


def test_shipping_outage_stays_visible_in_the_completed_run():
    data = read("shipping")
    assert all(r["code"] == baseline.SERVICE for r in data["attempts"])
    with pytest.raises(ValueError, match="Different application"):
        shipping.validate(data, check_code=True)
    result, repeated = shipping.validate(data)
    assert (result["completed"], result["requests"]) == (99, 105)
    assert (result["matched"], result["judged"], result["correct"]) == (9, 13, 10)
    assert "provider error" in result["failed"]
    first, last = data["attempts"]
    assert first["finished"] <= last["started"]
    assert not first["isolation_changes"]["business"] and not last["isolation_changes"]["business"]
    degraded = [c for c in first["chat"] if c["degraded"]]
    assert len(degraded) == 2
    for c in degraded:
        assert "answer_unavailable" in c["trace"] and "create_ticket" not in c["trace"]
    assert [r["state"] for r in last["ticket_reads"]] == ["open", "resolved"]
    assert repeated["requests"] == repeated["completed"] == 110
    assert repeated["matched"] == repeated["judged"] == repeated["turns"] == 13
    assert repeated["correct"] == repeated["intents"] == 10
    assert not repeated["failed"]
    assert not any(c["degraded"] for c in last["chat"])
    assert not any(r["provider_failed"] for r in last["evaluation"]["intents"])


def test_resumed_turn_decisions_and_request_accounting():
    state = read()
    result = continuation.summarize(state)
    assert (result["prefix"], result["resumed"], result["intents"], result["turns"]) == (
        5,
        9,
        10,
        13,
    )
    assert (result["matched"], result["degraded"]) == (10, 0)
    assert [r["state"] for r in state["ticket_reads"]] == ["open", "resolved"]
    assert sum(c["provider_failed"] for batch in state["prefix"][:4] for c in batch) == 1
    for step in state["resumed"]:
        usage = step["usage"]
        assert 0 <= usage["reported_requests"] <= usage["completed"] <= usage["requests"]
    batches = state["prefix"][4:] + [step["rows"] for step in state["resumed"]]
    passed = 0
    for batch in batches:
        for row in batch:
            raw = row["scores"].copy()
            score = raw.pop("overall")
            assert abs(QualityScores(**raw).overall - score) < 1e-9
            expected = (
                not row["judge_failed"]
                and not row["degraded"]
                and score >= EndToEndEvaluator.PASS_THRESHOLD
            )
            assert row["passed"] is expected
            passed += expected
    assert passed == result["passed"]


def test_continuation_rejects_missing_batches_or_changed_labels():
    state = read()
    state["resumed"][0]["batch"] = 7
    with pytest.raises(ValueError, match="Incomplete resume"):
        continuation.summarize(state)
    state = read()
    state["prefix"][0][0]["expected"] = "invalid"
    with pytest.raises(ValueError, match="Wrong intents"):
        continuation.summarize(state)


def test_prefix_discards_text_and_rejects_changes_to_public_inputs(tmp_path):
    data = {
        "intent_cases": [{"message": "X", "expected_intent": "query"}],
        "dialog_cases": [{"question": "q"}],
    }
    batches = continuation.inputs(data)
    chat = dict(
        question="q",
        response="private",
        intent="query",
        matched=True,
        degraded=False,
        model_requests=1,
        trace=["intent"],
    )
    case = dict(message="X", expected="query", predicted="query", provider_failed=False)
    events = [
        dict(stage="starting", time="start"),
        dict(stage="chat", data=chat),
        dict(stage="evaluation", batch=1, batches=2),
        dict(
            stage="evaluated",
            batch=1,
            rows=[dict(test_id="intent_recognition", metadata={"cases": [case]})],
        ),
        dict(stage="evaluation", batch=2, batches=2, time="interrupt"),
    ]

    def parse():
        path = tmp_path / "input.jsonl"
        path.write_text("\n".join(map(json.dumps, events)), encoding="utf8")
        return continuation.import_prefix(path, data, batches)

    state = parse()
    assert set(state["chat"][0]) == set(shipping.CHAT)
    assert set(state["prefix"][0][0]) == set(shipping.CLASSIFICATION)
    assert "private" not in json.dumps(state)
    case["message"] = "altered"
    with pytest.raises(ValueError, match="Changed intent cases"):
        parse()
    events[3]["batch"] = 2
    with pytest.raises(ValueError, match="invalid order"):
        parse()


def test_continuation_requires_an_entire_conversation_in_order():
    data = {"intent_cases": [], "dialog_cases": [{"turns": ["a", "b"]}]}
    (batch,) = continuation.inputs(data)
    rows = [{"metadata": {"question": q}} for q in ("b", "a")]
    with pytest.raises(ValueError, match="Missing or reordered"):
        continuation.compact_rows(batch, rows)
