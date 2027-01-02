"""Offline regression for the distributed 2Wiki records. No reader, model or download."""

from copy import deepcopy

import pytest

from benchmarks.grounding import verify_sirerag as verify
from benchmarks.grounding.evaluate_sirerag import ARCHIVE, read


@pytest.fixture(scope="module")
def frozen():
    if not (ARCHIVE / "pools.json").exists():
        pytest.skip("Development image without archives")
    return tuple(read(ARCHIVE / f"{k}.json") for k in ("pools", "dev", "test", "reader"))


def test_recalculate_all_questions_and_reader_pairs(frozen):
    pool, dev, test, answers = frozen
    verify.check_inputs(pool, dev, test)
    result = verify.summary(dev, test, answers)
    assert result["passed"]
    assert result["test"]["disjoint_support"]["n"] == 750
    assert result["test"]["disjoint_support"]["scores"]["linked"]["all5"] == 718
    assert result["test"]["reader_subset"]["n"] == 80
    assert sum(result["reader"]["evidence_alignment"]["linked"].values()) == 80
    assert result["test"]["scores"]["original"]["all5"] == 275
    assert result["test"]["scores"]["linked"]["all5"] == 760
    assert result["test"]["paired"]["original"]["losses"] == 4
    assert result["test"]["paired"]["literal"]["p"] > 0.05
    assert sum(r["read"] for r in test["rows"]) == 80
    assert result["reader"]["scores"]["original"]["usage"]["requests"] == 80
    case = verify.example("98d94a62a849a0d3839f", test, answers)
    assert case["arms"]["original"]["all5"] and not case["arms"]["linked"]["all5"]
    assert case["arms"]["original"]["em"] is None
    with pytest.raises(ValueError, match="Unknown"):
        verify.example("0" * 20, test, answers)


@pytest.mark.parametrize(
    "change,error",
    [
        ("duplicate", "Repeated question"),
        ("reader", "reader selection"),
        ("position", "source position"),
        ("modified", "Changed ranking"),
        ("owner", "evidence owner"),
        ("span", "sentence span"),
    ],
)
def test_reject_modified_ranks_and_labels(frozen, change, error):
    pool, dev, test, _ = frozen
    row = deepcopy(test["rows"][0])
    trial = {**test, "rows": [row, *test["rows"][1:]]}
    if change == "duplicate":
        trial["rows"].insert(0, row)
    elif change == "reader":
        row["read"] = not row["read"]
    elif change == "position":
        row["linked"][0][1] = -1
    elif change == "owner":
        row["evidence"][0][0] = 99999
    elif change == "span":
        row["evidence"][0][1] = [[3, 1]]
    else:
        row["linked"].reverse()
    with pytest.raises(ValueError, match=error):
        verify.check_inputs(pool, dev, trial)


@pytest.mark.parametrize(
    "change,error",
    [
        ("reorder", "sample"),
        ("usage", "count"),
        ("sequence", "arm order"),
        ("score", "records"),
        ("local", "fields"),
        ("model", "Different model"),
        ("failure", "Credit for failure"),
    ],
)
def test_reject_bad_reader_trials(frozen, change, error):
    _, _, test, answers = frozen
    trial = deepcopy(answers)
    first = next(r for r in trial["rows"] if r["original"]["completed"])
    arm = first["original"]
    if change == "reorder":
        trial["rows"].reverse()
    elif change == "usage":
        arm["usage"]["requests"] = 2
    elif change == "sequence":
        first["first"] = "other"
    elif change == "model":
        arm["observed"] = ["unrelated"]
    elif change == "score":
        arm["em"] = not arm["em"]
    elif change == "local":
        arm["review"] = "unexpected raw text"
    else:
        arm.update(completed=False, em=True)
    with pytest.raises(ValueError, match=error):
        verify.check_answers(test, trial)


def test_pool_cannot_be_replaced_even_if_answer_ranking_is_unchanged(frozen):
    pool, dev, test, _ = frozen
    changed = {**pool, "rows": list(reversed(pool["rows"]))}
    with pytest.raises(ValueError, match="candidate pool"):
        verify.check_inputs(changed, dev, test)


def test_fresh_search_measurements_keep_the_same_80_questions_and_alternate(frozen):
    _, _, test, _ = frozen
    fresh = read(ARCHIVE / "timing.json")
    summary = verify.check_timings(test, fresh)
    for arm in ("original", "linked"):
        assert summary[arm]["n"] == 80
        assert summary[arm]["p95_us"] >= summary[arm]["p50_us"] > 0
    fresh["rows"][0]["first"] = "linked"
    with pytest.raises(ValueError, match="latency record"):
        verify.check_timings(test, fresh)


def test_example_uses_titles_only_when_requested(monkeypatch, frozen):
    _, _, test, answers = frozen
    row = test["rows"][0]
    monkeypatch.setattr(
        verify.ref, "corpus", lambda: ([{"title": str(i)} for i in range(6119)], [])
    )
    monkeypatch.setattr(
        verify.ref, "questions", lambda: [{"key": row["key"], "question": "sample"}]
    )
    example = verify.example(row["key"], test, answers, titles=True)
    assert example["question"] == "sample" and example["support"] == list(map(str, row["targets"]))
    assert example["arms"]["linked"]["titles"] == [str(t) for t, c in row["linked"]]
