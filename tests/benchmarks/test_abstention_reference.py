"""Do not need a research checkout, optional dependencies or billed model access."""

import json

import pytest

from benchmarks.grounding.abstention_reference import FILES, copy_verified
from benchmarks.grounding.evidence_benchmark import ARMS, DIGESTS, evaluate_answer, load_cases
from benchmarks.grounding.verify_evidence_benchmark import ARCHIVE, paired, validate, verify


def test_corrupt_research_checkout_rejected_before_import(tmp_path):
    source = tmp_path / "source"
    for name in FILES:
        path = source / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("raise AssertionError('unexpected execution')", encoding="utf8")
    with pytest.raises(ValueError, match="Unexpected AbstentionBench source"):
        copy_verified(source, tmp_path / "clean", with_data=False)


def test_text_and_attribution_are_distinct_and_degraded_refusals_do_not_count():
    good = {"abstained": True, "sources": [], "degraded": False, "escalated": False}
    left = good | {"sources": ["near match"]}
    rows = [
        {"id": str(i), "abstain": True, "legacy": left, "verified": item}
        for i, item in enumerate(
            (
                good,
                good | {"escalated": True},
                good | {"degraded": True},
                good | {"abstained": False},
            )
        )
    ]
    assert paired(rows) == {"n": 4, "wins": ["0"], "losses": [], "delta": 0.25, "p": 1.0}


def test_public_answers_are_scored_against_any_reference_and_refusals_get_no_f1():
    case = {"abstain": False, "answers": ["truck", "A bicycle."]}
    right = evaluate_answer(case, "bicycle", [], lambda answer, label: (False, True))
    assert right["token_f1"] == 1 and right["exact"] and right["decision_correct"]
    refused = evaluate_answer(case, "truck", [], lambda answer, label: (True, False))
    assert refused["token_f1"] == 0 and not refused["exact"] and not refused["decision_correct"]


def test_public_accuracy_does_not_award_an_extra_point_for_suppressing_a_citation():
    ok = {"decision_correct": True, "degraded": False, "sources": ["Passage"]}
    rows = [
        {"id": "a", "legacy": ok, "verified": ok | {"sources": []}},
        {
            "id": "b",
            "legacy": ok | {"decision_correct": False},
            "verified": ok | {"degraded": True},
        },
    ]
    assert paired(rows, decision_only=True)["wins"] == ["b"]
    assert not paired(rows, decision_only=True, reject_invalid=True)["wins"]


def _sample_report():
    rows = []
    for case in load_cases("faq"):
        empty = case["abstain"]
        common = {
            "intent": "query",
            "agents": ["general"],
            "degraded": False,
            "escalated": False,
            "answer_ms": [10],
            "abstained": empty,
            "fact": not empty,
            "expected_source": not empty,
            "prompt_sha": "e" * 64,
            "real": {"requests": 2, "completed": 2, "reported_requests": 2},
            "reused": {},
        }
        sources = [case["title"] or "unrelated"]
        row = {
            "id": case["id"],
            "abstain": empty,
            ARMS[0]: common | {"sources": sources, "trace": []},
            ARMS[1]: common
            | {
                "sources": [] if empty else sources,
                "trace": ["evidence_insufficient" if empty else "evidence_supported"],
            },
        }
        rows.append(row)
    return {
        "suite": "faq",
        "dataset": DIGESTS["faq"],
        "rows": rows,
        "model": "dummy",
        "driver": "f" * 64,
        "code": "b" * 64,
    }


def test_frozen_pairs_refuse_changes_and_count_all_calls():
    sample = _sample_report()
    assert all(validate(sample)["checks"].values())
    verified = sample["rows"][0]["verified"]
    verified["prompt_sha"] = "a" * 64
    verified["reused"] = {"requests": 1, "completed": 1}
    checks = validate(sample)["checks"]
    assert not checks["same_inputs"] and not checks["cost"]
    verified["sources"] = []
    with pytest.raises(ValueError, match="Wrong source"):
        validate(sample)
    sample["rows"][0]["id"] = "changed"
    with pytest.raises(ValueError, match="Wrong split"):
        validate(sample)


def test_published_evidence_without_models():
    if not (ARCHIVE / "summary.json").exists():
        pytest.skip("Development image without archived runs")
    saved = json.loads((ARCHIVE / "summary.json").read_bytes())
    computed = verify(ARCHIVE)
    assert computed["passed"] and saved["passed"]
    assert saved.keys() == computed.keys()
    for suite in (s for s in computed if s != "passed"):
        for arm in ARMS:
            for key, value in computed[suite][arm].items():
                if isinstance(value, float):
                    assert saved[suite][arm][key] == pytest.approx(value, abs=1e-12)
                else:
                    assert saved[suite][arm][key] == value
        assert saved[suite]["negative_pairs"] == computed[suite]["negative_pairs"]
        assert saved[suite]["input_mismatches"] == computed[suite]["input_mismatches"]
        assert saved[suite].get("checks") == computed[suite].get("checks")
        assert saved[suite].get("positive_pairs") == computed[suite].get("positive_pairs")
    for key in ("decision_pairs", "valid_decision_pairs"):
        assert saved["public"][key] == computed["public"][key]
