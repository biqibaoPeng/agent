"""Preserve the old grading rubric and never put private journey text in the public report."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from benchmarks.shipping import audit_shipping_quality as audit
from echomind.evaluation.models import QualityScores


def synthetic():
    pairs = audit.dataset()
    scores = dict.fromkeys((*audit.DIMENSIONS, "overall"), 0.75)
    dialogs = [
        dict(
            turn=i,
            question=q,
            response=f"private-response-{n}",
            passed=True,
            judge_failed=False,
            degraded=False,
            scores=scores.copy(),
        )
        for n, (i, q) in enumerate(pairs)
    ]
    return dict(
        mode="live",
        evidence_policy="verified",
        response_models=["model"],
        model_requests=116,
        model_completed=116,
        usage={},
        chat_keyword_matches=10,
        failed_checks=[],
        evaluation=dict(judge="llm", correct_intents=10, intents=10, dialog_results=dialogs),
        turns=[dict(question=q, degraded=False) for _, q in pairs],
    )


async def test_regrading_changes_context_only_and_checks_paired_outputs(monkeypatch, tmp_path):
    calls = []

    async def fake(self, question, answer, context):
        calls.append((question, answer, context))
        if len(calls) == 2:
            return QualityScores(0, 0, 0, 0, judge_failed=True)
        return QualityScores(0.75, 0.75, 0.75, 0.75)

    monkeypatch.setattr(audit.LLMJudge, "judge", fake)
    data = synthetic()
    path = tmp_path / "example.jsonl"
    path.write_text(json.dumps({"stage": "complete", "result": data}), encoding="utf8")
    current = audit.read_journey(path)
    n = len(audit.dataset())
    client = SimpleNamespace(requests=n, completed=n - 1, usage={})
    report = await audit.regrade(data, current, "model", client)
    stats = audit.verify(report)
    assert len(calls) == n and not calls[0][-1] and "private-response-0" in calls[1][-1]
    assert not calls[2][-1] and "private-response" not in json.dumps(report)
    assert stats["after_blind"]["passed"] == n - 1 and stats["after_blind"]["judge_failures"] == 1
    assert stats["after_observed"]["passed"] == n
    assert stats["before_to_after_blind"] == {"wins": 0, "losses": 1, "p": 1.0}
    assert stats["after_blind_to_after_observed"] == {"wins": 1, "losses": 0, "p": 1.0}
    for key, value in (("answer_sha", "0" * 64), ("passed", False), ("degraded", True)):
        broken = deepcopy(report)
        broken["rows"][0]["after_blind"][key] = value
        with pytest.raises(ValueError):
            audit.verify(broken)
    report["rows"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        audit.verify(report)


@pytest.mark.parametrize("change", ["model", "question", "missing", "duplicate", "demo"])
async def test_only_regrade_complete_matching_synthetic_runs(tmp_path, change):
    raw = synthetic()
    if change == "model":
        with pytest.raises(ValueError, match="Model"):
            await audit.regrade(raw, raw, "another", None)
        return
    if change == "question":
        raw["evaluation"]["dialog_results"][0]["question"] = "private query"
    if change == "missing":
        raw["turns"].pop()
    if change == "demo":
        raw["mode"] = "demo"
    path = tmp_path / "bad.jsonl"
    line = json.dumps({"stage": "complete", "result": raw}) + "\n"
    path.write_text(line * (2 if change == "duplicate" else 1), encoding="utf8")
    with pytest.raises(ValueError):
        audit.read_journey(path)


@pytest.mark.parametrize("suffix", ["_context", "_condition", "_detailed", ""])
def test_archived_shipping_rubric(suffix):
    if not audit.ARCHIVE.parent.exists():
        pytest.skip("Development image without archived runs")
    path = audit.ARCHIVE.with_stem(audit.ARCHIVE.stem + suffix)
    report = json.loads(path.read_bytes())
    assert audit.verify(report)["turns"] == 13
    assert report["blind"]["completed"] == 13
    assert report["after"]["isolated_receipts"] == 1
    if not suffix:
        assert not report["after"]["checks_failed"]
        assert report["after"]["completed"] == report["after"]["requests"]
        assert report["after"]["correct_intents"] == report["after"]["intents"]
        assert all(r["after_observed"]["passed"] for r in report["rows"])
    else:
        published = json.loads(audit.ARCHIVE.read_bytes())
        for key in ("model", "threshold", "judge_sha", "before"):
            assert report[key] == published[key]
        assert [r["before"] for r in report["rows"]] == [r["before"] for r in published["rows"]]


def test_receipt_rechecks_do_not_count_repeats_as_new_questions():
    root = audit.ARCHIVE.parent
    if not root.exists():
        pytest.skip("Development image without archived runs")
    report = json.loads((root / "receipt_rechecks.json").read_bytes())
    assert len(report["rows"]) == report["requests"] == report["completed"] == 3
    assert len({row["answer_sha"] for row in report["rows"]}) == 1
    for row in report["rows"]:
        assert audit.score(dict(row, degraded=False))
