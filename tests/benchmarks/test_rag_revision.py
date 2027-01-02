"""Small real ranking paths and full archival checks use no network or packaged models."""

import json
from unittest.mock import Mock

import pytest

from benchmarks.retrieval import rag_revision as revision
from benchmarks.retrieval.audit_rag_changes import count_changes
from benchmarks.retrieval.verify_retrieval_service import CASES, contains, describe, suite_hash
from echomind.retrieval.knowledge_base import Candidates, KnowledgeBase


def test_first_hit_and_partial_recall_accounting():
    rows = [
        (str(i), ["a", "b"], {"before": before, "after": after})
        for i, (before, after) in enumerate(
            (
                (["a", "b"], ["x", "b"]),
                (["x", "a"], ["b", "a"]),
                (["b"], []),
                ([], ["a"]),
            )
        )
    ]
    counts = count_changes(rows)
    assert counts["demoted"] == counts["promoted"] == 1
    assert counts["new_at_first"] == counts["lost_from_first"] == 1
    assert counts["more_positives"] == counts["fewer_positives"] == 2
    assert counts["new_in_ten"] == counts["lost_from_ten"] == 1


def test_release_smokes_share_the_same_service_revision():
    runs = [
        json.loads((revision.ARCHIVE / f"service_{profile}.json").read_bytes()) for profile in CASES
    ]
    assert len({(r["code"], r["model"], r["device"]) for r in runs}) == 1
    assert all(len(bytes.fromhex(r["code"])) == 32 for r in runs)
    assert all(r["usage"]["requests"] == r["usage"]["completed"] for r in runs)
    assert all(describe(r)["passed"] == len(CASES[r["profile"]]) for r in runs)


@pytest.mark.parametrize("file", [*CASES, "catalog_first"])
def test_live_smoke_requires_a_fact_and_correct_citation(file):
    profile = "catalog" if file == "catalog_first" else file
    data = json.loads((revision.ARCHIVE / f"service_{file}.json").read_bytes())
    assert data["profile"] == profile
    assert data["suite"] == suite_hash(profile)
    assert describe(data) == data["summary"]
    passed = next(row for row in data["rows"] if all(v for k, v in row.items() if k != "case"))
    passed["citation"] = False
    assert describe(data)["passed"] == data["summary"]["passed"] - 1
    passed["citation"] = 1
    with pytest.raises(ValueError):
        describe(data)
    assert contains("19：35", "19:35")
    assert not contains("147", "47")


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("profile", ["catalog", "passage"])
def test_ablation_uses_the_original_candidates_and_one_score_call_per_arm(order, profile):
    stores = {}
    models = {}
    seen = []
    for arm, mode in (("before", "semantic"), ("after", profile)):
        kb = object.__new__(KnowledgeBase)
        kb.fusion = mode
        kb._calibrated = False
        docs = {
            f"{i}:0": dict(id=f"{i}:0", title="", content=f"maker {i}", chunk=0) for i in range(110)
        }
        scores = {key: 110 - i for i, key in enumerate(docs)}
        kb.pool = Candidates(scores, scores, docs, set())
        kb.candidate_sets = Mock(return_value=[kb.pool])
        stores[arm] = kb

        def score(query, hits, arm=arm):
            seen.append(arm)
            return [0] * (len(hits) - 1) + [10]

        models[arm] = Mock()
        models[arm].score.side_effect = score
    out, latency, failed = revision.compare(stores, models, "   maker   ", order)
    assert seen == (["before", "after"] if order == 0 else ["after", "before"])
    assert not any(failed.values()) and min(latency.values()) >= 0
    assert set(out) == set(revision.STAGES)
    assert out["before"][0] == "29"
    assert out["first_stage"][0] == "0"
    assert out["after"][0] == ("99" if profile == "catalog" else "44")
    assert models["after"].score.call_args.args[0] == "maker"
    models["after"].score.side_effect = TimeoutError()
    degraded, _, flags = revision.compare(stores, models, "maker", order)
    assert flags == {"before": False, "after": True}
    assert degraded["after"] == degraded["first_stage"] == degraded["shallow"]


def test_bootstrap_pairs_the_questions_instead_of_shuffling_arms():
    rows = [(str(n), ["a", "b"], {"before": ["x"], "after": ["b"]}) for n in range(6)]
    intervals = revision.intervals(rows)
    assert intervals["hit@1"] == {"delta": 1, "ci95": [1, 1]}
    assert intervals["recall@10"] == {"delta": 0.5, "ci95": [0.5, 0.5]}
    assert intervals["ndcg@10"]["ci95"][0] == intervals["ndcg@10"]["ci95"][1]
    all_queries = [(str(n),) for n in range(1000)]
    assert len(revision.pilot_ids(all_queries)) == 200
    assert revision.pilot_ids(all_queries) == revision.pilot_ids(all_queries[::-1])


@pytest.mark.parametrize(
    "change",
    ["drop", "order", "gold", "stage", "duplicate", "identifier", "fallback", "time", "model"],
)
def test_revision_rejects_incomplete_and_inconsistent_measurements(change):
    data = json.loads((revision.ARCHIVE / "ecom.json").read_bytes())
    row = data["rows"][0]
    if change == "drop":
        data["rows"].pop()
    elif change == "order":
        data["rows"].reverse()
    elif change == "gold":
        row[1] = ["bad"]
    elif change == "stage":
        del row[2]["shallow"]
    elif change == "identifier":
        row[2]["after"] = ["not an id"]
    elif change == "duplicate":
        row[2]["after"] = ["1", "1"]
    elif change == "fallback":
        data["fallbacks"]["after"] = ["unknown"]
    elif change == "time":
        data["latency_us"]["after"][0] = -1
    else:
        data["encoder"][1] = "wrong"
    with pytest.raises(ValueError):
        revision.verify(data)


@pytest.mark.parametrize("name", ["ecom", "fiqa"])
def test_all_published_queries_and_ablations_are_replayable(name):
    data = json.loads((revision.ARCHIVE / f"{name}.json").read_bytes())
    result = revision.verify(data)
    assert result["full"]["n"] == {"ecom": 1000, "fiqa": 648}[name]
    if name == "ecom":
        assert result["held_out"]["n"] == 800
    for sample in result.values():
        assert sample["changes"]["mcnemar_p"] < 0.05
        assert sample["changes"]["corrected"] > sample["changes"]["regressed"]
        assert set(sample["metrics"]) == set(revision.STAGES)
        for metric in ("hit@1", "recall@10", "ndcg@10"):
            assert sample["paired"][metric]["ci95"][0] > 0
