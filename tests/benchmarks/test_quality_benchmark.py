"""Reconcile the V6 public search comparisons independently of any raw corpus or weights."""

import json
from unittest.mock import Mock

import pytest

from benchmarks.archives import verify_v6_archive as archived
from benchmarks.intent.intent_boundary_benchmark import file_hash
from benchmarks.retrieval import catalog_live as live
from benchmarks.retrieval import retrieval_quality as study
from echomind.retrieval.knowledge_base import KnowledgeBase


def read(name):
    return json.loads((study.ARCHIVE / f"{name}.json").read_bytes())


@pytest.mark.parametrize(
    ("name", "profile", "layout", "n"),
    [
        ("fiqa_dev", "passage", "window", 500),
        ("fiqa", "passage", "window", 648),
        ("fiqa_existing", "passage", "original", 648),
        ("ecom", "catalog", "original", 1000),
    ],
)
def test_archived_production_search_is_complete_and_recomputable(name, profile, layout, n):
    data = read(name)
    assert data["fusion"] == profile and data["layout"] == layout
    assert data["split"] == ("dev" if name == "fiqa_dev" else "test")
    summary = archived.quality_summary(data)
    assert summary == data["summary"]
    all_rows = summary["full"]
    assert all_rows["n"] == n
    before, after = (all_rows["metrics"][a] for a in study.ARMS)
    assert before["answerable"] == after["answerable"] == n
    changed = all_rows["changes"]
    assert changed["corrected"] - changed["regressed"] == round(
        n * (after["hit@1"] - before["hit@1"])
    )
    for key, data in all_rows["paired"].items():
        assert data["delta"] == pytest.approx(after[key] - before[key], abs=1.1e-8)
        assert len(data["ci95"]) == 2 and data["ci95"][0] <= data["ci95"][1]
    if name == "ecom":
        assert summary["held_out"]["n"] == 800
        assert all_rows["empty"] == dict(before=17, after=14)
        assert all_rows["recovered"] == 3
    if layout == "window":
        assert summary["timing"]["after"]["mean_scored"] <= 20
        assert summary["timing"]["before"]["mean_scored"] <= 45


@pytest.mark.parametrize(
    "field",
    [
        "arm",
        "judgment",
        "ranking",
        "duplicate",
        "layout",
        "timing",
        "fallback",
        "size",
        "code",
        "corpus",
    ],
)
def test_changed_results_are_detected(field):
    data = read("fiqa_dev")
    if field == "arm":
        data["rows"][0][2].pop("before")
    elif field == "judgment":
        data["rows"][0][1] = []
    elif field == "ranking":
        data["rows"][0][2]["after"] = ["not a public id"]
    elif field == "duplicate":
        data["rows"][0][2]["after"] = ["7", "7"]
    elif field == "layout":
        data["layout"] = "original"
    elif field == "timing":
        data["latency_us"]["after"].pop()
    elif field == "fallback":
        data["work"]["after"][0] = [20, 0]
    elif field == "size":
        data["rows"].pop()
    elif field == "code":
        data["code"]["mcp/passage_layout.py"] = "fake"
    else:
        data["passage_manifest"] = "changed"
    with pytest.raises(ValueError):
        archived.quality_summary(data)


def test_hidden_rank_fallback_cannot_be_measured_as_a_valid_search():
    kb = object.__new__(KnowledgeBase)
    kb.fusion = "catalog"
    kb._calibrated = False
    hits = [dict(id=f"{i}:0", title="", content="sample", score=0.9) for i in range(2)]
    kb._recall = Mock(return_value=(hits, {}))
    model = Mock()
    observed = study.ObservedSearch(kb, model)
    model.score.return_value = [3, -2]
    ids, us, work = observed.run("query")
    assert ids == ["0", "1"] and us >= 0 and work == [2, 2]
    model.score.side_effect = TimeoutError
    with pytest.raises(ValueError, match="fallback"):
        observed.run("query")
    model.score.side_effect = None
    model.score.return_value = [float("nan"), 0]
    with pytest.raises(ValueError, match="fallback"):
        observed.run("query")


def test_cpu_pilot_with_timeouts_is_retained_separately():
    assert file_hash(live.CPU) == live.PILOT_SHA
    data = read("catalog_cpu")
    assert data["device"] == "cpu" and "sample" not in data
    results = live.summarize(data)
    assert results == data["summary"]
    assert results["before"]["rank_fallbacks"] == 29
    assert results["after"]["rank_fallbacks"] == 0


def test_alternating_catalog_live_controls_and_calls():
    data = read("catalog_live")
    result = archived.catalog_summary(data)
    assert result == data["summary"] and data["device"] == "cuda"
    assert set(data["models"]) == {data["model"]}
    for arm in live.ARMS:
        assert result["misses_and_controls"][arm]["answerable"] == 17
        assert result["nonempty"][arm]["answerable"] == 60
        assert result["all"][arm]["out_of_scope"] == live.CONTROLS
        actual = sum(row["arms"][arm]["usage"]["requests"] for row in data["rows"])
        assert result["all"][arm]["usage"]["requests"] == actual
    assert result["all"]["before"]["usage"]["requests"] == 89
    assert result["nonempty"]["after"]["usage"]["requests"] < 60


def test_live_branch_failures_exclude_whole_pairs_only_in_sensitivity_check():
    from benchmarks.retrieval.audit_rag_changes import catalog_sensitivity

    data = read("catalog_initial")
    original = json.dumps(data)
    probe = catalog_sensitivity(data, initial=True)
    assert json.dumps(data) == original
    assert probe["healthy_pairs"] == 87
    assert len(probe["excluded"]) == 2
    for arm, hits, rejected in (("before", 36, 0), ("after", 37, 11)):
        result = probe["sensitivity"][arm]
        assert result["answerable"] == 76 and result["out_of_scope"] == 11
        assert result["hit@1"] == pytest.approx(hits / 76)
        assert result["failed_branches"] == 0 and result["rejected"] == rejected
    data["summary"]["all"]["after"]["rejected"] = 0
    with pytest.raises(ValueError, match="initial"):
        catalog_sensitivity(data, initial=True)


def test_final_live_catalog_accounts_for_every_excluded_pair():
    from benchmarks.retrieval.audit_rag_changes import catalog_sensitivity

    data = read("catalog_live")
    probe = catalog_sensitivity(data)
    assert len(probe["excluded"]) + probe["healthy_pairs"] == len(data["rows"])
    for result in probe["sensitivity"].values():
        assert result["failed_branches"] == result["errors"] == result["rank_fallbacks"] == 0
    data["summary"]["all"]["after"]["rejected"] += 1
    with pytest.raises(ValueError, match="measurements"):
        catalog_sensitivity(data)


@pytest.mark.parametrize("name", ["fiqa", "fiqa_existing", "ecom"])
def test_first_hit_changes_have_both_ranking_and_recall_accounted_for(name):
    from benchmarks.retrieval.audit_rag_changes import reconcile

    data = read(name)
    result = data["summary"]["full"]
    changes = reconcile(data["rows"], result)
    assert changes["lost_from_ten"] == result["lost"]
    assert changes["new_in_ten"] == result["gained"]
    result["changes"]["regressed"] += 1
    with pytest.raises(ValueError, match="accounting"):
        reconcile(data["rows"], result)


@pytest.mark.parametrize(
    "field", ["order", "identity", "calls", "metric", "sample", "branch", "length"]
)
def test_changed_live_observations_fail_closed(field):
    d = read("catalog_live")
    first = d["rows"][0]
    if field == "order":
        first["first"] = "after"
    elif field == "identity":
        first["id"] = "absent"
    elif field == "calls":
        first["arms"]["after"]["usage"]["requests"] = 3
    elif field == "metric":
        first["arms"]["before"]["docs"] = ["tag"]
    elif field == "sample":
        d["sample"].reverse()
    elif field == "branch":
        first["arms"]["after"]["failed_branches"] = -1
    else:
        d["rows"].pop()
    with pytest.raises(ValueError):
        live.summarize(d)


@pytest.mark.parametrize("name", ["ecom", "fiqa", "fiqa_existing"])
def test_independent_repeat_can_be_reconstructed_without_copying_all_query_lists(name):
    from benchmarks.retrieval import verify_rag_repeat as repeat

    first = read(name)
    record = read("repeat")[name]
    run = repeat.restore(first, record)
    assert run["latency_us"] != first["latency_us"]
    assert repeat.compact(first, run) == record
    assert repeat.verify(first, record)["metrics"] == run["summary"]["full"]["metrics"]
    record["latency_us"]["after"][0] += 1
    with pytest.raises(ValueError):
        repeat.restore(first, record)
