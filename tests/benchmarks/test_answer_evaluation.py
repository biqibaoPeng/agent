"""Check top-k denominators, statistical pairing and model attribution offline."""

import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.ranking import answer_live as live
from benchmarks.ranking import answer_quality as study
from echomind.retrieval.passages import ranking as ranking
from echomind.tools.contracts import ToolResult


def test_one_hit_and_all_answers_are_separate_metrics():
    rows = [
        ["a", ["4", "5"], {"before": ["1", "4"], "after": ["4", "5"]}],
        ["b", ["3"], {"before": [], "after": ["1", "3"]}],
    ]
    result = study.stats(rows)
    old, current = (result["metrics"][a] for a in study.ARMS)
    assert old["hit@10"] == 0.5 and old["recall@10"] == 0.25 and old["hit@1"] == 0
    assert current["hit@10"] == current["recall@10"] == 1
    assert current["first"] == 1 and current["any"] == 2 and current["positives"] == 3
    assert result["paired"]["hit@10"]["corrected"] == 1
    assert result["paired"]["hit@10"]["regressed"] == 0


def test_preserve_local_leaders_only_on_long_results_pages():
    ranked = list(range(3, 13))
    assert ranking.result_order(ranked, 3) == [3, 4, 5]
    assert ranking.result_order(ranked, 10) == [*range(3, 11), 1, 2]
    assert ranking.result_order([2, 1], 10) == [2, 1]
    original = list(range(1, 11))
    assert ranking.result_order(original, 10) == original
    assert ranking.result_order([1, *range(3, 12)], 10) == [1, 3, 4, 5, 6, 7, 8, 9, 2, 10]
    assert ranked == list(range(3, 13))


def fixture():
    slots = [f"{i}:0" for i in range(1, 13)]
    rows = [
        [str(i), ["1", "3"], {"before": ["1"], "after": [str(n) for n in range(1, 11)]}]
        for i in range(3)
    ]
    base = {"key": "fiqa", "rows": rows, "slates": [slots, slots, []]}
    records = [
        ["0", "live", 100, 3000, list(range(3, 13))],
        ["1", "fallback", 100, 4000, []],
        ["2", "ineligible", 0, 0, []],
    ]
    data = dict(
        key="fiqa",
        model="real",
        models=["real"],
        endpoint="a" * 64,
        records=records,
        usage=dict(
            requests=2, completed=1, reported_requests=1, input_tokens=1000, output_tokens=100
        ),
    )
    return base, data


def test_verified_ids_allow_only_existing_sources_and_retain_failed_pairs():
    base, data = fixture()
    result = live.summary(base, data)
    assert result["status"] == dict(live=1, fallback=1, ineligible=1)
    assert result["protection"]["metrics"]["after"]["positives"] == 6
    assert result["protection"]["metrics"]["before"]["positives"] == 5
    assert result["timing_ms"]["combined"]["p50"] == 3.6
    assert result["v6_to_live"]["n"] == 3


@pytest.mark.parametrize(
    "field",
    [
        "status",
        "missing",
        "integer",
        "duplicate",
        "unknown",
        "fallback",
        "model",
        "usage",
        "timing",
        "id",
        "code",
    ],
)
def test_reject_misattributed_live_calls(field):
    base, data = fixture()
    items = data["records"]
    if field == "status":
        items[0][1] = "ineligible"
    elif field == "missing":
        items.pop()
    elif field == "integer":
        items[0][4][0] = True
    elif field == "duplicate":
        items[0][4][0] = 4
    elif field == "unknown":
        items[0][4][0] = 13
    elif field == "fallback":
        items[1][4] = [1]
    elif field == "model":
        data["models"].append("other")
    elif field == "usage":
        data["usage"]["completed"] = 0
    elif field == "timing":
        items[1][3] = -1
    elif field == "id":
        items.reverse()
    else:
        data["code"] = {}
    with pytest.raises(ValueError):
        live.summary(base, data, check_code=field == "code")


@pytest.mark.asyncio
async def test_no_raw_text_flows_from_checkpoint_to_provider(monkeypatch):
    provider = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock()))
    tool = SimpleNamespace(register=lambda *_: None)

    def create_manager(**kwargs):
        async def corrupted(*args):
            await kwargs["client"].messages.create(
                messages=[{"role": "user", "content": "unknown text"}]
            )
            return ToolResult(True, [], "knowledge_search")

        tool.search_with_rewrite = corrupted
        return tool

    monkeypatch.setattr(live, "ToolManager", create_manager)
    monkeypatch.setattr(live, "knowledge_tool", lambda kb: kb)
    gate = asyncio.Lock()
    with pytest.raises(ValueError, match="Unexpected prompt"):
        await live.search(None, provider, "real", gate, "sample", ["1:0"], ("expected", "public"))
    assert not gate.locked()
    provider.messages.create.assert_not_called()


@pytest.mark.parametrize(
    "field", ["id", "stage", "score", "duplicate", "slate", "duration", "order", "corpus"]
)
def test_offline_counts_and_candidates_are_cross_checked(field):
    key = "fiqa"
    ref = study.reference(key)
    qid, g, _ = ref["rows"][0]
    ids = [g[0], "7"]
    stage = [1] * 6
    run = {
        "key": key,
        "dataset": key,
        "k": 10,
        "device": "cpu",
        "orders": [list(p) for p in study.legacy.ORDERS],
        "reference": study.BASELINES[key],
        "digest": ref["digest"],
        "latency_us": {a: [1000] for a in study.ARMS},
        "work": {a: [[2, 2]] for a in study.ARMS},
        "rows": [[qid, g, {a: ids.copy() for a in study.ARMS}]],
        "stages": [{a: stage.copy() for a in study.ARMS}],
        "slates": [[f"{x}:0" for x in ids]],
    }
    original = deepcopy(run)
    study.validate(run, ref, partial=True)
    assert original == run
    if field == "id":
        run["rows"][0][0] = "wrong"
    elif field == "stage":
        run["stages"][0]["after"][3] = 0
    elif field == "score":
        run["work"]["before"][0][1] = 0
    elif field == "duplicate":
        run["rows"][0][2]["after"][1] = ids[0]
    elif field == "slate":
        run["slates"][0].reverse()
    elif field == "duration":
        run["latency_us"]["before"] = [-1]
    elif field == "order":
        run["orders"].reverse()
    else:
        run["reference"] = "wrong"
    with pytest.raises(ValueError):
        study.validate(run, ref, partial=True)
