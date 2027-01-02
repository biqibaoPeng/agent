"""Public V7 evidence can be recomputed offline and must stay bound to its native split."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.archives import baseline
from benchmarks.archives import verify_v7_archive as archived
from benchmarks.intent import contact_generalization as extra
from benchmarks.intent import intent_focus
from benchmarks.intent.intent_boundary_benchmark import file_hash
from benchmarks.ranking import answer_live as live
from benchmarks.ranking import answer_quality as study
from benchmarks.ranking import audit_answer_changes as audit
from benchmarks.ranking import check_answer_rewrite as rewrite
from benchmarks.ranking import verify_answer_reader as citations
from benchmarks.retrieval import verify_rag_repeat as repeat
from benchmarks.retrieval import verify_retrieval_service as service
from benchmarks.service import verify_contact_flow as contact
from benchmarks.shipping import verify_shipping_snapshot as shipping
from echomind.retrieval.passages.ranking import payload


def report(key):
    return json.loads((study.ARCHIVE / f"{key}.json").read_bytes())


def test_product_text_diagnosis_does_not_change_the_rankings():
    cases = [("a", "ＡＢ-11", ["1"]), ("b", "水壶盖", ["2"]), ("c", "西装", ["3"])]
    texts = [
        dict(_id=str(i + 1), text=t) for i, t in enumerate(["ab_11", "水壶", "外套", "水壶盖"])
    ]
    rows = [
        [k, g, {"before": h}] for (k, _, g), h in zip(cases, [["1"], ["4", "2"], []], strict=True)
    ]
    data = {"key": "ecom", "rows": rows, "digest": study.base.digest(cases)}
    counts = audit.catalog_overlap(data, cases, texts)
    assert counts["first"]["verbatim"] == 1 and counts["miss"]["no_shared_bigram"] == 1
    assert counts["positions_2_10"]["first_at_least_as_many_bigrams"] == 1
    assert data["rows"][1][-1]["before"] == ["4", "2"]
    with pytest.raises(ValueError, match="Wrong catalog"):
        audit.catalog_overlap(data, cases[::-1], texts)


def test_v7_evidence_is_immutable_and_matches_pre_telemetry_sources():
    assert archived.verify() == 13


def test_cold_cpu_fallback_remains_in_the_report():
    cold = report("service_listwise_cpu")
    assert cold["device"] == "cpu" and cold["code"] == archived.SERVICE
    summary = service.describe(cold)
    assert summary == cold["summary"]
    assert summary["total"] == summary["top1"] == summary["citation"] == summary["chat_live"] == 4
    assert summary["reranked"] == summary["search_live"] == summary["passed"] == 3


def test_generated_rewrites_and_listwise_votes_use_the_same_public_questions_and_gateway():
    meta, rows, _ = rewrite.inputs(study.ARCHIVE, check_code=False)
    old = report("rewrite")
    assert all(old[k] == v for k, v in meta.items())
    assert old["code"] == archived.original_sources(baseline.group("v7/rewrite"))
    assert old["code"] != rewrite.sources()
    stats = rewrite.summarize(rows, old)
    assert old["summary"] == stats and sum(stats["branch_counts"].values()) == 648
    assert old["usage"]["requests"] == len(rows)
    current = report("fiqa_live")["summary"]["v6_to_live"]["metrics"]["after"]
    assert stats["comparison"]["metrics"]["after"] == current
    bounds = audit.rewrite_sensitivity(
        report("fiqa"), report("fiqa_live"), old, [88, 204, 228, 400, 432, 432, 536, 628]
    )
    assert bounds["affected_questions"] == 28
    assert bounds["hit@1"] == {"rewrite_upper": 343, "vote_lower": 432, "net": 89}
    assert bounds["hit@10"] == {"rewrite_upper": 498, "vote_lower": 547, "net": 49}
    with pytest.raises(ValueError, match="Invalid rewrite batches"):
        audit.rewrite_sensitivity(report("fiqa"), report("fiqa_live"), old, [87])
    old["records"][0][-1] = ["1", "1"]
    with pytest.raises(ValueError, match="rewrite evidence"):
        rewrite.validate(rows, old)


@pytest.mark.parametrize("key", ["fiqa", "ecom"])
def test_answer_repeat_is_a_separate_run_with_lossless_candidate_evidence(key):
    first = report(key)
    data = report("repeat")[key]
    second = repeat.restore(first, data)
    assert second["latency_us"] != first["latency_us"]
    assert second["summary"] == archived.ranking_summary(study, second)
    assert repeat.compact(first, second) == data
    # Model the source-identity boundary in memory, without changing the frozen files.
    current_first = first | {"code": study.sources(key)}
    current_second = second | {"code": study.sources(key)}
    with pytest.raises(ValueError, match="Cannot mix archived"):
        repeat.compact(first, current_second)
    current_record = repeat.compact(current_first, current_second)
    assert repeat.restore(current_first, current_record) == current_second
    data["candidates"].append([len(first["rows"]), {}, []])
    with pytest.raises(ValueError, match="candidate index"):
        repeat.restore(first, data)


def test_live_retrieval_keeps_the_denominator_and_both_local_controls():
    source = report("fiqa")
    run = report("fiqa_live")
    result = archived.vote_summary(source, run)
    assert run["source"] == file_hash(study.ARCHIVE / "fiqa.json")
    assert run["device"] == source["device"] and result == run["summary"]
    assert sum(result["status"].values()) == len(source["rows"]) == 648
    assert result["status"]["live"] + result["status"]["fallback"] == run["usage"]["requests"]
    assert result["status"]["fallback"] > 0
    assert result["status"]["ineligible"] == 1
    baseline = source["summary"]["full"]["metrics"]
    assert result["v6_to_live"]["metrics"]["before"] == baseline["before"]
    assert result["local_to_live"]["metrics"]["before"] == baseline["after"]
    final = result["v6_to_live"]["metrics"]["after"]
    assert result["protection"]["metrics"]["after"] == final
    assert final["any"] <= result["slate_or_local_hits"]
    groups = audit.describe(source, run)
    bounds = groups["candidate_bounds"]
    assert bounds[10]["macro_recall"] == baseline["after"]["recall@10"]
    assert bounds[48]["questions"] == result["slate_or_local_hits"]
    assert bounds[48]["macro_recall"] >= final["recall@10"]
    assert [b["questions"] for b in bounds.values()] == [495, 512, 543, 567]
    assert groups["single"]["questions"] + groups["multiple"]["questions"] == 648
    assert sum(groups["stages"]["after"].values()) == 648
    assert groups["stages"]["after"]["first"] == final["first"]
    run["records"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        live.paired(source, run)


def test_oracle_still_has_ten_slots_and_counts_the_ineligible_case():
    ids = list(map(str, range(15)))
    source = {
        "rows": [["a", ids, {"after": ids[:10]}], ["b", ["2"], {"after": ["1"]}]],
        "slates": [[key + ":0" for key in ids], []],
    }
    assert audit.candidate_bounds(source)[48] == {
        "questions": 1,
        "positives": 10,
        "macro_recall": 0.33333333,
    }


def test_shorter_deadlines_replay_the_same_queries_without_discarding_slow_requests():
    source, run = report("fiqa"), report("fiqa_live")
    original = audit.replay_deadline(source, run, 18_000)
    short = audit.replay_deadline(source, run, 5_000)
    assert original["metrics"] == run["summary"]["v6_to_live"]["metrics"]["after"]
    assert original["calls"] == short["calls"] == 647
    assert short["additional_fallbacks"] > 0 and short["p95_ms"] < original["p95_ms"]
    assert short["metrics"]["answerable"] == 648
    assert (
        audit.replay_deadline(source, run, 1)["metrics"]
        == source["summary"]["full"]["metrics"]["after"]
    )
    assert run == report("fiqa_live") and source == report("fiqa")
    with pytest.raises(ValueError, match="positive wait"):
        audit.replay_deadline(source, run, 0)


def test_live_reader_recomputes_paired_citations_and_rejects_invented_sources():
    data = report("citations")
    summary = archived.reader_summary(data)
    assert summary == data["summary"]
    assert sum(summary["changes"].values()) == summary["pairs"] == 100
    assert data["model"] == report("fiqa_live")["model"]
    assert data["endpoint"] == report("fiqa_live")["endpoint"]
    effect = audit.reader_effect(data)
    assert effect["cited"]["mcnemar_p"] == summary["p"]
    assert effect["cited"]["corrected"] == summary["changes"]["corrected"]
    for arm in study.ARMS:
        assert summary[arm]["cites_relevant"] <= summary[arm]["relevant_in_three"]
        assert effect["hit@1"][arm] <= effect["hit@3"][arm]
        assert effect["cited"][arm] + sum(effect["misses"][arm].values()) == 100
    data["list_usage"]["requests"] += 1
    with pytest.raises(ValueError, match="usage"):
        citations.validate(data)
    data["list_usage"]["requests"] -= 1
    data["answers"][0]["arms"]["after"]["citations"] = ["outside:0"]
    with pytest.raises(ValueError, match="provenance"):
        citations.validate(data)


def test_report_examples_follow_the_same_stored_candidates_and_fallback():
    source, run = report("fiqa"), report("fiqa_live")
    row = audit.explain(source, run, "6901")
    assert row["status"] == "live" and row["first_relevant"] == {
        "v6": None,
        "local": None,
        "slate": 30,
        "raw": 1,
        "final": 1,
    }
    for status in ("ineligible", "fallback"):
        qid = next(rec[0] for rec in run["records"] if rec[1] == status)
        details = audit.explain(source, run, qid)
        ranks = details["first_relevant"]
        assert ranks["local"] == ranks["final"] == ranks["raw"]
        assert (details["lookup_ms"] is None) == (status == "ineligible")
    with pytest.raises(ValueError, match="Unknown"):
        audit.explain(source, run, "missing")


@pytest.mark.parametrize("profile", ["catalog", "passage", "listwise"])
def test_live_http_smokes_exercise_expected_knowledge_paths(profile):
    data = report("service_" + profile)
    assert data["code"] == archived.SERVICE
    assert data.get("listwise", False) is (profile == "listwise")
    assert data["summary"] == service.describe(data)
    assert data["summary"]["passed"] == 4
    assert data["usage"]["completed"] == data["usage"]["requests"]
    if profile == "listwise":
        assert len(service.distractors()) + len(service.CASES["passage"]) == 512
        assert data["summary"]["search_live"] == data["summary"]["chat_live"] == 4
        data["rows"][1]["chat_live"] = False
        assert service.describe(data)["passed"] == 3
        data["listwise"] = False
        with pytest.raises(ValueError, match="inputs"):
            service.describe(data)


def test_live_service_regressions_preserve_consent_and_separate_keyword_checks():
    initial = json.loads(intent_focus.RECOVERY.read_bytes())
    extension = json.loads(extra.ARCHIVE.read_bytes())
    _, view = extra.verify_frozen(initial, extension)
    evidence = report("contact")
    assert evidence["code"] == archived.SERVICE
    stats = contact.audit(view, evidence)
    assert stats["cases"] == stats["events"] == stats["new_tickets"] == stats["reused"] == 56
    assert stats["chat_turns"] == 168
    record = report("shipping")
    assert all(r["code"] == archived.SERVICE for r in record["attempts"])
    (check,) = shipping.validate(record)
    assert check["completed"] == check["requests"] == 108
    assert check["judged"] == check["turns"] == 13 and check["matched"] == 12
    assert check["correct"] == check["intents"] == 10


@pytest.mark.parametrize("key,n", [("fiqa_dev", 500), ("fiqa", 648), ("ecom", 1000)])
def test_public_answer_pairs(key, n):
    data = report(key)
    result = archived.ranking_summary(study, data)
    assert data["summary"] == result
    assert result["full"]["n"] == n
    assert result["same_as_archive"] <= n
    assert len(data["rows"]) == len(data["stages"]) == n
    by_stage = result["stages"]
    for a in study.ARMS:
        counts = by_stage[a]
        metrics = result["full"]["metrics"][a]
        assert counts["top1"]["questions"] == metrics["first"]
        assert counts["top10"]["questions"] == metrics["any"]
        assert counts["top10"]["macro_recall"] == metrics["recall@10"]
        assert counts["top10"]["questions"] <= counts["scored"]["questions"]
        assert counts["union"]["questions"] >= counts["scored"]["questions"]
        assert counts["top10"]["questions"] <= n
    if key == "ecom":
        assert result["held_out"]["n"] == 800
        assert result["slates"] == 0
    elif key == "fiqa_dev":
        assert len(live.sample(data)) == 72
    else:
        assert live.sample(data) == list(range(648))
    groups = audit.describe(data)
    assert groups["judgments"] == sum(len(g) for _, g, _ in data["rows"])
    assert sum(groups["stages"]["local"].values()) == n


def test_comparisons_cannot_relabel_queries_or_reuse_a_different_revision():
    data = report("fiqa")
    data["code"]["mcp/answer_retrieval.py"] = "invalid"
    with pytest.raises(ValueError, match="implementation"):
        archived.ranking_summary(study, data)
    data["rows"][0][1] = ["11111"]
    with pytest.raises(ValueError, match="judgments"):
        study.summary(data)


def test_composed_reader_inputs_must_belong_to_the_pinned_public_corpus():
    q = "How is a moving average calculated?"
    chunks = {f"{i}:0": (f"answer {i}", "") for i in range(3)}
    docs = {
        a: [dict(id=k, title="", content=v[0], score=0.4, chunk=0) for k, v in chunks.items()]
        for a in study.ARMS
    }
    d = citations.verify_documents(q, docs, chunks)
    hits = {a: [[k, 0.4] for k in chunks] for a in study.ARMS}
    rows = {"pairs": [{"id": "A", "digest": d, "hits": hits}]}
    citations.check_inputs(rows, {"A": q}, chunks)
    with pytest.raises(ValueError, match="context"):
        citations.check_inputs(rows, {"A": "other"}, chunks)
    system, body = payload(q, docs["before"], 3)
    kwargs = dict(
        model="test", system=system, max_tokens=220, messages=[{"role": "user", "content": body}]
    )
    public = {v[0] for v in chunks.values()}
    citations.validate_vote(kwargs, q, "test", public)
    with pytest.raises(ValueError, match="Nonpublic"):
        citations.validate_vote(kwargs, q, "test", set())
    with pytest.raises(ValueError, match="payload"):
        citations.validate_vote(kwargs, "Other query", "test", public)
    docs["before"][1]["content"] = "unverified"
    with pytest.raises(ValueError, match="Unexpected reader input"):
        citations.verify_documents(q, docs, chunks)


@pytest.mark.asyncio
async def test_reader_and_listwise_run_share_no_generated_content(monkeypatch):
    import asyncio

    class Ranker:
        reranker = object()
        candidate_handler = AsyncMock()
        search_handler = AsyncMock()
        confirmed_policy_gap = None

        def answer_mode(self, q):
            return "live"

        def ranking_enabled(self):
            return True

        def rank_depth(self, k):
            return k

        def rank_merged(self, query, hits, k):
            return hits[:k]

    kb = Ranker()
    docs = [
        dict(id=f"{j}:0", chunk=0, content=f"answer {j}", title="", score=0.75) for j in range(3)
    ]
    kb.candidate_handler.return_value = docs
    query = "What is a valid account number?"
    chunks = {h["id"]: (h["content"], "") for h in docs}
    query_id = citations.reader.sample()[0][0]
    reply = SimpleNamespace(content=["[3,1,2]"])
    provider = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=reply)))
    fake = AsyncMock(return_value={"inputs": "reader", "arms": {}})
    monkeypatch.setattr(citations.reader, "read_pair", fake)
    gate = asyncio.Lock()
    result = await citations.one(
        0,
        dict.fromkeys(study.ARMS, kb),
        {query_id: query},
        chunks,
        "m",
        {"list": provider},
        gate,
        {v[0] for v in chunks.values()},
    )
    assert result[2] == "live" and result[0]["hits"]["after"][0][0] == "2:0"
    assert not gate.locked()
    provider.messages.create.assert_awaited_once()
    fake.assert_awaited_once()
    expected = payload(query, docs, 10)
    live_result = await live.search(
        kb, provider, "m", gate, query, [h["id"] for h in docs], expected
    )
    assert live_result[0] == "live" and live_result[-1] == [3, 1, 2]
    provider.messages.create.return_value = SimpleNamespace(content=["invalid"])
    degraded = await live.search(kb, provider, "m", gate, query, [h["id"] for h in docs], expected)
    assert degraded[0] == "fallback" and degraded[-1] == []
    assert not gate.locked()
