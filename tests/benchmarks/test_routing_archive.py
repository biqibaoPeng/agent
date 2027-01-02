"""Offline checks for the retrieval-route audit. These tests spend no model calls."""

import json
from copy import deepcopy
from hashlib import sha256

import pytest

from benchmarks.routing import audit_route_transfer as transfer
from benchmarks.routing import check_routing_controls as controls
from benchmarks.routing import report_routing as report
from benchmarks.routing import verify_routing as verify
from benchmarks.routing.benchmark_routing import ARMS, SUITES, cases_for


async def test_cache_preserves_valid_original_hits_when_optional_calls_are_unavailable():
    from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
    from echomind.retrieval.knowledge_base import KnowledgeBase

    with isolated_chroma() as db:
        kb = KnowledgeBase(client=db, local=True)
        try:
            sample = [("refund", "退款审核要多久", ["退款政策"]), ("empty", "怎样办理护照", [])]
            report = await transfer.compare_tools(kb, sample)
            assert report["top3"] == report["rejected"] == 1
            assert report["cache_hits"] == 2
            assert report["correct_direct"] == report["direct"]
            kb.add_documents([{"title": "新增", "content": "店铺营业时间为早上九点。"}])
            with pytest.raises(ValueError, match="corpus"):
                await transfer.compare_tools(kb, sample)
        finally:
            kb.close()


def test_second_control_trial_retains_failing_followup():
    path = verify.ARCHIVE / "controls_second.json"
    if not path.exists():
        pytest.skip("Development image without archive")
    archive = json.loads(path.read_bytes())
    result = controls.validate(archive)
    assert result["failures"] == [["full", "followup"]]
    assert result["full"] == {"requests": 24, "completed": 23, "writes": 1}
    assert result["adaptive"] == {"requests": 21, "completed": 21, "writes": 1}
    assert archive["results"]["followup"]["full"]["degraded"]
    assert archive["results"]["followup"]["full"]["sources"] == ["退款政策"]


def test_first_service_trial_remains_blocked_even_though_it_reduced_requests():
    path = verify.ARCHIVE / "attempt1"
    if not path.exists():
        pytest.skip("Development image without archive")
    results = verify.verify_folder(path)
    assert results["faq"]["quality_gate"] and results["faq"]["cost_gate"]
    unseen = results["unseen"]
    assert unseen["cost_gate"] and not unseen["quality_gate"]
    assert (unseen["full"]["http_errors"], unseen["adaptive"]["http_errors"]) == (7, 0)
    assert (unseen["full"]["writes"], unseen["adaptive"]["writes"]) == (1, 3)
    with pytest.raises(ValueError, match="Quality"):
        verify.verify_folder(path, enforce=True)
    assert (
        sha256(report.render(path).encode()).hexdigest()
        == "0c0aab0d5b4f0c25a245fbde70218f40e13a1d9d4004e336e38fdb99a831dabb"
    )


def test_second_service_control_blocked_on_deadlines_despite_no_unwanted_writes():
    path = verify.ARCHIVE / "controls_attempt2.json"
    if not path.exists():
        pytest.skip("Development image without archive")
    archive = json.loads(path.read_bytes())
    checks = controls.validate(archive)
    assert checks["failures"] == [["adaptive", "address"], ["adaptive", "urgent"]]
    assert checks["full"] == {"requests": 24, "completed": 24, "writes": 1}
    assert checks["adaptive"] == {"requests": 20, "completed": 18, "writes": 1}


def test_budget_audit_uses_complete_full_routes_without_hiding_coverage():
    if not (verify.ARCHIVE / "attempt1").exists():
        pytest.skip("Development image without archive")
    earlier = report.budget_audit(verify.ARCHIVE)
    first = report.budget_audit(verify.ARCHIVE / "attempt1")
    assert earlier["full_count"] == first["full_count"] == 72
    assert (earlier["eligible"], first["eligible"]) == (65, 57)
    assert first["failed_intents_either_arm"] == first["also_failed_rewrite"] == 7
    assert earlier["cutoffs_ms"][22_500]["optional_over_limit"] == 2
    assert first["cutoffs_ms"][22_500]["optional_over_limit"] == 4
    assert first["cutoffs_ms"][30_000] == {"optional_over_limit": 1, "other_over_reserve": 2}


@pytest.mark.parametrize(
    "case,fragments",
    [
        (
            "refund-01",
            ["提交退款申请", "retrieval_direct", "引用《退款政策》", "evidence_supported"],
        ),
        ("delivery-02", ["retrieval_budget_rerank", "未完成", "降级", "意外写入"]),
        ("member-06", ["依据不足", "evidence_insufficient", "意外写入"]),
        ("account-r3", ["账户", "意外写入", "转人工", "未完成"]),
    ],
)
def test_redacted_case_replay_explains_cost_and_failures(case, fragments):
    path = verify.ARCHIVE / "attempt1"
    if not path.exists():
        pytest.skip("Development image without archive")
    output = report.render_case(path, case)
    assert all(fragment in output for fragment in fragments)
    assert "完整组" in output and "自适应组" in output
    assert "review" not in output and "answer_sha256" not in output


def test_redacted_case_replay_never_accepts_a_filename(monkeypatch):
    monkeypatch.setattr(report, "verify_folder", lambda folder: None)
    with pytest.raises(ValueError, match="Unknown frozen case"):
        report.render_case(None, "../faq.jsonl")


def test_answer_outage_cannot_be_disguised_as_a_success_or_ticket():
    path = verify.ARCHIVE / "attempt1" / "unseen.json"
    if not path.exists():
        pytest.skip("Development image without archive")
    question = "account-r3"
    row = next(r for r in json.loads(path.read_bytes())["rows"] if r["id"] == question)
    case = next(c for c in cases_for("unseen") if c["id"] == question)
    outage = deepcopy(row["adaptive"])
    outage["trace"].append("answer_unavailable")
    with pytest.raises(ValueError, match="no-answer"):
        verify.check_item("adaptive", outage, case)
    outage["trace"].remove("create_ticket")
    outage["usage"]["writes"] = 0
    outage["escalated"] = False
    verify.check_item("adaptive", outage, case)
    for key, value in [("agents", ["general"]), ("degraded", False), ("sources", ["资料"])]:
        with pytest.raises(ValueError, match="no-answer"):
            verify.check_item("adaptive", {**outage, key: value}, case)
    outage["trace"].append("retrieval_provider_fallback")
    with pytest.raises(ValueError, match="provider fallback"):
        verify.check_item("adaptive", outage, case)


def test_injected_stalls_detect_writes_and_cancellation_at_the_wrong_stage():
    from benchmarks.routing.check_routing_timeouts import ARCHIVE, validate

    if not ARCHIVE.exists():
        pytest.skip("Development image without archive")
    record = json.loads(ARCHIVE.read_bytes())
    statuses = validate(record)
    initial = json.loads(ARCHIVE.with_name("timeout_before_format.json").read_bytes())
    first = json.loads(ARCHIVE.with_name("timeout_attempt1.json").read_bytes())
    second = json.loads(ARCHIVE.with_name("timeout_attempt2.json").read_bytes())
    assert len({first["code"], second["code"], record["code"]}) == 3
    assert validate(first) == validate(initial) == validate(second)
    assert record["seconds"] == 45
    assert statuses["auto"]["answer"] == statuses["full"]["answer"] == 504
    for arm in ("auto", "full"):
        assert statuses[arm]["paced"] == 200
        for name in first[arm]:
            result = record[arm][name]
            assert {**initial[arm][name], "ms": result["ms"]} == result
            assert {**first[arm][name], "ms": result["ms"]} == result
            assert {**second[arm][name], "ms": result["ms"]} == result
    for phase in ("intent", "rewrite", "rank"):
        assert statuses["full"][phase] == 504 and statuses["auto"][phase] == 200
    for key, reason in [("parallel", "cancel"), ("rank", "side effect")]:
        path = ARCHIVE.with_name(f"timeout_pilot_{key}.json")
        with pytest.raises(ValueError, match=reason):
            validate(json.loads(path.read_bytes()))
    wrong = deepcopy(record)
    wrong["auto"]["intent"]["ms"] = 40
    with pytest.raises(ValueError, match="deadline"):
        validate(wrong)
    wrong = deepcopy(record)
    wrong["auto"]["rewrite"]["degraded"] = False
    with pytest.raises(ValueError, match="degradation"):
        validate(wrong)
    wrong = deepcopy(record)
    wrong["auto"]["rank"]["calls"].append("answer")
    with pytest.raises(ValueError, match="duplicate"):
        validate(wrong)
    wrong = deepcopy(record)
    wrong["auto"]["paced"]["ms"] = 2000
    with pytest.raises(ValueError, match="paced"):
        validate(wrong)
    wrong = deepcopy(record)
    del wrong["auto"]["paced"]
    with pytest.raises(ValueError, match="Missing case"):
        validate(wrong)


def test_transfer_counts_chunk_slots_and_out_of_scope_separately():
    cases = {"rows": [["pos", ["a"], {}], ["empty", [], {}], ["miss", ["b"], {}], ["neg", [], {}]]}
    rows = [
        ["pos", ["c", "c", "a"], 0.8],
        ["empty", [], 0],
        ["miss", ["a", "c"], 0.3],
        ["neg", ["e"], 0.9],
    ]
    stats = transfer.summarize(rows, cases)
    assert stats["selected"] == {
        "n": 2,
        "positive": 1,
        "negative": 1,
        "hit_1": 0,
        "hit_3": 1,
        "negative_nonempty": 1,
    }
    assert stats["deferred"]["negative_nonempty"] == 0
    with pytest.raises(ValueError, match="Mismatched"):
        transfer.summarize(rows[::-1], cases)
    with pytest.raises(ValueError, match="empty"):
        transfer.summarize([rows[0], ["empty", [], 1], *rows[2:]], cases)
    with pytest.raises(ValueError, match="support"):
        transfer.summarize([["pos", ["d"], float("nan")], *rows[1:]], cases)
    with pytest.raises(ValueError):
        transfer.summarize(rows[0:-1], cases)


def test_tables_distinguish_infrastructure_from_business_and_cost():
    a = {
        "fact": True,
        "expected_source": True,
        "degraded": False,
        "escalated": False,
        "sources": ["refund"],
        "mode": "live",
        "usage": {"requests": 4, "completed": 3},
        "steps": [{"phase": "rank", "completed": False, "ms": 3000}],
        "trace": [],
        "failures": {"incomplete_or_unavailable": 1},
        "latency_ms": 12221,
    }
    b = {
        **a,
        "usage": {"requests": 2, "completed": 2},
        "steps": [],
        "failures": {},
        "trace": [verify.DIRECT],
        "latency_ms": 7100,
    }
    row = {"id": "example", "abstain": False, "full": a, "adaptive": b}
    assert report.answer_code(row, "full") == "通过"
    assert report.calls(row, "full") == "3/4"
    assert "rank" in report.failure_table({"rows": [row]})[-1]
    assert verify.savings_interval([row], repeats=100) == [0.5, 0.5]
    a["degraded"] = True
    assert report.answer_code(row, "full") == "降级"
    b["expected_source"] = False
    assert report.answer_code(row, "adaptive") == "缺目标来源"
    b["fact"] = False
    assert not verify.passed(row, "adaptive")
    b.update(abstained=True, sources=[])
    row["abstain"] = True
    assert verify.passed(row, "adaptive")
    b["sources"] = ["unrelated"]
    assert report.answer_code(row, "adaptive") == "误附来源"


def test_private_review_verifies_all_marks_before_discarding(tmp_path, monkeypatch):
    raw = "资料不足，无法确认。"
    item = {
        "answer_sha256": sha256(raw.encode()).hexdigest(),
        "sources": [],
        "abstained": True,
        "expected_source": False,
        "fact": False,
    }
    case = {"id": "case", "pattern": "", "title": ""}
    row = {"id": "case", **{a: dict(item) for a in ARMS}}
    monkeypatch.setattr(report, "cases_for", lambda suite: [case])
    entry = {"signature": "local-only", "id": "case", **{a: dict(item, review=raw) for a in ARMS}}
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps(entry), encoding="utf8")
    report.review_local(tmp_path, "test", {"rows": [row]})
    row["adaptive"]["abstained"] = False
    with pytest.raises(ValueError, match="Projection"):
        report.review_local(tmp_path, "test", {"rows": [row]})
    entry["adaptive"]["abstained"] = False
    path.write_text(json.dumps(entry), encoding="utf8")
    with pytest.raises(ValueError, match="Text marks"):
        report.review_local(tmp_path, "test", {"rows": [row]})
    entry["adaptive"]["review"] = "changed answer"
    path.write_text(json.dumps(entry), encoding="utf8")
    with pytest.raises(ValueError, match="digest"):
        report.review_local(tmp_path, "test", {"rows": [row]})


@pytest.mark.parametrize("name", transfer.SIZES)
def test_reproduce_transfer_results_without_external_indexes(name):
    path = transfer.ARCHIVE / f"transfer_{name}.json"
    if not path.exists():
        pytest.skip("Development image without archive")
    archive = json.loads(path.read_bytes())
    stats = transfer.validate(archive, name)
    assert sum(s["n"] for s in stats.values()) == transfer.SIZES[name]
    archive["metrics"]["selected"]["n"] += 1
    with pytest.raises(ValueError, match="reconcile"):
        transfer.validate(archive, name)


def test_published_live_report_rejects_cost_drift_and_hidden_failure():
    if not (verify.ARCHIVE / "unseen.json").exists():
        pytest.skip("Development image without archive")
    results = verify.verify_folder(verify.ARCHIVE, enforce=True)
    for suite in SUITES:
        totals = results[suite]
        for arm in ARMS:
            assert sum(totals[arm]["phases"].values()) == totals[arm]["requests"]
        data = json.loads((verify.ARCHIVE / f"{suite}.json").read_bytes())
        case = cases_for(suite)[0]
        changed = deepcopy(data["rows"][0]["full"])
        changed["usage"]["requests"] += 1
        with pytest.raises(ValueError, match="durations"):
            verify.check_item("full", changed, case)
        data["rows"][0]["first"] = "adaptive"
        with pytest.raises(ValueError, match="alternating"):
            verify.verify(data, suite)
    assert (
        sha256(report.render(verify.ARCHIVE).encode()).hexdigest()
        == "16b370e5f34c67ac3ae47b5bc947787ab32a15156cc21121f97af694857968df"
    )


def test_sensitivity_is_extra_not_a_filter_on_primary_metrics():
    if not (verify.ARCHIVE / "unseen.json").exists():
        pytest.skip("Development image without archive")
    for suite, expected, size in [("faq", (44, [163, 103]), 48), ("unseen", (22, [80, 55]), 24)]:
        rows = json.loads((verify.ARCHIVE / f"{suite}.json").read_bytes())["rows"]
        before = deepcopy(rows)
        assert report.sensitivity(rows) == expected
        assert sum(line.startswith("| ") for line in report.by_domain(rows)) == 8
        assert ("0.03125" if suite == "faq" else "0.21875") in "\n".join(report.by_domain(rows))
        assert rows == before and len(rows) == size
        rows[0]["id"] = "unknown-01"
        with pytest.raises(ValueError, match="domain"):
            report.by_domain(rows)


def test_budget_and_writes_cannot_be_hidden_in_archived_chat():
    path = verify.ARCHIVE / "faq.json"
    if not path.exists():
        pytest.skip("Development image without archive")
    row = json.loads(path.read_bytes())["rows"][0]
    case = cases_for("faq")[0]
    changed = deepcopy(row["full"])
    changed["usage"]["writes"] += 1
    with pytest.raises(ValueError, match="ticket write"):
        verify.check_item("full", changed, case)
    changed = deepcopy(row["full"])
    changed["trace"].append("retrieval_budget_rewrite")
    with pytest.raises(ValueError, match="budget"):
        verify.check_item("adaptive", changed, case)
    changed["degraded"] = True
    with pytest.raises(ValueError, match="phase"):
        verify.check_item("adaptive", changed, case)
    changed = deepcopy(row["adaptive"])
    changed["trace"].append("retrieval_budget_intent")
    changed["degraded"] = True
    with pytest.raises(ValueError, match="budget"):
        verify.check_item("adaptive", changed, case)
