"""Recompute public, per-class and side-effect measures from text-free archives."""

import json
import sys

import httpx
import pytest

from benchmarks.intent import audit_service_focus as audit
from benchmarks.intent import intent_focus as intent
from benchmarks.intent import recheck_intent_failures as recheck
from benchmarks.retrieval import benchmark_passage_index as index
from benchmarks.retrieval import rag_latency as rag
from benchmarks.retrieval import verify_rag_repeat as repeat
from benchmarks.retrieval import verify_retrieval_service as service
from benchmarks.service import check_handoff_consent as consent
from benchmarks.service import verify_contact_flow as contact


def read(path):
    return json.loads(path.read_bytes())


@pytest.mark.parametrize("profile", ["catalog", "passage"])
def test_real_database_search_chat_and_citation_probes(profile):
    evidence = read(rag.ARCHIVE / f"service_{profile}.json")
    summary = service.describe(evidence)
    assert summary == evidence["summary"]
    assert summary["passed"] == summary["total"] == 4
    assert len(bytes.fromhex(evidence["code"])) == 32
    assert evidence["usage"]["completed"] == evidence["usage"]["requests"]


def test_service_profiles_are_from_the_same_revision_and_device():
    runs = [read(rag.ARCHIVE / f"service_{name}.json") for name in service.CASES]
    assert len({(r["model"], r["device"], r["code"]) for r in runs}) == 1


def test_public_contact_hypotheses_are_verified_against_real_database_writes():
    source = read(intent.ARCHIVE)
    data = read(contact.REPORT)
    counts = contact.audit(source, data)
    n = sum(len(split["confirm"]) for split in source["splits"].values())
    assert n == counts["cases"] == counts["reused"] == counts["new_tickets"] == counts["events"]
    assert counts["confirmations"] + counts["guidance"] == n
    assert counts["chat_turns"] == 3 * n
    assert data["code"] == read(rag.ARCHIVE / "service_catalog.json")["code"]


@pytest.mark.parametrize("field", ["case", "first", "before_consent", "repeat", "reused", "store"])
def test_contact_confirmation_requires_no_early_write_and_idempotent_confirmation(field):
    source = read(intent.ARCHIVE)
    data = read(contact.REPORT)
    if field == "store":
        data["store"][1] += 1
    elif field == "case":
        data["rows"][0]["case"] = data["rows"][1]["case"]
    elif field == "first":
        data["rows"][0]["first"] = "create_ticket"
    elif field == "reused":
        data["rows"][0][field] = False
    else:
        data["rows"][0][field] = [2, 2]
    with pytest.raises(ValueError):
        contact.audit(source, data)


def test_failed_intents_are_separately_rechecked_without_hash_or_sample_drift():
    data = read(intent.ARCHIVE)
    retry = read(recheck.ARCHIVE)
    key = recheck.fingerprint(data)
    failures = recheck.failures(data)
    assert len(failures) == len(retry["rows"]) == retry["usage"]["requests"]
    assert failures and len(failures) == len(set(failures))
    updated = recheck.replay(data, retry)
    assert key == recheck.fingerprint(data)
    assert set(recheck.failures(updated)) <= set(failures)
    for name, group in data["splits"].items():
        for position, row in enumerate(group["rows"]):
            if (name, position) not in failures:
                assert updated["splits"][name]["rows"][position] == row
    assert recheck.report(data, retry)["remaining_failures"] == len(recheck.failures(updated))


@pytest.mark.parametrize(
    "field", ["missing", "order", "calls", "model", "hash", "confirm", "shortcut"]
)
def test_retries_reject_changes_to_the_original_protocol(field):
    data = read(intent.ARCHIVE)
    retry = read(recheck.ARCHIVE)
    if field == "missing":
        retry["rows"].pop()
    elif field == "order":
        retry["rows"].reverse()
    elif field == "calls":
        retry["usage"]["requests"] -= 1
    elif field == "model":
        retry["models"] = ["other"]
    elif field == "hash":
        retry["original"] = "0" * 64
    elif field == "shortcut":
        retry["rows"][0][2][3] = not retry["rows"][0][2][3]
    else:
        retry["rows"][0][3] = not retry["rows"][0][3]
    with pytest.raises(ValueError):
        recheck.replay(data, retry)


def test_smoke_timeout_keeps_search_without_credit_for_a_missing_reply(tmp_path, monkeypatch):
    sample = read(rag.v4.ARCHIVE / "service_passage.json")
    title, *_ = service.CASES["passage"][3]
    search = dict(results=[dict(title=title)], reranked=True)
    request = httpx.Request("POST", "http://test/chat")
    error = httpx.Response(504, request=request)
    row = service.inspect_case("passage", 3, search, error)
    assert row["top1"] and row["reranked"] and not row["fact"] and not row["healthy"]
    sample["rows"][3] = row
    sample["chat_timeouts"] = [3]
    sample["summary"] = service.describe(sample)
    assert sample["summary"]["passed"] == 3
    (tmp_path / "service_passage.json").write_text(json.dumps(sample))
    monkeypatch.setattr(sys, "argv", ["check", "--profile", "passage", "--folder", str(tmp_path)])
    assert service.main() == 1
    for invalid in ([0], [3, 3], [False], [4]):
        with pytest.raises(ValueError, match="Invalid timeout evidence"):
            service.describe(sample | {"chat_timeouts": invalid})
    with pytest.raises(httpx.HTTPStatusError):
        service.inspect_case("passage", 3, search, httpx.Response(401, request=request))


def test_successful_chat_requires_the_fact_the_citation_and_no_distractor():
    title, _, _, correct, wrong = service.CASES["catalog"][0]
    search = dict(results=[dict(title=title)], reranked=True)
    body = dict(
        response=correct,
        sources=[dict(title=title)],
        knowledge_used=True,
        escalated=False,
        ticket_id=None,
        mode="live",
        degraded=False,
    )
    for change, field in (
        ({}, None),
        ({"response": correct + " or " + wrong}, "fact"),
        ({"sources": []}, "citation"),
        ({"ticket_id": "unexpected"}, "no_ticket"),
        ({"degraded": True}, "healthy"),
    ):
        chat = httpx.Response(200, request=httpx.Request("POST", "http://test"), json=body | change)
        row = service.inspect_case("catalog", 0, search, chat)
        assert [key for key in row if key != "case" and not row[key]] == ([field] if field else [])


@pytest.mark.parametrize("name", ["ecom", "fiqa"])
def test_new_process_repeats_the_full_search_with_independent_timings(name):
    original = read(rag.ARCHIVE / f"{name}.json")
    record = read(repeat.REPORT)[name]
    timing = repeat.verify(original, record)
    assert timing["p50_reduction_ci95_pct"][0] > 0
    restored = repeat.restore(original, record)
    assert repeat.compact(original, restored) == record
    with pytest.raises(ValueError, match="Invalid changed index"):
        repeat.verify(original, record | {"changes": [[-1, [], {}]]})
    with pytest.raises(ValueError, match="Missing changed proof"):
        repeat.verify(original, record | {"changes": [[0, [], {}]]})
    with pytest.raises(ValueError, match="Copied timing"):
        repeat.verify(original, record | {"latency_us": original["latency_us"]})
    with pytest.raises(ValueError, match="separate run"):
        repeat.verify(original, record | {"started": original["started"]})
    with pytest.raises(ValueError, match="Different reference"):
        repeat.verify(original, record | {"anchor": "f" * 64})
    record["latency_us"]["before"][0] = -1
    with pytest.raises(ValueError):
        repeat.verify(original, record)


def test_all_dev_queries_have_identical_bm25_ranks_and_scores():
    data = read(index.REPORT)
    assert index.verify(data)["rows"] == 115371
    assert len(data["latency_us"]["after"]) == 500
    data["proofs"]["after"] = "0" * 64
    with pytest.raises(ValueError, match="ordered BM25"):
        index.verify(data)


def test_class_measures_include_false_positives_and_undefined_denominators():
    data = intent.metrics(["a", "b", "a", "b"], ["a", "a", "b", "a"], "a")
    assert data == dict(tp=1, fp=2, fn=1, precision=1 / 3, recall=1 / 2, f1=2 / 5)
    assert intent.metrics(["a"], ["b"], "other") == dict(
        tp=0, fp=0, fn=0, precision=0, recall=0, f1=0
    )


def test_side_effect_and_provider_recovery_are_scored_separately():
    control = read(audit.DIRECT)
    full = read(audit.SERVICE)
    recovered = read(audit.RECOVERY)
    assert audit.audit_service(control, focus=False)["counts"]["passed"] == 54
    assert audit.audit_service(full, focus=True)["counts"] == {
        "total": 72,
        "tickets": 9,
        "events": 9,
        "passed": 71,
        "false_positive": 0,
        "missed": 0,
        "labels_correct": 72,
    }
    assert consent.degraded_cases(full, focus=True) == {"decline-04"}
    assert audit.audit_retry(full, recovered)["passed"] == 1
    with pytest.raises(ValueError):
        consent.validate(recovered, focus=True)
    with pytest.raises(ValueError):
        consent.validate(recovered, focus=True, only={"unknown"})
    with pytest.raises(ValueError, match="No degraded"):
        consent.degraded_cases(control)
    recovered["live"]["model"] = "different"
    with pytest.raises(ValueError, match="Unhealthy retry"):
        audit.audit_retry(full, recovered)


@pytest.mark.parametrize("field", ["vote", "committed", "degraded", "request", "case"])
def test_service_consistency_includes_confirmations(field):
    full = read(audit.SERVICE)
    item = next(r for r in full["rows"] if r["confirmation"])
    if field == "vote":
        item["confirmation"] = False
    elif field == "committed":
        item["committed"] = True
    elif field == "degraded":
        item["degraded"] = True
    elif field == "case":
        item["case"] = "other-01"
    elif field == "request":
        item["requests"] += 1
        full["live"]["requests"] += 1
    with pytest.raises(ValueError):
        audit.audit_service(full, focus=True)


def test_v5_live_input_counts_and_replay():
    data = read(intent.ARCHIVE)
    # Historical V5 was taken on a different classifier. Pin its complete
    # evidence and verify current code separately in the V6 replay.
    assert intent.file_hash(intent.ARCHIVE) == intent.V5_DIGEST
    report = intent.summarize(data)
    assert report == data["results"]
    for name, n in {
        "primary": 1022,
        "deduplicated": 1017,
        "transfer": 540,
        "boundaries": 64,
        intent.FOCUS: 500,
    }.items():
        group = report[name]
        assert group["size"] == n
        assert group["after"]["calls"] <= group["before"]["calls"]
    assert report["boundaries"]["after"]["correct"] == 64
    for name, names in (
        ("primary", intent.SPLITS),
        ("transfer", intent.TRANSFER),
        (intent.FOCUS, (intent.FOCUS,)),
    ):
        group = report[name]
        details = audit.examine(data["splits"], names)
        assert details["all"]["paired"] == group["paired"]
        assert details["all"]["n"] == details["without_provider_failures"]["n"] + sum(
            details["failures"].values()
        )
        for label in intent.LABELS:
            old = group[label]["before"]
            new = group[label]["after"]
            assert old["tp"] + old["fn"] == new["tp"] + new["fn"]
            assert sum(details["misses"][label].values()) == new["fn"]
            if name == intent.FOCUS:
                assert new["tp"] + new["fn"] == 100
        assert group["after"]["correct"] >= group["before"]["correct"]


@pytest.mark.parametrize(
    "field",
    ["authorization", "usage", "unknown", "bypass", "new-call", "scope", "source", "omission"],
)
def test_intent_archive_detects_mislabeled_or_incomplete_pairs(field):
    data = read(intent.ARCHIVE)
    sample = data["splits"][intent.FOCUS]
    row = sample["rows"][sample["confirm"][0]]
    if field == "authorization":
        sample["confirm"] = []
    elif field == "usage":
        data["usage"]["completed"] -= 1
    elif field == "bypass":
        row[1] = "query"
    elif field == "new-call":
        row[2:4] = [False, True]
    elif field == "unknown":
        row[0] = "unknown"
    elif field == "scope":
        sample["gold"][0] = "feedback"
    elif field == "source":
        data["sources"]["service"] = "x"
    elif field == "omission":
        sample["rows"].pop()
    with pytest.raises(ValueError):
        audit.validate_v5(data)


@pytest.mark.parametrize("name", ["fiqa", "ecom"])
def test_every_reranker_score_and_result_remains_the_same(name):
    data = read(rag.ARCHIVE / f"{name}.json")
    summary = repeat.checked_summary(rag, data)
    assert summary == data["summary"]
    assert summary["same_top10"] == summary["n"] == rag.base.EXPECTED_ROWS[name]
    assert all(summary["scores"][k] == summary["scores"]["before"] for k in rag.STAGES)
    timing = summary["timing"]
    assert timing["p50_reduction_ci95_pct"][0] > 0
    assert timing["after"]["p95_ms"] < timing["before"]["p95_ms"]


@pytest.mark.parametrize(
    "field",
    ["proof", "ranking", "judgment", "missing", "duplicate", "latency", "stage", "fallback"],
)
def test_rag_archive_rejects_quality_or_measurement_drift(field):
    data = read(rag.ARCHIVE / "ecom.json")
    if field == "proof":
        data["proofs"][rag.HOST][0] = "f" * 64
    elif field == "ranking":
        data["rows"][0][2]["after"].reverse()
    elif field == "judgment":
        data["rows"][0][1] = []
    elif field == "missing":
        data["rows"].pop()
    elif field == "duplicate":
        data["rows"][0][2] = dict.fromkeys(rag.STAGES, ["1", "1"])
    elif field == "latency":
        data["latency_us"]["after"].pop()
    elif field == "stage":
        data["latency_us"][rag.HOST][0] = -1
    elif field == "fallback":
        data["fallbacks"]["before"].append(data["rows"][0][0])
    with pytest.raises(ValueError):
        rag.validate(data, rag.reference("ecom"))
