"""Offline evidence checks for minority intents, fresh holdout and ticket side effects."""

import json
from copy import deepcopy

import pytest

from benchmarks.archives import baseline
from benchmarks.archives import verify_v6_archive as archived
from benchmarks.intent import audit_service_focus as audit
from benchmarks.intent import contact_generalization as extra
from benchmarks.intent import intent_focus as study
from benchmarks.intent.recheck_intent_failures import fingerprint
from benchmarks.retrieval import retrieval_quality as rag
from benchmarks.retrieval import verify_retrieval_service as probes
from benchmarks.service import verify_contact_flow as contact


def read(path):
    return json.loads(path.read_bytes())


def initial():
    return read(study.RECOVERY)


def extension():
    return read(extra.ARCHIVE)


def test_first_paired_run_and_service_classifier_version():
    data = initial()
    assert data["sources"] == baseline.intent_sources() | {"recovery": extra.INITIAL}
    assert extra.initial_digest() == extra.INITIAL
    assert data["results"] == study.summarize(data)
    assert sum(len(g["rows"]) for g in data["splits"].values()) == 2726
    assert data["usage"]["requests"] == data["usage"]["completed"] == 2429
    assert data["results"]["boundaries"]["after"]["correct"] == 64
    main = data["results"]["primary"]
    assert main["size"] == 1022 and main["paired"]["corrected"] == 12
    assert main["paired"]["regressed"] == 1
    for arm, tp, fp, confused in (("before", 16, 8, 24), ("after", 21, 4, 18)):
        label = main["escalation"][arm]
        assert label["tp"] == tp and label["tp"] + label["fn"] == 25
        assert label["fp"] == 1 and main["complaint"][arm]["fp"] == fp
        commerce = main["commerce"][arm]
        assert commerce["query"]["as_request"] + commerce["request"]["as_query"] == confused


def test_extension_keeps_the_first_run_intact_and_separates_new_live_calls():
    source = initial()
    digest = fingerprint(source)
    data = extension()
    result, view = extra.verify_frozen(source, data)
    assert digest == fingerprint(source)
    assert result == data["results"] and result["size"] == 800
    assert result["escalation"]["after"]["tp"] + result["escalation"]["after"]["fn"] == 300
    assert sum(row[2] for row in data["rows"]) == data["usage"]["requests"]
    changes = set(map(tuple, data["priority_changes"]))
    assert len(changes) == 9
    for name, group in source["splits"].items():
        for index, (a, b) in enumerate(
            zip(group["rows"], view["splits"][name]["rows"], strict=True)
        ):
            if (name, index) in changes:
                assert b == [a[0], "escalation", a[2], False, a[4], False, a[-1]]
                assert index in view["splits"][name]["confirm"]
            else:
                assert a == b
    assert extra.EXTRA not in source["splits"]


def test_new_customer_service_examples_are_distinct_from_request_replay():
    data = extension()
    result = audit.audit_extension(initial(), data)
    assert result["priority_replay"]["correct"] == [484, 544]
    live = result["live_by_original_label"]
    assert live["contact_human_agent"]["correct"] == [268, 288]
    assert live["contact_customer_service"]["correct"] == [161, 282]
    assert live["place_order"]["correct"] == [14, 14]
    assert live["change_shipping_address"]["correct"] == [39, 39]
    assert sum(group["total"] for group in live.values()) == 800
    data["results"]["after"]["correct"] += 1
    with pytest.raises(ValueError, match="holdout"):
        audit.audit_extension(initial(), data)


def test_intent_defaults_comparison_reuses_the_same_public_questions_and_model_replies():
    from benchmarks.intent import verify_intent_defaults as defaults

    data = read(defaults.ARCHIVE)
    sample = defaults.minority()
    assert len(sample) == 82 and len({(k, i) for k, i, _ in sample}) == 82
    assert sum(label == "escalation" for _, _, label in sample) == 25
    summary = defaults.summarize_frozen(data)
    assert summary == data["summary"]
    assert data["models"] == [data["model"]]
    for profile in defaults.CONFIGS:
        assert summary[profile]["size"] == 82
        for arm in ("before", "after"):
            for label, total in (("escalation", 25), ("complaint", 57)):
                scores = summary[profile][label][arm]
                assert scores["tp"] + scores["fn"] == total
    row = data["rows"][0]["support"]
    row[2] = not row[2]
    with pytest.raises(ValueError, match="observations"):
        defaults.summarize(data)


@pytest.mark.parametrize(
    "field",
    ["usage", "rows", "confirm", "hash", "version", "digest", "change", "attempt", "consent"],
)
def test_unseen_pair_validation(field):
    source = initial()
    data = extension()
    if field == "usage":
        data["usage"]["completed"] = -1
    if field == "rows":
        data["rows"].pop()
    if field == "confirm":
        data["confirm"].pop()
    if field == "hash":
        data["original"] = "stale"
    if field == "version":
        data["sources"]["extension"] = "stale"
    if field == "digest":
        data["digest"] = "stale"
    if field == "change":
        data["priority_changes"].append(deepcopy(data["priority_changes"][0]))
    if field == "attempt":
        data["rows"][0][2:4] = [False, True]
    if field == "consent":
        data["rows"][0][:2] = ["escalation", "query"]
    with pytest.raises(ValueError):
        extra.verify_frozen(source, data)


def test_live_contact_roundtrip_and_authorization():
    _, view = extra.verify_frozen(initial(), extension())
    evidence = read(study.RECOVERY.with_name("intent_contact_v6.json"))
    assert evidence["code"] == archived.SERVICE
    counts = contact.audit(view, evidence)
    assert counts["new_tickets"] == counts["events"] == counts["cases"] == counts["reused"]
    assert counts["chat_turns"] == 3 * counts["cases"]
    assert len(contact.selected(view)) == counts["cases"]
    for file, focus, n in (("handoff_v6.json", False, 54), ("service_v6.json", True, 72)):
        data = read(study.RECOVERY.with_name(file))
        checked = audit.audit_service(data, focus=focus)
        assert checked["counts"]["total"] == n
        assert checked["counts"]["false_positive"] == checked["counts"]["missed"] == 0


@pytest.mark.parametrize("profile", ["catalog", "passage"])
def test_deployed_retrieval_profiles_reach_the_live_answer_and_cite_the_right_source(profile):
    evidence = read(rag.ARCHIVE / f"service_{profile}.json")
    assert evidence["code"] == archived.SERVICE
    assert evidence["summary"] == probes.describe(evidence)
    assert evidence["summary"]["passed"] == 4
    assert evidence["usage"]["completed"] == evidence["usage"]["requests"]


@pytest.mark.parametrize("initial_run", [True, False])
def test_shipping_usage_actual_dialog_and_independent_evaluation_are_separate(initial_run):
    from benchmarks.shipping import verify_shipping_snapshot as shipping

    path = shipping.REPORT.with_name("shipping_initial_v6.json") if initial_run else shipping.REPORT
    if initial_run:
        assert (
            shipping.file_hash(path)
            == "1d2350d41c97e4329678179c778612f0cc228b673e2a80b5ad213d36018d1ca2"
        )
    evidence = read(path)
    if not initial_run:
        assert archived.verify() == 13
        assert all(obs["code"] == archived.SERVICE for obs in evidence["attempts"])
    (metrics,) = shipping.validate(evidence)
    assert metrics["completed"] == metrics["requests"] > 0
    if initial_run:
        assert metrics["completed"] == 112 and metrics["matched"] == 11
    assert metrics["turns"] == metrics["judged"] == 13
    assert metrics["correct"] == metrics["intents"] == 10
    assert not metrics["failed"]
    final = evidence["attempts"][-1]
    assert not final["isolation_changes"]["business"]
    assert final["chat"][-1]["trace"] == ["intent", "create_ticket"]
    assert final["chat"][-1]["model_requests"] == 0
    assert [t["state"] for t in final["ticket_reads"]] == ["open", "resolved"]
    assert final["evaluation"]["dialogs"][-1]["isolated_ticket_status"] == "open"
    final["evaluation"]["dialogs"][0]["scores"]["overall"] -= 0.1
    with pytest.raises(ValueError, match="score"):
        shipping.validate(evidence)
