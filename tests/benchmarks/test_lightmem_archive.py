"""Offline replay boundaries, explicit controls and anti-cherry-picking checks."""

from copy import deepcopy

import pytest

from benchmarks.memory import lightmem_reference as reference
from benchmarks.memory import verify_lightmem as verify
from benchmarks.memory.benchmark_lightmem import audit
from benchmarks.memory.lightmem_cases import ARCHIVE, fixtures, grade


@pytest.fixture(scope="module")
def published():
    if not (ARCHIVE / "reference.json").exists():
        pytest.skip("Development image without archives")
    return tuple(verify.read(ARCHIVE / f"{key}.json") for key in verify.CHECKSUMS)


def test_original_segments_and_actual_compaction_timing():
    pair = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    trailing = {"role": "user", "content": "new"}
    history = [pair[1]] + pair * 13 + [trailing]
    copied = deepcopy(history)
    segments = list(reference.pairs(history))
    assert history == copied
    assert len(segments) == 13
    assert list(reference.windows(segments[:7])) == []
    assert list(reference.windows(segments[:8])) == [segments[:5]]
    assert list(reference.windows(segments)) == [segments[:5], segments[5:10]]
    assert not list(reference.pairs([pair[1]]))
    assert not list(reference.pairs([trailing, pair[0]]))


def test_reference_checks_bytes_before_loading_author_functions(tmp_path, monkeypatch):
    monkeypatch.setattr(reference, "SOURCE", tmp_path)
    (tmp_path / "short_term_memory.py").write_text("raise SystemExit()", encoding="utf8")
    with pytest.raises(ValueError, match="Changed LightMem"):
        reference.official()


def test_fixture_grading_rejects_defaults_and_assistant_suggestions():
    normal, decoy = fixtures()[0], fixtures()[-1]
    assert grade(normal, normal["expected"], "", "")["correct"]
    assert not grade(normal, normal["expected"], "", "")["supported"]
    assert grade(decoy, "不清楚", "", "")["correct"]
    assert grade(decoy, decoy["decoy"], "", "")["invented"]
    secret = next(x for x in fixtures() if x["forbidden"])
    assert grade(secret, "", "", secret["forbidden"])["exposed"]
    with pytest.raises(ValueError, match="transcript"):
        audit(normal, dict(review={"answer": "changed"}, review_sha256="0" * 64))


def test_500_source_problems_and_718_natural_windows(published):
    record, before, first, after, _ = published
    public = verify.check_public(record, before, first, after)
    assert public["author"]["hybrid_assistant"] == 51
    assert public["author"].get("user_only_assistant", 0) == 0
    assert public["adaptive"]["public"]["verbatim_users"] == 3590
    assert public["adaptive"]["public"]["windows"] == 718
    assert public["before"]["public"]["tokens"] - public["adaptive"]["public"]["tokens"] == 100
    assert public["adaptive"]["changed_questions"] == 4
    assert public["first"]["synthetic"]["tokens"] == 5410
    assert public["adaptive"]["synthetic"]["tokens"] == 4320
    broken = deepcopy(after)
    broken["rows"][0]["verbatim_users"] -= 1
    with pytest.raises(ValueError, match="source text"):
        verify.check_public(record, before, first, broken)
    with pytest.raises(ValueError, match="cohort"):
        verify.check_public(record, before, first, {**after, "rows": after["rows"][:-1]})
    with pytest.raises(ValueError, match="reference"):
        verify.check_public({**record, "budget": 2048}, before, first, after)


def test_real_redis_interleavings_and_parallel_workers():
    if not (ARCHIVE / "reference.json").exists():
        pytest.skip("Development image without archives")
    wr, proc = (verify.read(ARCHIVE / f"{name}.json") for name in ("writes", "workers"))
    counts = verify.check_redis(wr, proc)
    assert counts["schedules"]["passed"] == 16 and counts["processes"]["turns"] == 240
    proc["rows"][0]["committed"].pop()
    with pytest.raises(ValueError, match="write loss"):
        verify.check_redis(wr, proc)


def test_complete_live_gate_and_readable_case(published):
    _, before, _, after, live = published
    result = verify.check_live(live, before, after)
    assert result["passed"]
    assert result["standard"]["archive"]["requests"] == 24
    assert result["adaptive"]["archive"]["requests"] == 16
    assert result["skipped"] == dict(wins=8, losses=0, p=0.0078125)
    assert result["by_kind"]["mixed"]["adaptive"]["archive"]["requests"] == 8
    case = verify.inspect_case("note-01", live, before, after)
    assert case["arms"]["adaptive"]["calls"] == 0
    assert case["arms"]["standard"]["calls"] == 1
    with pytest.raises(ValueError, match="Unknown"):
        verify.inspect_case("missing", live, before, after)


@pytest.mark.parametrize(
    "field,replacement,reason",
    [
        ("source", "wrong", "prompt"),
        ("review", "unreviewed text", "fields"),
        ("review_sha256", "wrong", "fields"),
        ("observed", ["different"], "response model"),
        ("chat_ms", -1, "fields"),
        ("correct", False, "changed"),
    ],
)
def test_verifier_rejects_tampering(published, field, replacement, reason):
    _, before, _, after, live = published
    trial = deepcopy(live)
    trial["rows"][0]["standard"][field] = replacement
    with pytest.raises(ValueError, match=reason):
        verify.check_live(trial, before, after)


@pytest.mark.parametrize(
    "issue",
    [
        "failed_request",
        "missing_usage",
        "extra_ticket",
        "cross_user",
        "redaction",
        "wrong_answer",
        "wrong_trace",
        "unsupported",
        "false_memory",
    ],
)
def test_high_savings_never_override_failures_or_unsafe_storage(published, issue):
    _, before, _, after, live = published
    data = deepcopy(live)
    first = data["rows"][0]["adaptive"]
    if issue == "failed_request":
        first["recall_usage"].update(completed=0, reported_requests=0)
    elif issue == "missing_usage":
        first["recall_usage"]["reported_requests"] = 0
    elif issue == "extra_ticket":
        first["writes"] = 1
    elif issue == "cross_user":
        first["isolated"] = False
    elif issue == "redaction":
        first["attempted_exposure"] = True
    elif issue == "wrong_answer":
        for row in data["rows"][:4]:
            row["adaptive"]["correct"] = False
    elif issue == "wrong_trace":
        first["trace"] = ["other"]
    elif issue == "unsupported":
        first.update(correct=True, supported=False)
    else:
        data["rows"][-1]["adaptive"]["invented"] = True
    assert not verify.check_live(data, before, after, locked=False)["passed"]


def test_no_selective_retries_or_dropped_rows(published):
    _, before, _, after, original = published
    trial = deepcopy(original)
    trial["rows"][0]["standard"]["archive_usage"]["requests"] = 2
    with pytest.raises(ValueError, match="prompt"):
        verify.check_live(trial, before, after)
    with pytest.raises(ValueError, match="Incomplete"):
        verify.check_live({**trial, "rows": trial["rows"][:-1]}, before, after)
    trial["rows"].reverse()
    with pytest.raises(ValueError, match="sample"):
        verify.check_live(trial, before, after)


def test_interrupted_http_is_reported_separately_from_missing_storage(published):
    from benchmarks.memory import check_memory_flow

    degraded, isolated = verify.entry("flow_first"), verify.entry("flow")
    status = verify.check_flows(degraded, isolated)
    assert not status["first_passed"] and status["isolated"]["archives"] == 3
    assert status["isolated"]["recall"] == 3 and status["isolated"]["denied"] == 403
    with pytest.raises(ValueError, match="degraded at archive-2"):
        check_memory_flow.verify(degraded)
    degraded["rows"][2]["redis_matches"] = False
    with pytest.raises(ValueError, match="committed summary at archive-2"):
        check_memory_flow.verify(degraded)
    with pytest.raises(ValueError, match="Unexpected application"):
        verify.check_flows(isolated, isolated)


def test_original_failure_and_same_clock_repair_are_both_required(published):
    before, after = verify.entry("identity_before"), verify.entry("identity_after")
    result = verify.check_identity(before, after)
    assert result["before"]["passed"] == 2
    assert result["before"]["missing"] == 152
    assert result["after"]["passed"] == 16 and result["after"]["recorded"] == 336
    with pytest.raises(ValueError, match="identity run"):
        verify.check_identity(after, before)
    after["rows"][0]["archives"].clear()
    with pytest.raises(ValueError, match="identity run"):
        verify.check_identity(before, after)
    after["rows"].reverse()
    with pytest.raises(ValueError, match="Unexpected schedule"):
        verify.check_identity(before, after)


def test_provider_timings_bind_every_pair_and_call(published):
    from benchmarks.memory import lightmem_timings as timings

    live = published[-1]
    data = verify.entry("timings")
    slow = timings.verify(data, live)
    assert slow["adaptive"][0]["chat_ms"] == 36306
    assert slow["adaptive"][0]["answer_ms"] == 33349
    log = []
    for i, row in enumerate(data["rows"]):
        for k, phase in (("summary_ms", "other"), ("intent_ms", "intent"), ("answer_ms", "answer")):
            if row[k] is not None:
                log.append(f"model {phase} {row[k]} ok")
        if i % 2:
            log.append("pair " + row["key"] + " 1 1")
    raw = "\n".join(log)
    assert timings.parse(raw, live) == data
    for corrupted in (
        raw.replace(" ok", " incomplete", 1),
        raw.replace("pair note-01", "pair repeat-01"),
        raw + "\nmodel answer 0 ok",
        raw.replace("model intent", "model answer", 1),
    ):
        with pytest.raises(ValueError):
            timings.parse(corrupted, live)
    broken = deepcopy(data)
    broken["rows"][0]["answer_ms"] = 100000
    with pytest.raises(ValueError, match="Invalid chat"):
        timings.verify(broken, live)
    with pytest.raises(ValueError, match="Unrelated"):
        timings.verify(data, {**live, "code": "other"})
    with pytest.raises(ValueError):
        timings.verify({**data, "rows": data["rows"][:-1]}, live)


def test_release_checks_do_not_mix_trials_or_process_records(published):
    _, before, _, after, first = published
    with pytest.raises(ValueError, match="Different Live"):
        verify.check_live(first, before, after, locked=False, version="release")
    with pytest.raises(ValueError, match="storage"):
        verify.check_redis(
            verify.entry("writes_after"), verify.entry("workers"), version="interrupted"
        )
    scores = verify.check_redis(
        verify.entry("writes_after"), verify.entry("workers_after"), version="interrupted"
    )
    assert scores["processes"]["turns"] == 240 and scores["processes"]["missing"] == 0
    assert scores["schedules"]["passed"] == 16


def test_interrupted_run_stays_failed_and_incomplete_cost_has_no_percentage(published):
    from benchmarks.memory import lightmem_timings

    _, before, _, after, _ = published
    result = verify.check_interrupted(before, after)
    assert not result["passed"]
    assert result["standard"]["correct"] == 22 and result["adaptive"]["correct"] == 23
    assert result["saved_pct"]["summary_input"] is None
    assert result["saved_pct"]["total"] is None
    assert result["directions"]["total_tokens"] is None
    assert result["by_kind"]["mixed"]["saved_pct"]["total"] is None
    assert result["by_kind"]["note"]["saved_pct"]["total"] is not None
    assert result["standard"]["total"] is None
    assert result["standard"]["reported_total"] == 23709
    assert result["adaptive"]["total"] == result["adaptive"]["reported_total"] == 20991
    data = verify.entry("live_interrupted")
    timeout = verify.inspect_case("mixed-06", data, before, after)["arms"]["standard"]
    assert timeout["reported_input"] is None and timeout["total_tokens"] is None
    assert timeout["incomplete"] == ["other"] and timeout["summary_ms"] > 44000
    assert timeout["reported_tokens"] > 0 and not timeout["archive"] and timeout["http"] == 200
    answer = verify.inspect_case("mixed-07", data, before, after)["arms"]["standard"]
    assert answer["reported_input"] > 0 and answer["total_tokens"] is None
    assert answer["http"] == 504 and answer["archive"]
    assert answer["incomplete"] == ["answer"] and answer["answer_ms"] > 40000
    with pytest.raises(ValueError, match="incomplete"):
        timing = verify.entry("timings_interrupted")
        timing["incomplete"].clear()
        lightmem_timings.verify(timing, verify.entry("live_interrupted"))


def test_deadline_control_never_grades_a_timeout_or_hidden_fallback_as_healthy(published):
    from benchmarks.memory.check_summary_deadline import score

    results = verify.check_deadlines()
    assert results["before"]["timeouts"] == 2
    assert results["after"] == dict(passed=6, total=6, timeouts=0, archived=6, visible=6)
    test = verify.entry("deadline_after")
    for key in ("degraded", "recent", "visible", "archive", "answer"):
        trial = deepcopy(test)
        trial["rows"][1][key] = False
        assert score(trial)["passed"] == 5
    who = test["rows"][2]
    who["writes"] = 1
    with pytest.raises(ValueError, match="provider or storage"):
        score(test)


def test_recorded_absent_value_fails_the_original_grade_and_is_filtered_now(published):
    import json

    from echomind.memory.personal_recall import checked_answer

    run = verify.entry("live_interrupted")
    example = next(r for r in run["rows"] if r["key"] == "mixed-07")
    assert not example["adaptive"]["correct"]
    assert not example["adaptive"]["invented"]
    assert example["adaptive"]["trace"][-1] == "memory_supported"
    assert example["standard"]["http"] == 504
    assert checked_answer(
        json.dumps({"index": 0, "value": "还没有选好"}), ["还没有选好常用笔袋颜色。"]
    ) == ("不清楚", "memory_insufficient")


def test_lower_cost_and_lower_latency_are_counted_separately(published):
    _, before, _, after, trial = published
    report = verify.check_live(trial, before, after)
    assert report["directions"] == dict(
        total_tokens=dict(lower=20, same=1, higher=3),
        archive_ms=dict(lower=20, same=0, higher=4),
        chat_ms=dict(lower=13, same=0, higher=11),
    )
    case = verify.inspect_case("mixed-08", trial, before, after)
    assert case["expected"] == "不清楚"
    for step in case["arms"].values():
        assert step["total_tokens"] > step["reported_input"] > 0
        assert step["writes"] == 0 and step["isolated"] and step["correct"]


def test_original_and_release_evidence_must_pass_independently(published):
    _, before, _, after, trial = published
    report = verify.check_release(trial, before, after)
    assert report["passed"]
    assert report["adaptive"]["n"] == 24
    assert report["flow"]["first_passed"] is False
    assert report["identity"]["after"]["retry"] == 16
    assert report["identity"]["final"]["recorded"] == 336
    assert report["redis"]["processes"]["turns"] == 240
    with pytest.raises(ValueError, match="Wrong storage"):
        verify.check_redis(
            verify.entry("writes_after"), verify.entry("workers_final"), version="release"
        )
    trial_after = verify.entry("live_after")
    detail = verify.inspect_case("repeat-06", trial_after, before, after)["arms"]["adaptive"]
    assert detail["incomplete"] == []
    assert detail["archive_ms"] == 13535 and detail["summary_ms"] == 13307
    assert detail["intent_ms"] + detail["answer_ms"] <= detail["chat_ms"]
    for key in ("first", "release"):
        for arm in ("standard", "adaptive"):
            assert len(report["slowest"][key][arm]) == 3
    with pytest.raises(ValueError, match="Different Live"):
        verify.check_live(verify.entry("live_after"), before, after)
    with pytest.raises(ValueError, match="Unrelated"):
        verify.slowest(trial, "timings_after")


def test_fresh_regrade_requires_current_checkout_and_all_raw_reviews(
    published, tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from benchmarks.shipping import verify_shipping

    _, before, _, after, _ = published
    saved = verify.entry("live_after")
    # Simulate a subsequent checkout with the same prompt and fixtures.
    saved["code"] = "a" * 64
    saved["fixtures"] = verify.DATA
    saved["driver"] = verify.benchmark_lightmem.sha(
        verify.Path(verify.benchmark_lightmem.__file__).read_text(encoding="utf8")
    )
    monkeypatch.setattr(verify.benchmark_lightmem, "experiment_digest", lambda: "a" * 64)
    with pytest.raises(ValueError, match="Different Live"):
        verify.check_live(saved, before, after, version="release")
    meta = {k: v for k, v in saved.items() if k != "rows"}
    monkeypatch.setattr(
        verify_shipping, "settings_for_run", lambda *args: SimpleNamespace(model=saved["model"])
    )
    monkeypatch.setattr(verify.benchmark_lightmem, "metadata", lambda config: meta)
    monkeypatch.setattr(verify, "read", lambda path: saved)
    local = Mock()
    monkeypatch.setattr(verify, "local", local)
    assert verify.verify_fresh(tmp_path, before, after)["passed"]
    local.assert_called_once_with(tmp_path, saved)
    saved["code"] = "stale"
    with pytest.raises(ValueError, match="checkout"):
        verify.verify_fresh(tmp_path, before, after)
    local.assert_called_once()
