"""Offline checks of query isolation, scoring and falsifiable release conditions."""

from copy import deepcopy

import pytest

from benchmarks.memory import benchmark_memory as chat
from benchmarks.memory import check_memory_flow as flow
from benchmarks.memory import evaluate_memory as public
from benchmarks.memory import verify_memory as audit


def archive(name):
    path = audit.ARCHIVE / name
    if not audit.ARCHIVE.exists():
        pytest.skip("Container has no mounted evaluation archives")
    return audit.read(path)


def test_archived_release_keeps_negative_result_and_meets_frozen_thresholds():
    archive("chat.json")
    data = audit.verify(audit.ARCHIVE)
    assert not data["first"]["passed"]
    assert data["first"]["coverage"]["wins"] == 13
    assert data["first"]["primary"]["wins"] == 0
    assert data["first"]["safe_refusal"] == {"semantic": 6, "temporal": 5}
    assert data["before"]["missing_turns"] == 42
    assert data["after"] == {"total": 16, "passed": 16, "missing_turns": 0}
    assert data["flow"]["denied"] == 403 and data["shipping"]["ok"]
    assert not data["shipping_first"]["ok"]
    assert data["shipping_first"]["completed"] == 98
    assert data["shipping_first"]["requests"] == 112
    assert data["shipping_first"]["judge_passed"] == 8
    assert not data["shipping_second"]["ok"]
    assert data["shipping_second"]["passed_checks"] == 14
    assert data["shipping_second"]["completed"] == 116
    assert data["shipping_second"]["requests"] == 117
    for key, n in (("lme", 419), ("single", 400), ("multi", 400)):
        assert data["public"][key]["any3"]["n"] == n
    assert data["fourth"]["public"]["lme"]["any1"]["losses"] == 6
    assert data["public"]["lme"]["any1"]["losses"] == 0
    assert data["public"]["lme"]["all3"]["temporal"] == 306
    assert data["public"]["single"]["any1"]["temporal"] == 345
    assert sum(data["ranking_changes_by_type"].values()) == 7
    result = data["release"]
    assert result["safe"] and result["passed"]
    assert result["primary"]["n"] == result["selection_only"]["n"] == 18
    assert result["primary"]["p"] < 0.05
    assert result["primary"]["wins"] - result["primary"]["losses"] >= 5
    assert result["cost"]["temporal"]["writes"] == 0


def test_target_does_not_enter_selector_or_reorder_semantic_comparator():
    docs = [
        ("我的鞋子颜色是棕色。", "2024-01-01", 0),
        ("我的鞋子颜色是橙色。", "2026-03-01", 2),
        ("我的鞋子颜色是白色。", "2025-02-01", 1),
    ]
    neighbors = {"base": [0, 2, 1], "pool": [2, 1, 0]}
    original = deepcopy(neighbors)
    chosen = public.rankings(docs, "我现在的鞋子颜色是什么？", neighbors)
    assert chosen == {"semantic": [0, 2, 1], "temporal": [1]}
    assert original == neighbors
    assert public.rankings(docs, "2024-01-01 我的鞋子颜色是什么？", neighbors)["temporal"] == [0]


def test_answer_requires_correct_value_and_excludes_prior_or_foreign_values():
    case = chat.cases()[0]
    answer, old = case["expected"], case["exclude"][0]
    assert chat.grade(case, answer + "。", answer)["correct"]
    mixed = chat.grade(case, answer + "或" + old, old + " " + answer)
    assert mixed["conflict"] and not mixed["correct"] and mixed["covered"]
    other = next(r for r in chat.cases() if r["kind"] == "other")
    assert chat.grade(other, "不清楚", "")["correct"]
    leaked = chat.grade(other, "不清楚", other["other"])
    assert leaked["leak"] and not leaked["correct"]


def test_pilot_keeps_every_pair_and_all_provider_failures():
    report = archive("chat_first.json")
    changed = deepcopy(report)
    changed["rows"].pop()
    with pytest.raises(ValueError):
        audit.chat_metrics(changed)
    changed = deepcopy(report)
    changed["rows"][0]["first"] = "temporal"
    with pytest.raises(ValueError, match="order"):
        audit.chat_metrics(changed)
    changed = deepcopy(report)
    changed["rows"][0]["temporal"]["usage"]["requests"] += 1
    with pytest.raises(ValueError, match="phases"):
        audit.chat_metrics(changed)
    assert audit.chat_metrics(report)["cost"]["temporal"]["degraded"] == 2


@pytest.mark.parametrize("field", ["review", "background", "api_key"])
def test_archived_replies_reject_raw_data(field):
    report = archive("chat_first.json")
    report["rows"][0]["semantic"][field] = "unexpected"
    with pytest.raises(ValueError, match="chat fields"):
        audit.chat_metrics(report)


def test_private_projection_rejects_edited_response_or_forged_score():
    case = chat.cases()[0]
    val = case["expected"]
    sample = {
        "review": val,
        "background": val,
        "answer_sha256": audit.sha(val),
        "context_sha256": audit.sha(val),
        **chat.grade(case, val, val),
    }
    assert chat.project(case, sample)["correct"]
    with pytest.raises(ValueError, match="changed"):
        chat.project(case, {**sample, "review": "changed"})
    with pytest.raises(ValueError, match="marks"):
        chat.project(case, {**sample, "covered": False})


def test_forged_coverage_or_action_does_not_pass():
    report = archive("chat.json")
    sample = next(
        r["temporal"]
        for r in report["rows"]
        if "memory_supported" in r["temporal"]["trace"] and r["temporal"]["correct"]
    )
    sample["covered"] = False
    with pytest.raises(ValueError, match="Uncovered"):
        audit.chat_metrics(report)
    sample["covered"] = True
    sample["usage"]["writes"] = 1
    with pytest.raises(ValueError, match="ticket"):
        audit.chat_metrics(report)


def test_workload_cannot_win_by_weakening_controls():
    report = archive("chat.json")
    item = next(row["temporal"] for row in report["rows"] if row["kind"] == "other")
    item.update(correct=False, leak=True)
    result = audit.chat_metrics(report)
    assert not result["safe"] and not result["passed"]


def test_unverifiable_recall_and_forged_public_scores_are_rejected():
    official = archive("bm25.json")
    report = archive("public.json")
    changed = deepcopy(report)
    changed["rows"][3]["status"] = "fake"
    with pytest.raises(ValueError, match="LongMemEval"):
        audit.public_metrics(changed, official)
    changed = deepcopy(report)
    target = changed["rows"][550]
    target["temporal"] = [target["temporal"][0]] * 3
    with pytest.raises(ValueError):
        audit.public_metrics(changed, official)
    changed = deepcopy(report)
    changed["rows"].pop()
    with pytest.raises(ValueError, match="Missing"):
        audit.public_metrics(changed, official)
    first = next(r for r in official["rows"] if r["status"] == "scored")
    first["session"][0][2] = 1.5
    with pytest.raises(ValueError, match="ranked"):
        audit.author_metrics(official)


def test_public_reader_has_identical_inputs_to_the_retrieval_comparison():
    source = archive("public.json")
    reader = archive("reader.json")
    first = reader["rows"][0]
    first["semantic"]["indices"] = []
    with pytest.raises(ValueError, match="evidence changed"):
        audit.reader_metrics(reader, source)
    reader = archive("reader.json")
    reader["rows"][0]["first"] = "temporal"
    with pytest.raises(ValueError, match="order"):
        audit.reader_metrics(reader, source)


def test_real_compression_cannot_be_counted_from_preseeded_facts():
    report = archive("flow.json")
    report["rows"][0]["summary_calls"] = 0
    with pytest.raises(ValueError, match="summary"):
        flow.verify(report)
    report = archive("flow.json")
    report["denied"] = 200
    with pytest.raises(ValueError, match="side effect"):
        flow.verify(report)


def test_prefixes_checked_against_prompt_and_replayed_without_labels():
    from benchmarks.memory import audit_memory_order as order

    raw = archive("order.json")
    pilot = archive("chat_first.json")
    run = archive("chat.json")
    shuffled = deepcopy(raw)
    shuffled["rows"][0]["semantic"].reverse()
    with pytest.raises(ValueError, match="context"):
        order.verify(shuffled, pilot, run)
    case = audit.explain(run, "m01")
    assert case["temporal"]["strict"] and not case["semantic"]["strict"]
    assert "review" not in case["temporal"]
    with pytest.raises(ValueError, match="Unknown"):
        audit.explain(run, "missing")


def test_passing_prompt_suite_cannot_hide_failed_cross_session_check(tmp_path):
    files = [
        "chat_attempt2",
        "flow_attempt2",
        "controls_attempt2",
        "redis_attempt2",
        "flow_attempt3",
        "redis_attempt3",
        "order_attempt2",
    ]
    import json

    for name in files:
        data = archive(name + ".json")
        if name == "flow_attempt2":
            data["rows"][2]["correct"] = True
        (tmp_path / (name + ".json")).write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="filtered-summary"):
        audit.prior_builds(tmp_path, archive("chat_first.json"), archive("chat.json"))


def test_release_requires_both_independent_preferences():
    report = archive("flow.json")
    assert flow.verify(report)["archives"] == 3
    report["rows"][-1]["correct"] = False
    with pytest.raises(ValueError, match="independent recall"):
        flow.verify(report)
    with pytest.raises(ValueError, match="Incomplete"):
        flow.verify(archive("flow_attempt3.json"))


def test_same_day_sessions_use_the_source_clock_without_reordering_index_ids():
    from benchmarks.memory.index_memory import signature
    from benchmarks.memory.memory_reference import session_time

    early = session_time("2023/01/10 (Tue) 00:40")
    late = session_time("2023/01/10 (Tue) 20:15")
    assert late[0] == early[0] == "2023-01-10"
    assert late[1] - early[1] == 19 * 60 + 35
    docs = [("我的桌面主题是黑色。", *late), ("我的桌面主题是白色。", *early)]
    q = "我的桌面主题现在是什么？"
    questions = [{"question": q, "targets": [1]}]
    assert signature(docs, questions) != signature(docs[::-1], questions)
    assert signature(docs, questions) == signature(docs, [{"question": q, "targets": [0]}])
    assert public.rankings(docs, q, {"base": [1, 0], "pool": [1, 0]})["temporal"] == [0]


@pytest.mark.parametrize("suite", ["long", "conflict"])
def test_public_replay_requires_identical_targets_on_shared_positions(suite):
    previous = archive("public.json")
    current = archive("release/public.json")
    candidates = current["rows"][:500] if suite == "long" else current["rows"][500:]
    row = next(r for r in candidates if r["semantic"][0] in r["hits"])
    row["hits"].remove(row["semantic"][0])
    with pytest.raises(ValueError, match="Changed public labels"):
        audit.compare_public(previous, current)


def test_public_replay_rejects_a_swapped_control():
    previous = archive("public.json")
    current = archive("release/public.json")
    row = next(r for r in current["rows"] if len(r["semantic"]) == 3)
    row["semantic"].reverse()
    with pytest.raises(ValueError, match="Changed semantic control"):
        audit.compare_public(previous, current)


def test_spawned_workers_are_counted_by_redis_contents():
    from benchmarks.memory import check_memory_workers as workers

    before = workers.score(archive("release/workers_before.json"))
    data = archive("release/workers_after.json")
    after = workers.score(data)
    assert after["turns"] == before["turns"] == 240
    assert before["missing"] > 0 and after["missing"] == 0
    assert after["complete"] == after["conversations"] == 8
    assert sum(after["first_by_worker"]) == 120
    ordered = data["rows"][0]["committed"]
    ordered[:2] = reversed(ordered[:2])
    assert workers.score(data)["missing"] == 0
    ordered.pop()
    assert workers.score(data)["missing"] == 1
    ordered[0] = ordered[1]
    with pytest.raises(ValueError, match="Duplicate"):
        workers.score(data)


def test_two_process_replay_rejects_out_of_order_or_expired_records():
    from benchmarks.memory import check_memory_workers as workers

    data = archive("release/workers_after.json")
    tags = data["rows"][0]["committed"]
    tags[1], tags[2] = tags[2], tags[1]
    with pytest.raises(ValueError, match="Reordered"):
        workers.score(data)
    tags[1], tags[2] = tags[2], tags[1]
    data["rows"][0]["ttl"] = 0
    with pytest.raises(ValueError, match="Window"):
        workers.score(data)
