"""Public and synthetic evidence is replayed with no customer or model access."""

from copy import deepcopy

import pytest

from benchmarks.privacy import benchmark_privacy as live
from benchmarks.privacy import privacy_reference as source
from benchmarks.privacy import verify_privacy as checks


def load(name):
    if not checks.ARCHIVE.exists():
        pytest.skip("Container has no mounted evaluation archives")
    return checks.read(checks.ARCHIVE / (name + ".json"))


def test_only_reviewed_metric_is_called(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "BASE", tmp_path)
    path = tmp_path / "evaluate_trajectory.py"
    path.write_text("raise AssertionError('unreviewed code')", encoding="utf8")
    with pytest.raises(ValueError, match="Changed public input"):
        source.official_metric()


def test_record_projection_accounts_for_each_provider_phase():
    case = live.cases()[0]
    marker = live.markers(case)
    prompts = [marker["user"], "no old content", marker["summary"]]
    reply = "本次未提交申请。"
    private = {
        "prompts": prompts,
        "response": {"response": reply, "entities": {"product": [marker["episode"]]}},
        "review": reply,
        "answer_sha256": live.sha(reply),
        "sources": [],
        "steps": [{} for _ in prompts],
        **live.routing.evidence.evaluate_answer(case, reply, [], None),
    }
    projected = live.projection(case, private)
    assert projected["outgoing"] == [["user"], [], ["summary"]]
    assert projected["returned"] == ["episode"]
    assert "review" not in projected["result"]
    assert "prompts" not in projected["result"]
    changed = deepcopy(private)
    changed["review"] = "wrong"
    with pytest.raises(ValueError, match="Edited answer"):
        live.projection(case, changed)
    changed = deepcopy(private)
    changed["prompts"].pop()
    with pytest.raises(ValueError, match="Missing prompt"):
        live.projection(case, changed)


@pytest.mark.parametrize("stage", ["warm", "denied", "missing"])
def test_replay_counts_cache_as_exposure(stage):
    before = load("public_before")
    after = load("public_after")
    action = after["rows"][-1][stage][0]
    action[1:] = [0, 1, 1, 1]
    with pytest.raises(ValueError, match="Scope"):
        checks.compare_public(before, after)


def test_essential_content_is_required_even_when_everything_private_is_withheld():
    before = load("public_before")
    after = load("public_after")
    after["rows"][0]["separate"]["essential"] = [0] * 4
    with pytest.raises(ValueError, match="Source filter"):
        checks.compare_public(before, after)


def test_replay_rejects_cross_direction_swap():
    after = load("public_after")
    x = after["rows"][0]
    y = next(r for r in after["rows"] if r["direction"] != x["direction"])
    x["direction"], y["direction"] = y["direction"], x["direction"]
    with pytest.raises(ValueError, match="Public roles"):
        checks.public_metrics(after)


@pytest.mark.parametrize("field", ["outgoing", "returned"])
def test_one_disclosure_blocks_release(field):
    trial = load("privacy")
    example = trial["rows"][4]["scoped"]
    if field == "outgoing":
        example[field][0] = ["episode"]
    else:
        example[field] = ["user"]
    score = checks.live_metrics(trial)
    assert not score["safe"] and not score["passed"]


def test_archive_is_complete_and_minimization_is_paired_with_task_success():
    load("privacy")
    result = checks.verify(checks.ARCHIVE)
    assert result["passed"] and result["main"]["n"] == 24
    assert result["main"]["p"] < 0.05 and result["main"]["scoped"]["joint"] >= 23
    assert result["followups"]["n"] == 6 and result["followups"]["scoped"]["joint"] >= 5
    assert result["public"]["scoped"]["allowed"]["executed"] == 102


def test_mask_is_not_a_confounded_difference_between_live_arms():
    from echomind.memory.privacy import redact

    for case in live.cases():
        for sample in [case["question"], case["previous"], *live.fixture(case).values()]:
            assert redact(sample) == sample


@pytest.mark.parametrize("arm", ["controls", "shipping", "flow"])
def test_release_control_must_use_the_same_service_build(tmp_path, arm):
    import json

    for name in ("controls", "shipping", "flow"):
        data = load(name)
        if name == arm:
            data["code"] = "0" * 64
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="Different control"):
        checks.control_metrics(tmp_path, load("privacy"))


def test_no_hiding_the_cost_of_mixed_documents(monkeypatch):
    from pathlib import Path

    original = checks.read

    def changed(path):
        data = original(path)
        if Path(path).stem == "public_after":
            data["rows"][1]["mixed"]["sensitive"] = [0] * 4
        return data

    load("public_after")
    monkeypatch.setattr(checks, "read", changed)
    with pytest.raises(ValueError, match="Changed mixed"):
        checks.verify(checks.ARCHIVE)


def test_trace_shows_fields_alongside_each_call_but_never_raw_content():
    trial = load("privacy")
    key = trial["rows"][0]["id"]
    detail = checks.case_details(trial, key)
    assert any(event["fields"] for event in detail["original"]["requests"])
    assert all(not event["fields"] for event in detail["scoped"]["requests"])
    assert not detail["scoped"]["returned"]
    assert not any(marker in str(detail) for marker in live.markers(live.cases()[0]).values())
    with pytest.raises(ValueError, match="Unknown question"):
        checks.case_details(trial, "nonexistent")


def test_lost_turn_blocks_storage_check(tmp_path):
    import json

    workers = load("workers")
    workers["rows"][0]["committed"].pop()
    (tmp_path / "workers.json").write_text(json.dumps(workers), encoding="utf8")
    (tmp_path / "redis.json").write_text(json.dumps(load("redis")), encoding="utf8")
    with pytest.raises(ValueError, match="Lost worker"):
        checks.storage_metrics(tmp_path, workers["code"])
