"""Offline integrity and pairing checks for the public memory experiment."""

import json
from unittest.mock import AsyncMock

import pytest

from benchmarks.multihop import audit_episode_paths as audit
from benchmarks.multihop import benchmark_episode_paths as bench
from benchmarks.multihop import benchmark_path_latency as latency
from benchmarks.multihop import read_episode_paths as live
from benchmarks.multihop import recheck_episode_paths as repeat


def load(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope="module")
def release():
    return load(bench.RELEASE)


@pytest.fixture(scope="module")
def original_cases():
    return live.sample(load(bench.ARCHIVE))


def test_offline_release_replays_frozen_retrieval_controls(release):
    old = bench.verify(load(bench.ARCHIVE))
    new = bench.verify(release)
    assert old["passed"] and new["passed"]
    assert [old["mh_transfer"][a]["covered"] for a in bench.ARMS] == [169, 183, 212]
    assert new["mh_transfer"]["adaptive"]["covered"] == 213
    assert new["mh_transfer"]["adaptive"]["probes"] == 293
    assert new["sh_transfer"]["adaptive"]["first"] == 287
    assert new["sh_transfer"]["adaptive"]["covered"] == 295
    assert new["lme"]["adaptive"]["changed"] == 0
    assert new["lme_scored"]["adaptive"]["covered"] == 383


@pytest.mark.parametrize(
    "field,value",
    [
        ("indices", [1, 1]),
        ("indices", [1, 2, 3, 4, 5]),
        ("sizes", [66]),
        ("micros", [-1]),
        ("probes", 2),
    ],
)
def test_reject_bad_or_incomplete_measurements(field, value):
    entry = dict(indices=[0], sizes=[1], micros=[2], probes=1)
    entry[field] = value
    with pytest.raises(ValueError):
        bench.checked_entry(entry, "adaptive", 8)


def test_author_paths_have_independent_labels_and_do_not_change_denominators(release):
    report = load(audit.ARCHIVE)
    result = audit.verify(report, release)
    sample = result["sample_mh"]
    assert sample["status"] == {"match": 47, "different": 8, "missing_edge": 5}
    assert sample["complete_prefix"][4] == {"n": 11, "baseline": 0, "fixed": 0, "adaptive": 11}
    report["rows"][0]["indices"] = [-1]
    with pytest.raises(ValueError, match="audited path"):
        audit.verify(report, release)


def test_identical_evidence_for_paired_timing(release):
    data = load(latency.ARCHIVE)
    metrics = latency.verify(data, release)
    assert all(item["n"] == 100 and item["p95_us"] > 0 for item in metrics.values())
    data["rows"][0]["first"] = data["rows"][1]["first"]
    with pytest.raises(ValueError, match="pairing"):
        latency.verify(data, release)


def test_primary_is_fresh_and_keeps_transport_failures(original_cases):
    main = load(live.ARCHIVE)
    result = live.verify(main, original_cases)
    assert result["passed"] and result["physical"]["requests"] == 157
    assert result["physical"]["completed"] == 153
    primary = result["mh"]["adaptive"]
    assert primary["n"] == 60 and result["sh"]["adaptive"]["n"] == 15
    assert primary["exact"] == dict(baseline=30, adaptive=40, wins=12, losses=2, p=0.012939453125)
    assert result["mh"]["fixed"]["exact"]["fixed"] == 32
    assert primary["completed"]["baseline"] == 59 and primary["completed"]["adaptive"] == 58
    item = next(r["adaptive"] for r in main["rows"] if not r["adaptive"]["completed"])
    item.update(exact=True, substring=True)
    with pytest.raises(ValueError, match="failed request"):
        live.verify(main, original_cases)


@pytest.mark.parametrize("change", ["prompt", "order", "answer", "evidence", "raw", "incomplete"])
def test_no_prompt_crossovers_gold_or_raw_output_in_public_reader(change, original_cases):
    main = load(live.ARCHIVE)
    row = next(r for r in main["rows"] if r["reused"])
    if change == "prompt":
        main["prompt"] = "0" * 64
    elif change == "order":
        row["first"] = "fixed"
    elif change == "answer":
        row["fixed"]["answer_sha256"] = "f" * 64
    elif change == "evidence":
        row["adaptive"]["indices"] = []
    elif change == "raw":
        row["baseline"]["review"] = "private"
    else:
        main["rows"].pop()
    with pytest.raises(ValueError):
        live.verify(main, original_cases)


def test_replay_plan_is_driven_only_by_input_or_availability_and_does_not_replace_failures():
    base = repeat.load()
    delta = load(repeat.ARCHIVE)
    main, _, plan = base
    original = live.digest(main)
    assert len(plan) == 9 and sum(a == "baseline" for _, a in plan) == 3
    data = repeat.verify(delta, base)
    primary = data["complete_primary"]["mh"]
    assert primary["n"] == 58 and primary["exact"]["adaptive"] == 40
    assert data["changes_only"]["mh"]["exact"]["adaptive"] == 41
    after = data["with_repeated_pairs"]["mh"]["exact"]
    assert (after["baseline"], after["adaptive"]) == (31, 43)
    assert live.digest(main) == original
    delta["rows"][0]["arm"] = "unexpected"
    with pytest.raises(ValueError, match="replacement"):
        repeat.verify(delta, base)


async def test_resuming_never_reissues_the_same_paid_request_or_mixes_inputs(tmp_path, monkeypatch):
    path = tmp_path / "part.json"
    answer = "Some Text"
    mock = AsyncMock(return_value={"answer_sha256": live.sha(answer), "review": answer})
    monkeypatch.setattr(live.memory_reader, "one", mock)
    monkeypatch.setattr(
        live.memory_reader, "grade", lambda _, reply, gold: {"exact": reply in gold}
    )
    args = (None, "test", "body", path, "signature", [answer], None)
    first = await live.request(*args)
    assert first == await live.request(*args)
    assert first["exact"] and "review" not in first
    with pytest.raises(ValueError, match="journal"):
        await live.request(None, "test", "other", path, "changed", [answer], None)
    mock.assert_awaited_once()


def test_release_artifacts_still_match_the_redacted_official_regrade():
    pins = {
        bench.ARCHIVE: bench.FIRST_RUN,
        bench.RELEASE: "243b0f81497a938435a9218990d783fee80d5ede4ff054a2836df64ad28ee616",
        live.ARCHIVE: "1cb0f7526c0fc55fb1c4a8af7a5319f2947755636f74e05031556864225c15f4",
        repeat.ARCHIVE: "17307a305c54776b8067ae7db34ef46a550a9c49e4914b5698043b1d8ce8b647",
        audit.ARCHIVE: "712b49b5287403c38e907081825c5adb1f63b85e0b129d264ba78be1edbd36b7",
        latency.ARCHIVE: "448ce3d510bfc025d36fe2aeef15e2d5983fab31867d17ce481c687a8acfbbca",
    }
    for path, expected in pins.items():
        assert live.digest(load(path)) == expected
