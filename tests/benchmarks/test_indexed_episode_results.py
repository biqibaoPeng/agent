"""Check the original paired reading and the limited replay of changed evidence."""

import json

import pytest

from benchmarks.multihop import benchmark_episode_subjects as subjects
from benchmarks.multihop import read_episode_links as reader
from benchmarks.multihop import read_indexed_episodes as replay


def load(path):
    return json.loads(path.read_bytes())


def test_reader_contrasts_held_lengths_with_earlier_six_k_set():
    data = load(reader.ARCHIVE)
    result = reader.verify(data)
    assert result["passed"]
    multi = result["transfer_mh"]
    assert multi["n"] == 60 and multi["exact"]["wins"] == 24 and multi["exact"]["losses"] == 0
    assert multi["exact"]["linked"] == 25 and result["transfer_sh"]["exact"]["linked"] == 15
    assert result["overall"]["completed"]["linked"] == 95
    data["rows"][0]["linked"]["indices"] = []
    with pytest.raises(ValueError, match="evidence"):
        reader.verify(data)


def test_versioned_subject_index_replays_only_changed_prompts():
    data = load(subjects.ARCHIVE)
    results = subjects.verify(data)
    assert results["lme"]["changed"] == 0
    mh = results["mh_transfer"]
    assert [mh["any3"][k] for k in subjects.base.ARMS] == [19, 140, 169]
    assert mh["comparison"]["losses"] == 0 and mh["capped"] == 0
    assert mh["results"] == 1360 and mh["literal_results"] == 8765
    d = load(replay.ARCHIVE)
    updated = replay.verify(d)
    assert updated["replaced"]["n"] == 10
    assert updated["transfer_mh"]["exact"]["linked"] == 30
    assert updated["transfer_mh"]["unknown"]["linked"] == 26
    assert updated["transfer_sh"]["exact"]["linked"] == 15
    d["rows"].pop()
    with pytest.raises(ValueError, match="Missing"):
        replay.verify(d)


def test_no_reuse_if_input_or_application_results_change():
    d = load(replay.ARCHIVE)
    d["original"] = "unknown"
    with pytest.raises(ValueError, match="Changed reader"):
        replay.verify(d)
    data = load(subjects.ARCHIVE)
    data["rows"][0]["elapsed_us"] = [-1]
    with pytest.raises(ValueError, match="budget"):
        subjects.verify(data)
