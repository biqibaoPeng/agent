"""Tie the post-telemetry checks to production code and to the original public queries."""

import json
from unittest.mock import Mock

import pytest

from evaluation import answer_live as live
from evaluation import answer_quality as study
from evaluation.intent_boundary_benchmark import file_hash
from evaluation.tau_shipping_benchmark import experiment_digest
from scripts import benchmark_chroma_reads as stress
from scripts import verify_rag_repeat as repeat
from scripts import verify_retrieval_service as service

FOLDER = study.ARCHIVE.parent / "reads"


def read(name):
    return json.loads((FOLDER / f"{name}.json").read_bytes())


def test_concurrent_probe_never_hides_an_unrelated_key_error():
    bad_store = Mock()
    bad_store._recall.side_effect = KeyError("missing source")
    with pytest.raises(KeyError, match="missing source"):
        stress.check_read(bad_store, "query")


def test_stress_measurement_includes_each_worker_and_compares_order():
    kb = Mock()
    kb._recall.return_value = ([{"id": "one"}, {"id": "two"}], {})
    result = stress.measure(kb, ["alpha", "beta"], 3)
    assert result["queries"] == 6
    assert result["errors"] == result["changed"] == 0
    assert kb._recall.call_count == 8  # two serial reads plus six across worker threads


def test_chroma_change_reproduces_serial_candidates_without_dropping_exceptions():
    data = read("concurrent")
    assert data["layout"] == study.legacy.WINDOW_SHA and data["chunks"] == 65439
    assert data["cases"] == 500 and data["threads"] == 4
    assert data["repeats"] == 6 and data["chromadb"] == "0.6.3"
    assert data["code"] == {
        path: file_hash(study.ROOT / path)
        for path in (
            "mcp/knowledge_base.py",
            "monitor/chroma_telemetry.py",
            "scripts/benchmark_chroma_reads.py",
        )
    }
    stock, fixed = data["stock"], data["configured"]
    assert stock["queries"] == fixed["queries"] == data["cases"] * data["repeats"]
    assert len(stock["serial"]) == 64 and stock["serial"] == fixed["serial"]
    assert stock["changed"] == fixed["changed"] == fixed["errors"] == 0
    assert 0 < stock["errors"] <= stock["queries"]


@pytest.mark.parametrize("key", ["ecom", "fiqa"])
def test_full_post_fix_run_is_bound_to_the_new_client(key):
    before = json.loads((study.ARCHIVE / f"{key}.json").read_bytes())
    diff = read("repeat")[key]
    second = repeat.restore(before, diff)
    assert second["code"] == study.sources(key)
    assert second["code"] != before["code"]
    assert second["summary"] == study.summary(second, check_code=True)
    assert repeat.compact(before, second) == diff
    with pytest.raises(ValueError, match="knowledge revision"):
        repeat.restore(before, diff | {"knowledge_revision": "edited"})


@pytest.mark.parametrize("name", ["catalog", "passage", "listwise"])
def test_active_service_used_the_current_application(name):
    data = read("service_" + name)
    assert data["code"] == experiment_digest()
    assert data["summary"] == service.describe(data)
    assert data["summary"]["passed"] == 4
    assert data["usage"]["completed"] == data["usage"]["requests"]


def test_original_outage_record_was_not_silently_scored_as_a_pass():
    data = read("incident")
    assert data["aborted"] == "Unexpected ticket" and data["agent_error"] == "ResponsesError"
    assert data["profile"] == "catalog" and data["code"] != experiment_digest()
    assert data["runner"] == file_hash(study.ROOT / "scripts/verify_retrieval_service.py")
    assert len(data["rows"]) == len(service.CASES["catalog"])
    assert all(r["top1"] and r["reranked"] for r in data["rows"])
    assert [r["case"] for r in data["rows"] if not r["no_ticket"]] == [0]


def test_post_fix_fiqa_replay_checks_full_lists_before_reusing_previous_votes():
    first = json.loads((study.ARCHIVE / "fiqa.json").read_bytes())
    fixed = repeat.restore(first, read("repeat")["fiqa"])
    paired_votes = json.loads((study.ARCHIVE / "fiqa_live.json").read_bytes())
    assert first["rows"] == fixed["rows"]
    assert first["slates"] == fixed["slates"]
    assert live.paired(fixed, paired_votes) == live.paired(first, paired_votes)
