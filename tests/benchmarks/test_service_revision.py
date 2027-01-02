"""Offline recomputation of the same prompts, settings and grant-free service runs."""

import json
from copy import deepcopy

import pytest

from benchmarks.service import benchmark_service_revision as service

# The pre-expansion policy and memory journals were produced at 5b2d4a9.
# Keep their immutable driver hash separate from the new expanded-corpus run.
ARCHIVED_DRIVER = "88e40f3564c97ea9c6379043b87b7d69c65e2f75836541df4727804b5aff4ae1"


def load(suite):
    return json.loads((service.ARCHIVE / f"service_{suite}.json").read_bytes())


@pytest.mark.parametrize("suite", service.SUITES)
def test_recompute_service_changes_and_keep_failed_baselines(suite):
    data = load(suite)
    changes = service.verify(data)
    if suite == "memory":
        assert changes == {"corrected": ["m05", "m07"], "regressed": []}
        assert data["before"]["summary"]["groups"]["current"] == [10, 12]
        assert data["after"]["summary"]["passed"] == 30
        assert data["after"]["summary"]["phases"] == {"answer": 30}
        assert [d["summary"]["usage"]["requests"] for d in data.values()] == [64, 30]
        assert all("memory_recall" in r["trace"] for r in data["after"]["rows"])
    else:
        data["gap"] = load("policy_gap")
        assert (
            changes
            == service.verify({"before": data["before"], "after": data["gap"]})
            == {"corrected": [], "regressed": []}
        )
        assert all(x["summary"]["passed"] == 36 for x in data.values())
        assert [v["summary"]["usage"]["requests"] for v in data.values()] == [92, 80, 68]
        assert [v["summary"]["usage"]["lookups"] for v in data.values()] == [81, 96, 60]
        assert sum("retrieval_policy_gap" in r["trace"] for r in data["gap"]["rows"]) == 12
    assert len({d["code"] for d in data.values()}) == len(data)
    for d in data.values():
        assert d["driver"] == ARCHIVED_DRIVER
        assert not any(d["summary"][k] for k in ("errors", "leaks", "conflicts"))
        usage = d["summary"]["usage"]
        assert usage["requests"] == usage["reported_requests"] == usage["completed"]
        assert usage["writes"] == 0
        assert all(
            r["mode"] == "live"
            and (not r["usage"]["requests"] or r["response_models"] == [d["model"]])
            for r in d["rows"]
        )


@pytest.mark.parametrize("change", ["answer", "missing", "model", "usage", "trace", "text"])
def test_service_pair_rejects_inconsistent_or_unredacted_results(change):
    data = deepcopy(load("memory"))
    after = data["after"]
    first = after["rows"][0]
    if change == "answer":
        first["correct"] = False
    if change == "missing":
        after["rows"].pop()
    if change == "model":
        after["model"] = "other"
    if change == "usage":
        first["usage"]["completed"] = 0
    if change == "trace":
        first["steps"].clear()
    if change == "text":
        first["review"] = "raw"
    with pytest.raises(ValueError):
        service.verify(data)
