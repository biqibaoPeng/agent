"""Recompute public retrieval comparisons from de-identified document IDs, fully offline."""

import json

import pytest

from benchmarks.retrieval import retrieval_development as dev
from benchmarks.retrieval import retrieval_profiles as public


def test_dev_sweep_and_equivalence_records():
    data = json.loads(dev.ARCHIVE.read_bytes())
    results = dev.verify(data)
    assert results["content_0.25"]["hit@1"] > results["all_0.65"]["hit@1"]
    data["rows"][0][2]["all_0.65"] = ["repeated"] * 2
    with pytest.raises(ValueError):
        dev.verify(data)
    blocks = json.loads((public.ARCHIVE / "minilm_parity.json").read_bytes())
    assert sum(d["total"] for d in blocks.values()) == 3166
    assert all(d["identical"] == d["total"] and d["max_abs"] == 0 for d in blocks.values())


@pytest.mark.parametrize("dataset", ["ecom", "fiqa"])
def test_archive_recomputes_metrics_from_ordered_ranks_and_timings(dataset):
    data = json.loads((public.ARCHIVE / f"{dataset}_profiles.json").read_bytes())
    scores = public.verify(data)
    old, new = (scores["metrics"][name] for name in ("before", "after"))
    assert data["matching_old_ranks"] == len(data["rows"]) == new["answerable"]
    assert new["hit@1"] - old["hit@1"] >= 0.03 and new["recall@10"] >= old["recall@10"]
    assert scores["ndcg_paired"]["ci95"][0] > 0 and scores["changes"]["mcnemar_p"] < 0.05
    data["latency_us"]["after"].pop()
    with pytest.raises(ValueError, match="timing"):
        public.verify(data)
    data["rows"][0][1] = []
    with pytest.raises(ValueError, match="order"):
        public.verify(data)
