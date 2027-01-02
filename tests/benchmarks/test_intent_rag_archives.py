"""Recompute the published paired results in CI, using no credentials, GPU or corpora."""

import hashlib
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.archives import baseline
from benchmarks.intent import intent_consensus as intent
from benchmarks.retrieval import check_policy_scope as scope
from benchmarks.retrieval import cross_retrieval as rank
from benchmarks.service import benchmark_service_revision as service
from scripts import prepare_retrieval_assets as assets


def test_replay_all_live_decisions_including_failed_calls_and_transfer():
    data = json.loads(intent.ARCHIVE.read_bytes())
    assert data["driver"] == baseline.SOURCES["evaluation/intent_consensus.py"]
    results = intent.summarize(data)
    assert results == data["results"]
    assert sum(results[key]["size"] for key in data["splits"]) == 1356
    assert results["primary"]["before"]["failed"] == 0
    assert results["primary"]["paired"]["corrected"] == 37
    assert results["primary"]["paired"]["regressed"] == 0
    assert results["bitext"]["paired"]["regressed"] == 1
    assert results["bitext"]["paired"]["mcnemar_p"] > 0.05
    for name in ["support_zh", "shipping", "boundaries"]:
        assert all(row[0] == row[1] for row in data["splits"][name]["rows"])


@pytest.mark.parametrize("change", ["support", "transfer", "escalation", "call", "usage", "drop"])
def test_invalid_live_records_are_rejected(change):
    data = json.loads(intent.ARCHIVE.read_bytes())
    transfer = data["splits"]["bitext"]
    row = next(r for r in transfer["rows"] if r[0] != r[1])
    if change == "support":
        data["training"] = "altered"
    elif change == "transfer":
        transfer["gold"].reverse()
    elif change == "escalation":
        row[1] = "escalation"
    elif change == "call":
        row[2] = not row[2]
    elif change == "usage":
        data["usage"]["completed"] += 1
    else:
        data["splits"]["curekart"]["rows"].pop()
    with pytest.raises(ValueError):
        intent.summarize(data)


@pytest.mark.parametrize("name", ["ecom", "fiqa"])
def test_rankings_are_complete_and_paired(name):
    data = json.loads((rank.ARCHIVE / f"{name}.json").read_bytes())
    assert data["driver"] == baseline.SOURCES["evaluation/cross_retrieval.py"]
    result = rank.verify(data)
    assert not data["fallbacks"]
    assert result["ndcg_paired"]["ci95"][0] > 0
    assert result["changes"]["regressed"] > 0
    assert result["changes"]["mcnemar_p"] < 0.01
    metrics = result["metrics"]
    assert metrics["before"]["recall@10"] == metrics["cross10"]["recall@10"]
    assert metrics["after"]["hit@1"] == metrics["blended"]["hit@1"]
    assert result["full_lists"]["after"] >= result["full_lists"]["before"]
    data["rows"][0][2]["after"] = ["duplicated"] * 2
    with pytest.raises(ValueError, match="duplicate"):
        rank.verify(data)


def test_the_guarded_faq_keeps_the_complete_order_for_both_encoders():
    data = json.loads((rank.ARCHIVE / "scope.json").read_bytes())
    assert set(data) == {"guarded", "unguarded"}
    for part in data.values():
        scope.validate(part)
    assert data["guarded"] == json.loads(scope.ARCHIVE.read_bytes())["after"]
    for mode in ("ngram", "minilm"):
        assert data["unguarded"][mode]["regression"]["metrics"]["hit@1"] < 1
        assert data["guarded"][mode]["regression"]["metrics"]["hit@1"] == 1


def test_merged_rerank_is_used_on_live_chat_without_extra_remote_ranking():
    pair = json.loads((rank.ARCHIVE / "chat.json").read_bytes())
    service.verify(pair)
    assert pair["after"]["driver"] == baseline.SOURCES["scripts/benchmark_service_revision.py"]
    assert pair["before"]["summary"]["phases"]["rank"] > 0
    assert pair["after"]["summary"]["phases"].get("rank", 0) == 0
    assert any("rerank" in row["trace"] for row in pair["after"]["rows"])
    assert pair["after"]["bank"] == json.loads(intent.ARCHIVE.read_bytes())["bank"]
    pair["after"]["expanded"] = "different"
    with pytest.raises(ValueError):
        service.verify(pair)


def test_retrieval_download_is_opt_in_verifies_before_publish_and_keeps_existing_files(
    tmp_path, monkeypatch
):
    target = tmp_path / "data" / "fixture"
    checksum = hashlib.sha256(b"expected").hexdigest()
    mock = Mock()
    monkeypatch.setattr(assets.httpx, "stream", mock)
    with pytest.raises(FileNotFoundError):
        assets.prepare(target, "unused", checksum, fetch=False)
    mock.assert_not_called()

    @contextmanager
    def stream(*args, **kwargs):
        yield SimpleNamespace(
            raise_for_status=lambda: None, iter_bytes=lambda _: [b"ex", b"pected"]
        )

    monkeypatch.setattr(assets.httpx, "stream", stream)
    with pytest.raises(ValueError, match="checksum"):
        assets.prepare(target, "unused", "wrong", fetch=True)
    assert not target.exists() and not any(target.parent.iterdir())
    assets.prepare(target, "unused", checksum, fetch=True)
    monkeypatch.setattr(assets.httpx, "stream", mock)
    assets.prepare(target, "unused", checksum, fetch=True)
    target.write_bytes(b"my local file")
    with pytest.raises(ValueError, match="overwritten"):
        assets.prepare(target, "unused", checksum, fetch=True)
    mock.assert_not_called()
    assert target.read_bytes() == b"my local file"


def test_only_fineec_checkouts_can_normalize_line_endings(tmp_path, monkeypatch):
    target = tmp_path / "train.jsonl"
    target.write_bytes(b"one\r\ntwo\r\n")
    expected = hashlib.sha256(b"one\ntwo\n").hexdigest()
    with pytest.raises(ValueError, match="overwritten"):
        assets.prepare(target, "unused", expected, fetch=False)
    monkeypatch.setitem(assets.FINEEC_SHA, target.name, expected)
    assets.prepare(target, "unused", expected, fetch=False)
    assert target.read_bytes() == b"one\r\ntwo\r\n"
    target.write_bytes(b"one\r\nchanged\r\n")
    with pytest.raises(ValueError, match="overwritten"):
        assets.prepare(target, "unused", expected, fetch=True)


def test_public_bundle_is_scoped_verified_and_never_overwrites(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    (models / "sample").write_bytes(b"weights")
    (models / "unrelated").write_bytes(b"other")
    checksum = hashlib.sha256(b"weights").hexdigest()
    monkeypatch.setattr(assets, "ROOT", tmp_path)
    monkeypatch.setitem(assets.ASSETS, "sample", [("models/sample", "unused", checksum)])
    bundle = tmp_path / "bundle"
    assets.export_models(["sample"], bundle)
    assert list(bundle.iterdir()) == [bundle / "sample"]
    assert (bundle / "sample").read_bytes() == b"weights"
    with pytest.raises(FileExistsError):
        assets.export_models(["sample"], bundle)
    with pytest.raises(ValueError, match="model groups"):
        assets.export_models(["fineec"], tmp_path / "corpus")
    with pytest.raises(FileExistsError):
        assets.publish(bundle / "sample", [b"weights"], checksum)
    assert list(bundle.iterdir()) == [bundle / "sample"]
    (models / "sample").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        assets.export_models(["sample"], tmp_path / "other")
    assert (bundle / "sample").read_bytes() == b"weights"
