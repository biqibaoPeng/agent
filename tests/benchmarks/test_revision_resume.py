"""Interrupt both paired drivers without a provider, a GPU or benchmark downloads."""

import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from benchmarks.intent import intent_revision as intent
from benchmarks.retrieval import rag_revision as rank
from benchmarks.shipping import verify_shipping
from echomind.evaluation.models import IntentTestCase


async def test_rate_limit_is_counted_once_and_resume_preserves_failed_pair(tmp_path, monkeypatch):
    cases = [IntentTestCase("first message", "query"), IntentTestCase("second message", "query")]
    output = tmp_path / "checkpoint.json"
    bank = tmp_path / "bank.npz"
    np.savez(bank, digest=intent.v3.BANK_SHA)
    previous = tmp_path / "previous.json"
    previous.write_text(json.dumps({"bank": hashlib.sha256(bank.read_bytes()).hexdigest()}))
    config = SimpleNamespace(model="example", base_url="https://example.invalid", api_key="dummy")
    monkeypatch.setattr(verify_shipping, "settings_for_run", lambda *_: config)
    monkeypatch.setattr(intent.v3, "ARCHIVE", previous)
    monkeypatch.setattr(intent, "inputs", lambda: {"small": cases})
    monkeypatch.setattr(
        intent.IntentSupport, "load", Mock(return_value=SimpleNamespace(contrasts=object()))
    )
    client = SimpleNamespace(
        requests=0,
        completed=0,
        usage=dict.fromkeys(intent.COUNTERS[2:], 0),
        response_models=set(),
        close=AsyncMock(),
    )
    monkeypatch.setattr(intent, "OpenAIResponsesClient", Mock(return_value=client))
    seen = []

    async def classify(provider, model, case, i, banks):
        assert banks[0].contrasts is None and banks[1].contrasts is not None
        seen.append(i)
        provider.requests += 1
        if i == 0:
            return ["query", "query", True, True, True, True, "429"]
        provider.completed += 1
        provider.response_models.add(model)
        return ["request", "query", True, True, False, False, "completed"]

    # Use the real per-pair checks on a smaller population than the public archive.
    def summary(data):
        part = data["splits"]["small"]
        return intent.describe(part["rows"], part["gold"])

    monkeypatch.setattr(intent, "classify", classify)
    monkeypatch.setattr(intent, "summarize", summary)
    with pytest.raises(RuntimeError, match="Gateway unavailable"):
        await intent.measure(output, bank, 1)
    assert json.loads(output.read_bytes())["usage"]["requests"] == 1
    client.close.assert_awaited_once()
    config.model = "different"
    with pytest.raises(ValueError, match="Changed run settings"):
        await intent.measure(output, bank, 1)
    config.model = "example"
    await intent.measure(output, bank, 1)
    data = json.loads(output.read_bytes())
    assert seen == [0, 1] and client.close.await_count == 2
    assert data["usage"]["requests"] == 2 and data["usage"]["completed"] == 1
    assert data["results"]["statuses"] == {"429": 1, "completed": 1}
    assert data["results"]["paired"]["corrected"] == 1
    assert not any(word in output.read_text() for word in ("message", "dummy", "example.invalid"))


@pytest.mark.parametrize("dataset", ["ecom", "fiqa"])
def test_rank_resume_keeps_order_timing_and_fallbacks(tmp_path, monkeypatch, dataset):
    output = tmp_path / "run.json"
    cases = [(str(i), f"question {i}", ["1"]) for i in range(21)]
    reference = rank.read_reference(dataset)
    reference["digest"] = rank.base.digest(cases)
    reference["rows"] = [[qid, gold, {"after": ["1"]}] for qid, _, gold in cases]
    monkeypatch.setattr(rank, "read_reference", lambda _: reference)
    monkeypatch.setattr(rank.base, "questions", lambda _: cases)
    monkeypatch.setitem(rank.base.EXPECTED_ROWS, dataset, len(cases))
    monkeypatch.setattr(rank, "pilot_ids", lambda _: {"0"})
    monkeypatch.setattr(
        rank, "BgeEncoder", Mock(return_value=SimpleNamespace(model_sha=reference["encoder"]))
    )
    monkeypatch.setattr(rank, "BgeReranker", Mock())
    monkeypatch.setattr(
        rank.catalog, "CatalogEncoder", Mock(model_sha=rank.catalog.CatalogEncoder.model_sha)
    )
    monkeypatch.setattr(rank.catalog, "CatalogReranker", Mock())
    monkeypatch.setattr(rank, "E5Encoder", Mock(model_sha=rank.E5Encoder.model_sha))
    monkeypatch.setattr(rank.v2, "open_index", lambda *_: nullcontext(Mock()))
    seen = []

    def compare(stores, models, question, i):
        assert question == cases[i][1]
        if i == 20 and len(seen) == 20:
            seen.append("interrupted")
            raise InterruptedError
        seen.append(i)
        return (
            {arm: ["1"] for arm in rank.STAGES},
            {"before": 100, "after": 200},
            {"before": False, "after": i == 7},
        )

    monkeypatch.setattr(rank, "compare", compare)
    args = (dataset, tmp_path, tmp_path, "cpu", output)
    with pytest.raises(InterruptedError):
        rank.measure(*args)
    assert len(json.loads(output.read_bytes())["rows"]) == 20
    with pytest.raises(ValueError, match="Changed run settings"):
        rank.measure(dataset, tmp_path, tmp_path, "cuda", output)
    result = rank.measure(*args)
    assert seen == [*range(20), "interrupted", 20]
    assert result["timing"]["after"]["p50_ms"] == 0.2
    assert result["fallbacks"] == {"before": [], "after": ["7"]}
    assert result["matching_v3"] == result["summary"]["full"]["n"] == 21
    assert "question" not in output.read_text()
    # Completed checkpoints must replay without opening any models or running searches.
    assert rank.measure(*args) == result and len(seen) == 22


async def test_measure_refuses_to_write_over_published_evidence(tmp_path):
    with pytest.raises(ValueError, match="New checkpoint"):
        await intent.measure(intent.ARCHIVE, tmp_path, 1)
    for folder in (rank.ARCHIVE, rank.v3.ARCHIVE):
        with pytest.raises(ValueError, match="new checkpoint"):
            rank.measure("ecom", tmp_path, tmp_path, "cpu", folder / "fiqa.json")
