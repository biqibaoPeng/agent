"""Exercise interrupted runs without access to public corpora, models or an API."""

import hashlib
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from benchmarks.intent import intent_focus as intent
from benchmarks.retrieval import rag_latency as rag
from benchmarks.shipping import verify_shipping
from echomind.evaluation.models import IntentTestCase


async def test_resume_retains_failed_and_confirmation_rows_without_rebilling(tmp_path, monkeypatch):
    path = tmp_path / "intent.json"
    bank = tmp_path / "index"
    bank.write_bytes(b"test-index")
    group = [
        IntentTestCase("private one", "query"),
        IntentTestCase("private two", "escalation"),
        IntentTestCase("private three", "complaint"),
    ]
    refs = {"sample": intent.v4.split_info(group)}
    monkeypatch.setattr(intent, "inputs", lambda: {"sample": group})
    monkeypatch.setattr(
        intent, "references", lambda: (hashlib.sha256(bank.read_bytes()).hexdigest(), refs)
    )
    monkeypatch.setattr(intent, "TRANSFER", ("sample",))
    monkeypatch.setattr(intent, "SPLITS", ("sample",))
    monkeypatch.setattr(intent.v4.v3, "BANK", bank)
    monkeypatch.setattr(intent.IntentSupport, "load", Mock(return_value=object()))
    config = SimpleNamespace(
        model="test", base_url="https://test.invalid", api_key="secret-fixture"
    )
    monkeypatch.setattr(verify_shipping, "settings_for_run", lambda *_: config)
    client = SimpleNamespace(
        requests=0,
        completed=0,
        usage=dict.fromkeys(intent.COUNTERS[2:], 0),
        response_models=set(),
        close=AsyncMock(),
    )
    monkeypatch.setattr(intent, "OpenAIResponsesClient", Mock(return_value=client))
    seen = []

    async def classify(provider, model, case, i, support):
        assert case == group[i]
        seen.append(i)
        provider.requests += 1
        if i == 0:
            return ["query", "query", True, True, True, True, "429"], False
        provider.completed += 1
        provider.response_models.add(model)
        if i == 1:
            return ["other", "escalation", True, False, False, False, "completed"], True
        return ["query", "complaint", True, True, False, False, "completed"], False

    monkeypatch.setattr(intent, "classify", classify)
    with pytest.raises(ValueError, match="scratch"):
        await intent.measure(intent.ARCHIVE, 2)
    with pytest.raises(RuntimeError, match="Gateway unavailable"):
        await intent.measure(path, 2)
    saved = json.loads(path.read_bytes())
    assert saved["splits"]["sample"]["confirm"] == [1]
    assert saved["usage"]["requests"] == 2 and saved["usage"]["completed"] == 1
    config.model = "different"
    with pytest.raises(ValueError, match="Changed run settings"):
        await intent.measure(path, 2)
    config.model = "test"
    await intent.measure(path, 2)
    await intent.measure(path, 2)
    assert seen == [0, 1, 2] and client.close.await_count == 3
    data = json.loads(path.read_bytes())
    assert data["models"] == ["test"]
    assert data["results"] == intent.summarize(data, check_splits=True, check_code=True)
    assert data["results"]["primary"]["statuses"] == {"429": 1, "completed": 2}
    assert data["results"]["primary"]["after"]["calls"] == 2
    assert not any(x in path.read_text() for x in ("private", "secret-fixture", "test.invalid"))


@pytest.mark.parametrize("name", ["ecom", "fiqa"])
def test_resume_search_carries_every_stage_and_proof(tmp_path, monkeypatch, name):
    path = tmp_path / f"{name}.json"
    cases = [(str(i), f"input {i}", ["1"]) for i in range(21)]
    reference = rag.reference(name)
    reference["digest"] = rag.base.digest(cases)
    reference["rows"] = [[qid, gold, {"after": ["1"]}] for qid, _, gold in cases]
    monkeypatch.setattr(rag, "reference", lambda _: reference)
    monkeypatch.setattr(rag.base, "questions", lambda _: cases)
    monkeypatch.setitem(rag.base.EXPECTED_ROWS, name, len(cases))
    monkeypatch.setattr(rag.v4, "pilot_ids", lambda _: {"0"})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="test"))
    for module, cls in (
        (rag.catalog, "CatalogEncoder"),
        (rag.catalog, "CatalogReranker"),
        (rag, "E5Encoder"),
        (rag, "BgeReranker"),
    ):
        monkeypatch.setattr(module, cls, Mock())
    kb = SimpleNamespace(_keywords=SimpleNamespace(_postings=None if name == "ecom" else object()))
    monkeypatch.setattr(rag.v2, "open_index", lambda *_: nullcontext(kb))
    seen = []

    def compare(database, model, query, i):
        if query.startswith("input"):
            if i == 20 and len(seen) == 20:
                seen.append("interrupted")
                raise InterruptedError
            seen.append(i)
        return (
            {arm: ["1"] for arm in rag.STAGES},
            {"before": 100, rag.HOST: 75, "after": 50},
            dict.fromkeys(rag.STAGES, f"{i:064x}"),
        )

    monkeypatch.setattr(rag, "compare", compare)
    with pytest.raises(ValueError, match="scratch"):
        rag.measure(name, "cpu", rag.ARCHIVE / path.name, tmp_path)
    with pytest.raises(InterruptedError):
        rag.measure(name, "cpu", path, tmp_path)
    partial = json.loads(path.read_bytes())
    assert len(partial["rows"]) == 20 and len(partial["proofs"][rag.HOST]) == 20
    partial["device"] = "cuda"
    path.write_text(json.dumps(partial))
    with pytest.raises(ValueError, match="Changed benchmark settings"):
        rag.measure(name, "cpu", path, tmp_path)
    partial["device"] = "cpu"
    path.write_text(json.dumps(partial))
    rag.measure(name, "cpu", path, tmp_path)
    rag.measure(name, "cpu", path, tmp_path)
    data = json.loads(path.read_bytes())
    assert seen == [*range(20), "interrupted", 20]
    assert data["summary"] == rag.summary(data, check_code=True, check_splits=True)
    assert data["summary"]["timing"]["faster"] == 21
    assert all(len(row) == 21 for row in data["proofs"].values())
    assert "input " not in path.read_text()
