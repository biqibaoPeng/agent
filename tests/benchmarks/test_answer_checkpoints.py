"""Exercise the public measurement and interruption paths with temporary local data only."""

import json
import sys
from contextlib import closing
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.ranking import answer_live as live
from benchmarks.ranking import answer_quality as study
from benchmarks.ranking import check_answer_rewrite as rewrite
from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
from echomind.retrieval.encoders.e5 import E5Encoder
from echomind.retrieval.passages import candidates as answer_retrieval
from echomind.retrieval.passages.factory import open_passages
from echomind.retrieval.passages.layout import layout_encoder
from echomind.retrieval.storage import LocalEmbedding


class Encoder(LocalEmbedding):
    collection_name = E5Encoder.collection_name
    collection = E5Encoder.collection

    def query(self, text):
        return self([text])[0]


@pytest.fixture
def small_study(tmp_path, monkeypatch):
    # The runner needs a version string even for deterministic CPU doubles.
    if find_spec("torch") is None:
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="fixture"))
    cases = [
        (str(i), f"How much does a checking account cost in region {i}?", [str(i)])
        for i in range(8)
    ]
    rows = [
        (
            f"{i}:0",
            f"Monthly checking account cost for region {i}.",
            {"title": f"Region {i}", "chunk_index": 0, "total_chunks": 1},
        )
        for i in range(24)
    ]
    base = dict(
        dataset="fiqa",
        digest=study.base.digest(cases),
        rows=[[qid, gold, {"after": []}] for qid, _, gold in cases],
    )
    monkeypatch.setattr(study, "reference", lambda key: base)
    monkeypatch.setattr(study, "questions", lambda key: cases)
    monkeypatch.setattr(answer_retrieval, "MIN_DOCUMENTS", 12)
    monkeypatch.setattr(live.passage_index, "rows", lambda: iter(rows))
    monkeypatch.setattr(live.passage_index, "identity", lambda: {"sha256": study.legacy.WINDOW_SHA})
    encoder = Encoder()
    reranker = Mock()
    reranker.score.side_effect = lambda q, hits: [0.0] * len(hits)
    monkeypatch.setattr(study, "E5Encoder", lambda *a, **k: encoder)
    monkeypatch.setattr(study, "BgeReranker", lambda *a, **k: reranker)
    with isolated_chroma() as client:
        ids, docs, metadata = zip(*rows, strict=True)
        layout_encoder(encoder).collection(client).upsert(
            ids=list(ids), documents=list(docs), metadatas=list(metadata)
        )

        def candidate(*args):
            return closing(
                open_passages(
                    encoder=encoder,
                    client=client,
                    fusion="passage",
                    quality=True,
                    reranker=reranker,
                )
            )

        monkeypatch.setattr(study.legacy, "candidate", candidate)
        path = tmp_path / "paired.json"
        study.measure("fiqa", "cpu", path, tmp_path)
        yield path, reranker


def test_observed_stages_and_completed_measurement_are_reusable(tmp_path, small_study):
    path, model = small_study
    run = json.loads(path.read_bytes())
    assert study.summary(run, check_splits=True, check_code=True) == run["summary"]
    assert all(len(slate) == 24 for slate in run["slates"])
    assert run["work"]["before"] == [[20, 20]] * 8
    assert run["work"]["after"] == [[20, 16]] * 8
    model.score.reset_mock()
    study.measure("fiqa", "cpu", path, tmp_path)
    model.score.assert_not_called()
    with pytest.raises(ValueError, match="Changed run"):
        study.measure("fiqa_dev", "cpu", path, tmp_path)


@pytest.mark.asyncio
async def test_provider_outage_is_checkpointed_and_resume_only_retries_unfinished_cases(
    tmp_path, monkeypatch, small_study
):
    path, _ = small_study
    run = json.loads(path.read_bytes())
    output = tmp_path / "safe.json"
    settings = SimpleNamespace(api_key="fake", base_url="https://example.invalid", model="unit")
    monkeypatch.setattr(live, "settings_for_run", lambda *args: settings)
    calls, closed = [], []

    class Client:
        def __init__(self, **kwargs):
            self.messages = self
            self.requests = self.completed = 0
            self.usage = dict(reported_requests=0, input_tokens=0, output_tokens=0)
            self.response_models = set()

        async def create(self, **kwargs):
            body = json.loads(kwargs["messages"][0]["content"])
            calls.append(body["query"])
            self.requests += 1
            if len(calls) <= 6:
                raise TimeoutError()
            self.completed += 1
            self.response_models.add("unit")
            return SimpleNamespace(content=["[10,9,8,7,6,5,4,3,2,1]"])

        async def close(self):
            closed.append(self.requests)

    monkeypatch.setattr(live, "OpenAIResponsesClient", Client)

    async def measure(anchor="first"):
        await live.measure(run, output, anchor, tmp_path, 2)

    with pytest.raises(ValueError, match="Provider unhealthy"):
        await measure()
    first = json.loads(output.read_bytes())
    assert len(first["records"]) == first["usage"]["requests"] == 6
    assert {r[1] for r in first["records"]} == {"fallback"}
    with pytest.raises(ValueError, match="Changed Live run"):
        await measure("other")
    await measure()
    await measure()
    final = json.loads(output.read_bytes())
    assert first["records"] == final["records"][:6]
    assert final["summary"]["status"] == {"live": 2, "fallback": 6}
    assert final["usage"]["requests"] == 8 and final["usage"]["completed"] == 2
    assert len(set(calls)) == len(calls) == 8
    assert closed == [6, 2]
    assert all(q not in output.read_text(encoding="utf8") for q in calls)


@pytest.mark.parametrize("reply, count", [("bad format", 1), ('["region cost","account fee"]', 3)])
async def test_generated_rewrite_control_counts_real_branches_and_releases_gate(
    small_study, tmp_path, reply, count
):
    import asyncio
    from unittest.mock import AsyncMock

    gate = asyncio.Lock()
    query = study.questions("fiqa")[0][1]
    generate = AsyncMock(return_value=SimpleNamespace(content=[reply]))
    client = SimpleNamespace(messages=SimpleNamespace(create=generate))
    with study.engines("fiqa", "cpu", tmp_path) as (original, _, _):
        record = await rewrite.observe(original, client, "unit", gate, "0", query)
    generate.assert_awaited_once()
    assert query in generate.call_args.kwargs["messages"][0]["content"]
    assert not gate.locked() and record[:4] == ["0", count, True, True]
    assert len(record[-1]) == study.K
    rows = [["0", ["0"], {"after": ["0"]}]]
    data = {
        "records": [record],
        "models": ["unit"],
        "model": "unit",
        "usage": {
            "requests": 1,
            "completed": 1,
            "reported_requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
    }
    assert rewrite.summarize(rows, data)["branch_counts"] == {str(count): 1}
    record[1] = 5
    with pytest.raises(ValueError, match="rewrite evidence"):
        rewrite.validate(rows, data)
