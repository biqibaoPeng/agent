"""Test real Chroma collections without downloading or bundling any model weights."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from pydantic import ValidationError

from echomind.config import Settings
from echomind.lexicon import content_terms
from echomind.retrieval.encoders.bge import INSTRUCTION, BgeEncoder
from echomind.retrieval.encoders.compact_minilm import CompactMiniLM
from echomind.retrieval.fusion import confidence
from echomind.retrieval.knowledge_base import RANKERS, KnowledgeBase
from echomind.retrieval.storage import LocalEmbedding
from scripts.reindex_knowledge import migrate
from tests.session import session


class ToyModel:
    """512-dimensional normalized test values with the same ONNX input and output contract."""

    def run(self, names, features):
        assert names == ["embeddings"]
        assert set(features) == {"input_ids", "attention_mask"}
        assert all(v.dtype == np.int64 for v in features.values())
        values = np.zeros((len(features["input_ids"]), 512), dtype=np.float32)
        values[:, 1] = 1
        return (values,)


def test_encoder_separates_query_instruction_and_checks_the_graph(tmp_path, monkeypatch):
    import hashlib

    import onnxruntime
    import tokenizers

    (tmp_path / "model.onnx").write_bytes(b"v1")
    (tmp_path / "tokenizer.json").write_bytes(b"x")
    with pytest.raises(ValueError, match="tokenizer"):
        BgeEncoder(tmp_path)
    monkeypatch.setattr(
        "echomind.retrieval.encoders.bge.TOKENIZER_SHA", hashlib.sha256(b"x").hexdigest()
    )
    calls = []

    class StubTokenizer:
        @classmethod
        def from_file(cls, path):
            return cls()

        def enable_truncation(self, max_length):
            assert max_length == 512

        def enable_padding(self, pad_id, pad_token):
            assert (pad_id, pad_token) == (0, "[PAD]")

        def encode_batch(self, items):
            calls.append(list(items))
            return [SimpleNamespace(ids=[1, 2], attention_mask=[1, 1]) for _ in items]

    monkeypatch.setattr(tokenizers, "Tokenizer", StubTokenizer)
    stub = ToyModel()
    stub.get_inputs = lambda: [
        SimpleNamespace(name=name) for name in ("input_ids", "attention_mask")
    ]
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda *a, **kw: stub)
    first = BgeEncoder(tmp_path)
    (tmp_path / "model.onnx").write_bytes(b"v2")
    second = BgeEncoder(tmp_path)
    assert first.collection_name != second.collection_name
    assert first.query("  运费 ").shape == (512,)
    assert len(first(["售后"] * 35)) == 35
    assert calls == [[INSTRUCTION + "运费"], ["售后"] * 32, ["售后"] * 3]
    for bad in [np.ones((1, 512)), np.zeros((1, 384)), np.full((1, 512), np.nan)]:
        stub.run = lambda *args, bad=bad: (bad,)
        with pytest.raises(ValueError, match="normalized"):
            first.query("q")
    stub.get_inputs = lambda: []
    with pytest.raises(ValueError, match="two-input"):
        BgeEncoder(tmp_path)


def test_short_inputs_do_not_change_the_batch_tokenizer(monkeypatch, tmp_path):
    calls = []

    class Tokenizer:
        padded = True

        def no_padding(self):
            self.padded = False

    def encode(self, input):
        calls.append((self.tokenizer.padded, len(input), self.model))
        return np.ones((len(input), 4), dtype=np.float32)

    base_model = object()
    monkeypatch.setattr(ONNXMiniLM_L6_V2, "__call__", encode)
    monkeypatch.setattr(
        ONNXMiniLM_L6_V2,
        "tokenizer",
        property(lambda self: self.__dict__.setdefault("tok", Tokenizer())),
    )
    enc = CompactMiniLM()
    enc.DOWNLOAD_PATH = tmp_path
    enc.model = base_model
    enc(["cold"])
    folder = tmp_path / enc.EXTRACTED_FOLDER_NAME
    folder.mkdir()
    (folder / "model.onnx").touch()
    enc(["warm"])
    enc(["t1", "t2"])
    assert calls == [(True, 1, base_model), (False, 1, base_model), (True, 2, base_model)]
    assert enc.single.model is enc.model and enc.tokenizer.padded


class TraceEncoder(LocalEmbedding):
    def __init__(self, name="knowledge_bge_zh_v1_fake"):
        self.collection_name = name
        self.queries = []

    collection = BgeEncoder.collection

    def query(self, text):
        self.queries.append(text)
        return self([text])[0]


def test_priors_and_word_filter_require_a_real_channel():
    assert content_terms({"the", "on", "my", "card", "not", "404"}) == {"card", "not", "404"}
    assert content_terms({"our", "the"}) == {"our", "the"}
    assert content_terms({"订购", "运费"}) == {"订购", "运费"}
    for value in (-1, 0, 1, 2, math.nan):
        with pytest.raises(ValueError):
            confidence({}, {}, lexical_prior=value)
    for name, weight in [("confidence", 0.65), ("balanced", 0.5), ("semantic", 0.25)]:
        assert RANKERS[name]({"a": 1}, {"b": 3}) == pytest.approx({"a": weight, "b": 1 - weight})


async def test_migration_is_resumable_scoped_and_never_overwrites(demo):
    _, runtime = demo
    client = runtime.kb.client
    model = TraceEncoder()
    legacy = client.create_collection(name="knowledge_base", embedding_function=LocalEmbedding())
    ids = [f"legacy-{i}" for i in range(134)]
    legacy.add(
        ids=ids,
        documents=[f"延期规则第{i}项" for i in ids],
        metadatas=[{"title": "延期规则", "chunk_index": i} for i in range(len(ids))],
    )
    with pytest.raises(ValueError, match="reindex_knowledge"):
        KnowledgeBase(client=client, encoder=model)
    dest = model.collection(client)
    with pytest.raises(ValueError, match="distinct"):
        migrate(runtime.memory._episodic, dest)
    assert migrate(legacy, dest) == dict(total=134, added=134, reused=0)
    assert migrate(legacy, dest) == dict(total=134, added=0, reused=134)
    with pytest.raises(ValueError, match="local"):
        KnowledgeBase(client=client, encoder=model, local=True)
    kb = KnowledgeBase(client=client, encoder=model, fusion="balanced")
    try:
        assert not kb.calibrated_corpus() and kb.doc_count == legacy.count()
        assert kb.search("延期规则", 3)[0]["id"] in ids
        assert kb.search("延期规则能支持海外服务吗", 3) == []
        assert model.queries == ["延期规则", "延期规则能支持海外服务吗"]
        assert kb.add_documents([{"title": "退货", "content": "退货需提供订单记录"}]) == 1
        assert legacy.count() == 134 and runtime.kb.doc_count == 6
    finally:
        kb.close()
    dest.update(ids=[ids[0]], documents=["newer text"])
    with pytest.raises(ValueError, match="Conflicting"):
        migrate(legacy, dest)
    assert dest.get(ids=[ids[0]])["documents"] == ["newer text"]
    assert legacy.get(ids=[ids[0]])["documents"] == ["延期规则第legacy-0项"]


async def test_isolated_build_and_search_through_service(tmp_path, monkeypatch, local_embeddings):
    from benchmarks.shipping.verify_shipping import settings_for_run

    model = TraceEncoder()
    monkeypatch.setattr("echomind.retrieval.encoders.bge.BgeEncoder", lambda directory: model)
    for key, val in {
        "ECHOMIND_OPENAI_MODEL": "unit",
        "ECHOMIND_OPENAI_API_KEY": "placeholder",
        "ECHOMIND_OPENAI_BASE_URL": "https://example.invalid/v1",
    }.items():
        monkeypatch.setenv(key, val)
    settings = settings_for_run(tmp_path, True).model_copy(update={"knowledge_bge_dir": tmp_path})
    assert not settings.adaptive_retrieval
    with pytest.raises(ValidationError):
        Settings(mode="demo", knowledge_bge_dir=tmp_path)
    from unittest.mock import AsyncMock

    provider = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(content=[])))
    )
    async with session(settings, client=provider) as (http, runtime):
        assert runtime.kb.doc_count == 6 and not runtime.kb.calibrated_corpus()
        assert runtime.memory._episodic.name != model.collection_name
        response = await http.post(
            "/search",
            params={"query": "售后退款政策"},
            headers={"Authorization": "Bearer " + settings.users["owner"]},
        )
        response.raise_for_status()
        assert "售后退款政策" in model.queries
