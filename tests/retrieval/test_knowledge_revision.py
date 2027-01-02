"""Knowledge profiles, independent model collections and frozen safety boundaries."""

import math
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from echomind.config import Settings
from echomind.retrieval.catalog.models import CatalogEncoder, CatalogReranker
from echomind.retrieval.encoders.bge import is_knowledge
from echomind.retrieval.encoders.e5 import INSTRUCTION, E5Encoder, batches
from echomind.retrieval.encoders.reranker import cross_rank, source_bonus
from echomind.retrieval.knowledge_base import KnowledgeBase
from echomind.retrieval.storage import LocalEmbedding
from scripts.prepare_retrieval_assets import ASSETS
from tests.session import session


@pytest.mark.parametrize("device,limit,budget", [("cuda", 96, 4096), ("cpu", 16, 2048)])
def test_document_batches_bound_padded_tokens_and_keep_original_indices(device, limit, budget):
    lengths = [512, 12, 13, 156, 450, 399, 121, 96, 387, 1] * 300
    blocks = list(batches(lengths, device))
    assert [i for group in blocks for i in group] == sorted(
        range(len(lengths)), key=lengths.__getitem__
    )
    for block in blocks:
        assert len(block) <= limit
        assert max(lengths[j] for j in block) * len(block) <= budget
    assert list(batches([], device)) == []
    for n in [0, 513]:
        with pytest.raises(ValueError, match="length"):
            list(batches([n], device))


@pytest.mark.parametrize("cls", [E5Encoder, CatalogEncoder, CatalogReranker])
def test_incorrect_checkpoint_is_rejected_before_loading_any_weights(tmp_path, cls):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="config.json"):
        cls(tmp_path)


def test_optional_indices_cannot_collide_with_memory_or_legacy_collections(monkeypatch):
    names = set()
    for cls, dim in ((E5Encoder, 1024), (CatalogEncoder, 768)):
        encoder = object.__new__(cls)
        client = Mock()
        encoder.collection(client)
        kwargs = client.get_or_create_collection.call_args.kwargs
        assert kwargs["metadata"]["hnsw:space"] == "cosine"
        assert kwargs["metadata"]["hnsw:search_ef"] >= 100
        assert kwargs["embedding_function"] is encoder
        name = kwargs["name"]
        assert is_knowledge(name) and name.endswith(encoder.model_sha[:20])
        names.add(name)
        send = Mock(return_value=[np.ones(dim)])
        monkeypatch.setattr(cls, "__call__", send)
        assert encoder.query("  搜索词  ").shape == (dim,)
        expected = f"Instruct: {INSTRUCTION}\nQuery: 搜索词" if cls is E5Encoder else "搜索词"
        send.assert_called_once_with([expected])
    assert len(names) == 2
    assert not is_knowledge("memory")
    assert not is_knowledge("knowledge_base_ngram_v1")
    for group, total in (("catalog", 6), ("e5", 3)):
        assets = ASSETS[group]
        assert len({name for name, url, digest in assets}) == total
        assert all(
            url.startswith("https://") and "master" not in url and len(digest) == 64
            for _, url, digest in assets
        )


def test_catalog_model_validates_norm_pairs_and_timeout():
    encoder = object.__new__(CatalogEncoder)
    encoder._lock = threading.Lock()
    encoder._run = Mock(return_value=np.eye(2, 768, dtype=np.float32))
    assert len(encoder(["蓝色", "红色"])) == 2
    encoder._run.return_value = np.zeros((2, 768), np.float32)
    with pytest.raises(ValueError, match="embedding"):
        encoder(["蓝色", "红色"])
    model = object.__new__(CatalogReranker)
    model._lock = Mock()
    model._run = Mock(return_value=np.array([0.5]))
    assert model.score("冰箱", [dict(title="小冰箱", content="双门")]) == [0.5]
    assert model._run.call_args.args[0] == [("冰箱", "小冰箱\n双门")]
    model._lock.release.assert_called_once()
    model._lock.acquire.return_value = False
    with pytest.raises(TimeoutError):
        model.score("冰箱", [])
    model._lock.release.assert_called_once()


def test_catalog_anchors_are_scoped_and_checked_after_policy():
    kb = object.__new__(KnowledgeBase)
    kb._keywords = Mock()
    kb._keywords.search.return_value = {}
    docs = {
        "one": ("茶叶", {}),
        "two": ("茶具套装陶瓷壶", {}),
        "three": ("烧水壶", {}),
        "four": ("陶瓷茶壶", {}),
    }

    def eligible(profile, ops=()):
        kb.fusion = profile
        return set(
            kb._join_candidates({"茶壶"}, 100, ops, dict.fromkeys(docs, 1), docs.copy()).documents
        )

    assert eligible("balanced") == eligible("semantic") == {"four"}
    assert eligible("catalog") == {"two", "four"}
    assert kb.rank_depth(1) == 30
    assert kb.rank_depth(10) == kb.rank_depth(200) == 100
    assert not eligible("catalog", [("人工退款",)])
    kb.fusion = "confidence"
    assert kb.rank_depth(1) == 10
    assert kb.rank_depth(10) == 30
    assert kb.rank_depth(200) == 60


def test_encoder_configuration_requires_explicit_live_mode(tmp_path):
    with pytest.raises(ValueError, match="passage"):
        Settings(mode="live", knowledge_fusion="passage")
    with pytest.raises(ValueError, match="Live"):
        Settings(knowledge_e5_dir=tmp_path)
    with pytest.raises(ValueError, match="Live"):
        Settings(mode="live", knowledge_e5_dir=tmp_path, knowledge_bge_dir=tmp_path)
    with pytest.raises(ValueError):
        Settings(knowledge_encoder_device="invalid")
    for values in (
        dict(knowledge_catalog_dir=tmp_path),
        dict(mode="live", knowledge_fusion="catalog"),
        dict(
            mode="live",
            knowledge_fusion="catalog",
            knowledge_catalog_dir=tmp_path,
            knowledge_reranker_dir=tmp_path,
        ),
    ):
        with pytest.raises(ValueError, match="catalog"):
            Settings(**values)


@pytest.mark.parametrize("catalog", [True, False])
@pytest.mark.parametrize("quality", [True, False])
async def test_serving_backends_keep_memory_separate_and_search_after_ingestion(
    catalog, quality, tmp_path, monkeypatch, local_embeddings
):
    from benchmarks.shipping.verify_shipping import settings_for_run
    from echomind.retrieval.catalog.models import ENCODER, RERANKER

    class FakeEncoder(LocalEmbedding):
        collection_name = (CatalogEncoder if catalog else E5Encoder).collection_name
        collection = E5Encoder.collection

        def query(self, text):
            return self([text])[0]

    for name, value in {
        "ECHOMIND_OPENAI_MODEL": "unit",
        "ECHOMIND_OPENAI_API_KEY": "placeholder",
        "ECHOMIND_OPENAI_BASE_URL": "https://example.invalid/v1",
    }.items():
        monkeypatch.setenv(name, value)
    encoder = Mock(return_value=FakeEncoder())
    ranker = Mock()
    ranker.return_value.score.side_effect = lambda q, hits: [0.1] * len(hits)
    provider = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(content=[])))
    )
    options = settings_for_run(tmp_path, True).model_dump()
    options["knowledge_domain_quality"] = quality
    if catalog:
        monkeypatch.setattr("echomind.retrieval.catalog.models.CatalogEncoder", encoder)
        monkeypatch.setattr("echomind.retrieval.catalog.models.CatalogReranker", ranker)
        options.update(knowledge_catalog_dir=tmp_path, knowledge_fusion="catalog")
    else:
        monkeypatch.setattr("echomind.retrieval.encoders.e5.E5Encoder", encoder)
        monkeypatch.setattr("echomind.retrieval.encoders.reranker.BgeReranker", ranker)
        options.update(
            knowledge_e5_dir=tmp_path, knowledge_fusion="passage", knowledge_reranker_dir=tmp_path
        )
    settings = Settings(**options)
    assert not settings.adaptive_retrieval
    async with session(settings, client=provider) as (http, runtime):
        kb = runtime.kb
        assert kb.ranking_enabled() and kb._collection.name != runtime.memory._episodic.name
        expected = (2, 6) if quality else (3, 8)
        assert kb.rank_prior() == expected[0 if catalog else 1]
        assert getattr(kb, "catalog_probe", False) == (catalog and quality)
        if not quality:
            assert type(kb) is KnowledgeBase
        await runtime.ingest(
            [
                {"title": "轻巧型蓝牙音箱", "content": "蓝牙音箱续航六小时。"},
                {"title": "专业型蓝牙音箱", "content": "蓝牙音箱续航八小时。"},
            ]
        )
        result = await http.post(
            "/search",
            params={"query": "蓝牙音箱续航", "top_k": 2},
            headers={"Authorization": "Bearer " + settings.users["owner"]},
        )
        result.raise_for_status()
        assert result.json()["reranked"]
        ranker.return_value.score.assert_called_once()
        encoder.assert_called_once_with(tmp_path / ENCODER if catalog else tmp_path, device="cpu")
        ranker.assert_called_once_with(tmp_path / RERANKER if catalog else tmp_path, device="cpu")


def test_passage_ranking_bounds_support_and_keeps_the_best_chunk():
    hits = [dict(id=str(i), content=f"part {i}", score=0.5) for i in range(7)]
    parents = {str(i): "article" for i in range(1, 6)}
    logits = [4, 3, 3, 3, 3, 3, -1]
    bonus = source_bonus(hits, logits, parents)
    assert bonus == {"article": pytest.approx(3 * math.log(3))}
    assert cross_rank(hits, logits)[0]["id"] == "0"
    assert cross_rank(hits, logits, sources=parents)[0]["id"] == "1"
    assert hits[1]["score"] == 0.5
    assert source_bonus(hits, [4, 3, -97, -97, -97, -97, -1], parents)["article"] == pytest.approx(
        0
    )
    for h in hits[1:]:
        h["content"] = "  part 1  "
    assert source_bonus(hits, logits, parents) == {}
    kb = object.__new__(KnowledgeBase)
    kb.fusion = "passage"
    assert kb.recall_depth(10) == 100 and kb.rank_depth(10) == 45
    assert kb.rank_depth(20) == 45 and kb.rank_depth(3) == 15


def test_masked_mean_is_unpadded_and_restores_document_order():
    torch = pytest.importorskip("torch")
    encoder = object.__new__(E5Encoder)
    encoder._lock = threading.Lock()
    encoder.device = "cpu"
    encoder.tokenizer = Mock()
    encoder.tokenizer.encode_batch.return_value = [
        SimpleNamespace(ids=[3, 4]),
        SimpleNamespace(ids=[7]),
    ]

    def model(input_ids, attention_mask):
        assert input_ids.tolist() == [[7, 1], [3, 4]]
        assert attention_mask.tolist() == [[True, False], [True, True]]
        return SimpleNamespace(
            last_hidden_state=torch.nn.functional.one_hot(input_ids, 1024).float()
        )

    encoder.model = model
    a, b = encoder(["two", "one"])
    assert a[3] == a[4] == pytest.approx(1 / np.sqrt(2))
    assert b[7] == 1 and b[1] == 0
    encoder.model = lambda **kw: SimpleNamespace(last_hidden_state=torch.zeros((2, 2, 1024)))
    with pytest.raises(ValueError, match="embedding"):
        encoder(["two", "one"])


def test_catalog_padding_keeps_segments_and_rejects_non_finite_scores():
    torch = pytest.importorskip("torch")
    model = object.__new__(CatalogReranker)
    model._lock = threading.Lock()
    model.device = "cpu"
    model.tokenizer = Mock()
    model.tokenizer.encode_batch.return_value = [
        SimpleNamespace(ids=[8, 9], type_ids=[0, 1], attention_mask=[1, 1]),
        SimpleNamespace(ids=[7], type_ids=[0], attention_mask=[1]),
    ]
    model.model = Mock(return_value=SimpleNamespace(logits=torch.tensor([[1.0], [2.0]])))
    assert model._run(["a", "b"]).tolist() == [2, 1]
    inputs = model.model.call_args.kwargs
    assert inputs["token_type_ids"].tolist() == [[0, 0], [0, 1]]
    assert inputs["attention_mask"].tolist() == [[1, 0], [1, 1]]
    with pytest.raises(TimeoutError):
        model._run(["a", "b"], deadline=0)
    model.model.return_value.logits.fill_(float("nan"))
    with pytest.raises(ValueError, match="CoROM"):
        model._run(["a", "b"])
