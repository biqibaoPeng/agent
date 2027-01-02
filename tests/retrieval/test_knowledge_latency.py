"""Exact posting scores, mutable imports, rank invariants and GPU batching."""

import random
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.retrieval import rag_latency as latency
from echomind.lexicon import lexical_terms
from echomind.retrieval import keyword_postings
from echomind.retrieval.catalog.models import CatalogReranker
from echomind.retrieval.encoders.reranker import BgeReranker, gpu_scores
from echomind.retrieval.keyword import KeywordIndex
from echomind.retrieval.keyword_postings import PassagePostings
from echomind.retrieval.knowledge_base import Candidates, KnowledgeBase


def test_packed_postings_match_fts_for_mixed_terms_titles_concepts_empty_rows_and_limits():
    rng = random.Random(73)
    words = [
        "配送",
        "包裹",
        "退货",
        "寄回",
        "积分",
        "重复",
        "1",
        "notify",
        "warranty",
        "bank",
        "42",
        "air",
        "ff",
        "zz",
        "express",
    ]

    def sample():
        return " ".join(rng.choices(words, k=rng.randrange(0, 12)))

    index = KeywordIndex()
    try:
        index.add([(str(i), sample(), sample()) for i in range(4200)])
        index.prepare_passages()
        assert index._postings is not None and index.size == 4200
        queries = [set(), {"absent"}, {"包裹", "配送", "express", "warranty"}, {"bank", "zz", "42"}]
        queries.extend(lexical_terms(sample()) for _ in range(30))
        queries.append({"bank", "ff"} | {f"c{i}" for i in range(70)})
        for i, tokens in enumerate(queries):
            limit = (1, 3, 10, 50, 100, 5000)[i % 6]
            assert list(index.search(tokens, limit).items()) == list(
                index.search(tokens, limit, fast=False).items()
            )
        assert index.search({"bank"}, 0) == {}
        index.add([("new", "newtopic", "bank")])
        assert index._postings is not None and index.size == 4201
        assert list(index.search({"newtopic"}, 1)) == ["new"]
        assert index.search({"bank"}, 20) == index.search({"bank"}, 20, fast=False)
        index.prepare_passages()
        assert index._postings is not None
        assert index.search({"bank"}, 20) == index.search({"bank"}, 20, fast=False)
    finally:
        index.close()


def test_top_k_tie_cutoff_and_nonzero_common_term_weights():
    db = PassagePostings.build([(k, "", "popular", "") for k in ("z", "b", "a", "x", "c")])
    scores = db.search(["popular"], 2)
    assert list(scores) == ["a", "b"] and list(scores.values()) == [1e-6] * 2
    assert db.search(["nonexistent"], 10) == {}
    assert PassagePostings.build([("x", "", "", "")]) is None
    assert PassagePostings.build([("x", "", "Île", "")]) is None
    assert PassagePostings.build([("x", "", "a" * 8200, "")]) is None


@pytest.mark.parametrize("budget", ["MAX_ROWS", "MAX_POSTINGS", "MAX_TERMS"])
def test_exceeding_a_memory_budget_falls_back_to_sql(monkeypatch, budget):
    monkeypatch.setattr(keyword_postings, budget, 1)
    assert PassagePostings.build([("a", "", "one", ""), ("b", "", "two", "")]) is None


@pytest.mark.parametrize("fault", [MemoryError, OverflowError, None])
def test_live_import_crosses_threshold_and_sql_remains_authoritative(monkeypatch, fault):
    idx = KeywordIndex()
    try:
        idx.prepare_passages()
        idx.add([(str(i), "", "plain") for i in range(4095)])
        assert idx._postings is None
        idx.add([("x", "title", "plain")])
        assert idx._postings is not None
        idx.add([("y", "title", "newword")])
        assert list(idx.search({"newword"}, 3)) == ["y"]
        assert idx.search({"plain", "title"}, 3) == idx.search({"plain", "title"}, 3, fast=False)
        if fault:
            monkeypatch.setattr(idx._postings, "extend", Mock(side_effect=fault))
        else:
            monkeypatch.setattr(keyword_postings, "MAX_TERMS", 1)
        idx.add([("overflow", "newword", "additional")])
        assert idx._postings is None
        assert list(idx.search({"additional"}, 5)) == ["overflow"]
        idx.add([("z", "", "another")])
        assert idx._postings is None and list(idx.search({"another"}, 5)) == ["z"]
    finally:
        idx.close()


def fake_store(size=100):
    kb = object.__new__(KnowledgeBase)
    kb.fusion = "passage"
    kb.encoder = Mock()
    kb.encoder.query.return_value = [0.25]
    kb._calibrated = False
    kb._collection = Mock()
    kb._collection.count.return_value = size
    kb._keywords = Mock(size=size)
    kb._keywords.search.return_value = {"id3": 1.0}
    kb._collection.query.return_value = {
        "ids": [["id1", "id2"]],
        "distances": [[0.01, 0.3]],
        "documents": [["knowledge bank", "related discussion"]],
        "metadatas": [[{}, {}]],
    }
    kb._collection.get.return_value = {
        "ids": ["id3"],
        "documents": ["bank and credit"],
        "metadatas": [{}],
    }
    kb.reranker = None
    return kb


def test_skip_large_count_only_and_always_read_authoritative_documents():
    kb = fake_store()
    before = kb.search("bank", 10)
    kb._collection.count.assert_not_called()
    kb._collection.query.assert_called_once_with(query_embeddings=[[0.25]], n_results=100)
    kb._collection.get.assert_called_once_with(ids=["id3"], include=["metadatas", "documents"])
    kb.fast_search = False
    assert kb.search("bank", 10) == before
    kb._collection.count.assert_called_once()
    kb.fast_search = True
    kb._collection.get.return_value = {"ids": [], "documents": [], "metadatas": []}
    assert [r["id"] for r in kb.search("bank", 10)] == ["id1"]
    kb._collection.query.side_effect = RuntimeError("unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        kb.search("bank", 10)


def test_short_or_empty_index_and_missing_terms_preserve_original_contract():
    kb = fake_store(7)
    assert kb.search("bank", 10)
    kb._collection.count.assert_called_once()
    assert kb._collection.query.call_args.kwargs["n_results"] == 7
    kb._collection.count.return_value = 0
    assert not kb.search("bank", 10)
    assert not kb.search("!!!", 10)
    assert kb._collection.count.call_count == 2
    assert kb._collection.query.call_count == 1


@pytest.fixture
def cpu_transfer(monkeypatch):
    torch = pytest.importorskip("torch")
    original = torch.Tensor.to

    def move(self, *args, **kwargs):
        if args == ("cuda",) and kwargs.get("non_blocking"):
            return self
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", move)
    return torch


@pytest.mark.parametrize("catalog", [False, True])
def test_gpu_pairing_restores_original_order_keeps_masks_and_bounds_pending_work(
    cpu_transfer, catalog
):
    torch = cpu_transfer
    rows = [
        SimpleNamespace(ids=[7, 6, 5], attention_mask=[1, 1, 1], type_ids=[0, 1, 1]),
        SimpleNamespace(ids=[3], attention_mask=[1], type_ids=[0]),
        SimpleNamespace(ids=[8, 4], attention_mask=[1, 1], type_ids=[0, 1]),
        SimpleNamespace(ids=[5, 6, 7], attention_mask=[1, 1, 1], type_ids=[0, 1, 1]),
    ]
    model = Mock(side_effect=lambda **kw: SimpleNamespace(logits=kw["input_ids"][:, :1].float()))
    plan = [[1, 2], [0], [3]]
    assert gpu_scores(model, rows, plan, float("inf"), catalog=catalog) == [7, 3, 8, 5]
    first = model.call_args_list[0].kwargs
    assert first["attention_mask"].tolist() == [[[1, 0]], [[1, 1]]]
    assert first["input_ids"].tolist() == [[3, 0 if catalog else 1], [8, 4]]
    assert ("token_type_ids" in first) == catalog
    if catalog:
        assert torch.equal(first["token_type_ids"], torch.tensor([[0, 0], [0, 1]]))
    assert model.call_args.kwargs["attention_mask"].shape == (1, 3)
    with pytest.raises(TimeoutError):
        gpu_scores(model, rows, plan, 0, catalog=catalog)
    assert model.call_count == 3


@pytest.mark.parametrize("cls", [BgeReranker, CatalogReranker])
def test_cuda_path_uses_fast_tokenizer_without_changing_query_document_boundary(cpu_transfer, cls):
    model = object.__new__(cls)
    model.device = "cuda"
    model._lock = threading.Lock()
    model.tokenizer = Mock()
    model.tokenizer.encode_batch_fast.return_value = [
        SimpleNamespace(ids=[2, 3], attention_mask=[1, 1], type_ids=[0, 1])
    ]
    model.model = Mock(return_value=SimpleNamespace(logits=cpu_transfer.tensor([[0.4]])))
    assert model.score("where", [{"title": "title", "content": "body"}]) == pytest.approx([0.4])
    model.tokenizer.encode_batch_fast.assert_called_once_with([("where", "title\nbody")])
    assert not model._lock.locked()
    if cls is CatalogReranker:
        model.model.return_value.logits.fill_(float("nan"))
        with pytest.raises(ValueError, match="CoROM"):
            model.score("x", [{"title": "", "content": "y"}])
        assert not model._lock.locked()


def test_benchmark_pairs_and_rejects_any_fallback_or_order_change():
    kb = fake_store()
    original = kb.candidate_sets

    def observe(*args):
        (kb.pool,) = original(*args)
        return [kb.pool]

    kb.candidate_sets = observe
    model = Mock()
    model.score.return_value = [2.0, 0.2]
    results, times, proofs = latency.compare(kb, model, "bank", 1)
    assert results["before"] == results["after"] and proofs["before"] == proofs["after"]
    assert min(times.values()) > 0
    model.score.side_effect = RuntimeError
    with pytest.raises(ValueError, match="No neural"):
        latency.compare(kb, model, "bank", 0)
    model.score.side_effect = [[2, 0.2], [2, 0.3], [2, 0.2]]
    with pytest.raises(ValueError, match="scores"):
        latency.compare(kb, model, "bank", 0)
    kb.pool = Candidates({}, {}, {}, set())
    assert len(latency.proof(kb, latency.v3.Observer(model), "bank", [])) == 64


def test_timing_statistics_include_case_order_and_paired_bootstrap():
    values = latency.timing({"before": [1000] * 4, "after": [600] * 4, latency.HOST: [800] * 4}, 4)
    assert values["faster"] == 4 and values["p50_reduction_ci95_pct"] == [40, 40]
    assert values["by_first_arm"]["after"]["pairs"] == 2
    with pytest.raises(ValueError):
        latency.timing({"before": [1, 2], "after": [0, 0], latency.HOST: [2, 3]}, 2)


def test_each_variant_runs_twice_in_each_position():
    assert len(set(latency.ORDERS)) == 6
    for position in range(3):
        for arm in latency.STAGES:
            assert sum(order[position] == arm for order in latency.ORDERS) == 2
    for i, order in enumerate(latency.ORDERS):
        assert (order.index("before") < order.index("after")) == (i % 2 == 0)
