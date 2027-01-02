"""Contiguous windows are temporary ranking input, never replacement citations."""

from contextlib import closing
from copy import deepcopy
from unittest.mock import Mock

import pytest

from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
from echomind.retrieval.knowledge_base import KnowledgeBase, chunk_id
from echomind.retrieval.passages.index import MAX_SOURCES, WINDOW, PassageKnowledgeBase, contexts


def hit(key, body="body", *, chunk=0, title="Guide", score=0.5):
    return dict(id=key, content=body, title=title, chunk=chunk, score=score)


def kb_for_rank():
    kb = object.__new__(PassageKnowledgeBase)
    kb._collection = Mock()
    kb.reranker = Mock()
    kb.reranker.score.side_effect = lambda q, hits: [1.0] * len(hits)
    kb.fusion = "passage"
    kb._calibrated = False
    return kb


def legacy():
    kb = kb_for_rank()
    kb._collection.get.return_value = dict(
        ids=["p:1", "p:0"],
        documents=["word", "first "],
        metadatas=[dict(chunk_index=i, title="Guide", total_chunks=2) for i in [1, 0]],
    )
    sources = {"p:0": "p", "p:1": "p"}
    hits = [hit("p:1", "word", chunk=1, score=0.9), hit("p:0", "first "), hit("q")]
    return kb, hits, sources


def test_window_uses_source_and_order_and_retains_the_original_hit():
    kb, hits, sources = legacy()
    before = deepcopy(hits)
    out = kb._rank("language guide", hits, sources, 2)
    assert [d["id"] for d in out] == ["p:1", "q"]
    assert out[0]["content"] == "word"
    assert hits == before
    model_input = kb.reranker.score.call_args.args[1]
    assert [d["content"] for d in model_input] == ["first word", "body"]
    assert kb._collection.get.call_args.kwargs["ids"] == [f"p:{i}" for i in range(WINDOW)]


@pytest.mark.parametrize(
    "failure", ["absent", "title", "other", "index", "length", "body", "total", "duplicate", "wide"]
)
def test_incomplete_or_inconsistent_context_is_not_used(failure):
    kb, hits, sources = legacy()
    batch = kb._collection.get.return_value
    if failure == "absent":
        for key in batch:
            batch[key].pop()
    if failure == "title":
        batch["metadatas"][1]["title"] = "B"
    if failure == "other":
        batch["metadatas"][1]["source_id"] = "another"
    if failure == "index":
        batch["metadatas"][1]["chunk_index"] = 3
    if failure == "length":
        batch["documents"][1] = "x" * 501
    if failure == "body":
        batch["documents"][0] = "wrong anchor"
    if failure == "total":
        batch["metadatas"][1]["total_chunks"] = 7
    if failure == "duplicate":
        for key in batch:
            batch[key].append(batch[key][1])
    if failure == "wide":
        batch["documents"][1] = "字" * 480
    assert not contexts(kb._collection, [hits[0]], sources)


def test_policy_and_too_few_parents_keep_original_cross_encoding():
    kb, hits, sources = legacy()
    for query, k in [("申请发票和换货", 2), ("language guide", 3)]:
        out = kb._rank(query, hits, sources, k)
        assert len(out) == k
        kb.reranker.score.assert_called_with(query, hits)
    kb._collection.get.assert_not_called()


def test_late_match_single_source_and_depth_bound():
    kb = kb_for_rank()
    late = hit("a:9", "only here", chunk=9, score=0.9)
    hits = [late, *[hit(str(i)) for i in range(44)]]
    assert kb._rank("book", hits, {"a:9": "a"}, 10)[0]["id"] == "a:9"
    kb._collection.get.assert_not_called()
    assert len(kb.reranker.score.call_args.args[1]) == MAX_SOURCES


def test_real_chroma_imported_source_metadata_and_restart():
    title = "Local Guide"
    a = "x" * 499 + " "
    b = "important detail"
    c = "z" * 499 + " "
    with isolated_chroma() as client:
        with closing(PassageKnowledgeBase(client=client, local=True, fusion="passage")) as kb:
            assert (
                kb.add_documents(
                    [dict(title=title, content=a + b), dict(title=title, content=c + "other")]
                )
                == 4
            )
        model = Mock()
        model.score.side_effect = lambda query, inputs: [1.0] * len(inputs)
        with closing(
            PassageKnowledgeBase(client=client, local=True, fusion="passage", reranker=model)
        ) as kb:
            key = chunk_id(title, 1, b)
            row = hit(key, b, chunk=1, title=title, score=0.9)
            parent = chunk_id(title, -1, a + b)
            assert contexts(kb._collection, [row], {key: parent}) == {parent: a + b}
            alt = hit(chunk_id(title, 0, c), c, title=title)
            out = kb.rank_merged("detail", [row, alt], 2)
            assert [r["content"] for r in out] == [b, c]
            assert [r["content"] for r in model.score.call_args.args[1]] == [a + b, c + "other"]
            assert all("source_id" not in r for r in out)
            assert KnowledgeBase._source_id(key, {"source_id": parent}) == parent


def test_failed_ranking_falls_back_to_original_candidates(monkeypatch):
    kb, hits, sources = legacy()
    kb.reranker.score.side_effect = TimeoutError
    monkeypatch.setattr(kb, "_recall", lambda *args: (hits, sources))
    assert kb.search("guide", 2) == hits[:2]
