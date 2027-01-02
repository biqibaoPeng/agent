from echomind.evaluation.retrieval import evaluate, load_dataset
from echomind.retrieval.knowledge_base import KnowledgeBase


async def test_retrieval_smoke_and_no_match(demo):
    _, runtime = demo
    result = evaluate(runtime.kb)
    assert result["answerable"] == 19
    assert result["hit@1"] >= 0.9 and result["recall@3"] >= 0.95, result
    assert result["empty_on_out_of_scope"] == result["out_of_scope"]


async def test_title_only_hit_outside_dense_candidates_survives_restart(demo, monkeypatch):
    _, runtime = demo
    kb = runtime.kb
    docs = [{"title": f"分类{i}", "content": f"普通说明{i}"} for i in range(15)]
    docs.append({"title": "高原雪豹", "content": "只在指定范围内提供服务"})
    assert kb.add_documents(docs) == len(docs)
    assert kb.add_documents(docs) == 0

    # Deliberately simulate a vector shortlist that misses the document.
    def no_candidates(**kwargs):
        return {"ids": [[]], "documents": [[]], "metadatas": [[]]}

    monkeypatch.setattr(kb._collection, "query", no_candidates)
    assert kb.search("雪豹", 1)[0]["title"] == "高原雪豹"
    reopened = KnowledgeBase(client=kb.client, local=True)
    try:
        assert reopened.search("雪豹", 1)[0]["title"] == "高原雪豹"
    finally:
        reopened.close()


def test_retrieval_metrics_include_unanswered_questions():
    class Index:
        def search(self, query, top_k):
            return [{"title": "B"}, {"title": "A"}] if query != "missing" else []

    result = evaluate(Index(), [("yes", "A"), ("missing", "C"), ("other", None)])
    assert result["hit@1"] == 0 and result["recall@3"] == 0.5
    assert result["mrr@3"] == 0.25 and result["empty_on_out_of_scope"] == 0


def test_versioned_benchmark_has_stratified_cases():
    cases = load_dataset()
    assert len(cases) >= 300
    assert sum(expected is not None for _, expected in cases) >= 250
    assert sum(expected is None for _, expected in cases) >= 30
