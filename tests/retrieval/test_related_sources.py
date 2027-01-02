"""Optional public corpus adapter, ablation boundaries and independent scoring."""

import json
from types import SimpleNamespace

import pytest

from benchmarks.grounding import evaluate_sirerag as ev
from benchmarks.grounding import reader_sirerag as reader
from benchmarks.grounding import sirerag_reference as ref
from benchmarks.grounding.index_sirerag import chunks
from benchmarks.grounding.related_sources import RelatedSources
from benchmarks.memory.memory_reference import sha
from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
from echomind.providers.openai_responses import ResponsesError
from echomind.retrieval.knowledge_base import KnowledgeBase

PUBLIC = [
    {"title": "Summer Road (film)", "text": "The director was Simon Sands."},
    {"title": "Simon Sands", "text": "Simon Sands was born in Narvik."},
    {"title": "Alice North", "text": "The songwriter died in Rhodes."},
    {"title": "Paper Boat", "text": "A radio play scored by a visiting composer."},
]
GROUP = ("Alice North", [("Paper Boat", "composer note that cannot be cited")])


def test_search_uses_the_actual_hybrid_index_and_refuses_a_different_snapshot():
    class Library(KnowledgeBase):
        def _load_default_docs(self):
            self.add_documents([{"title": d["title"], "content": d["text"]} for d in PUBLIC])

    index = RelatedSources(chunks(PUBLIC).values(), [GROUP])
    with isolated_chroma() as db:
        kb = Library(client=db, local=True)
        try:
            question = "Where did the composer of Paper Boat die?"
            regular = kb.search(question)
            passages = index.search(kb, question, 2)
            assert [d["title"] for d in passages] == ["Paper Boat", "Alice North"]
            assert passages[1]["content"] == PUBLIC[2]["text"]
            assert kb.search(question) == regular and index.search(kb, " ") == []
            other = RelatedSources(
                chunks(PUBLIC[:-1] + [{"title": "Other", "text": "A different version"}]).values(),
                [],
            )
            with pytest.raises(ValueError, match="Different public collection"):
                other.search(kb, question)
            kb.add_documents([{"title": "New page", "content": "Added after snapshot"}])
            with pytest.raises(ValueError, match="Rebuild"):
                index.search(kb, question)
        finally:
            kb.close()


def test_official_link_and_literal_are_independent_and_never_return_annotations():
    docs = list(chunks(PUBLIC).values())
    idx = RelatedSources(docs, [(GROUP[0], iter(GROUP[1]))])
    for query, source, target, signal, other in [
        ("Where was the director of Summer Road born?", 0, 1, "literal", "groups"),
        ("Where did the composer of Paper Boat die?", 3, 2, "groups", "literal"),
    ]:
        hits = [docs[source], docs[source]]
        expected = [docs[source], docs[target]]
        for kind in ("both", signal):
            found = idx.select(query, hits, links=kind)
            assert found == expected
            found[0]["content"] = "changed"
        for control in ("none", other):
            assert idx.select(query, hits, links=control) == expected[:1]
        assert idx.select(query, hits, 1) == expected[:1]
        assert idx.select(query, []) == []


def test_ambiguous_entity_and_reverse_provenance_and_business_action_filter():
    group = ("Grey Studio", [("Summer Road (film)", "premiere"), ("Paper Boat", "premiere")])
    docs = list(chunks(PUBLIC).values())
    idx = RelatedSources(docs, [group, GROUP])
    assert idx.select("premiere", [docs[0]], links="groups") == [docs[0], docs[3]]
    assert idx.select("Alice North", [docs[2]], links="groups") == [docs[2], docs[3]]
    assert idx.select("Paper Boat 开票", [docs[3]]) == []


@pytest.mark.parametrize("limit", (0, True, 1.2, 21, None))
def test_invalid_budget_cannot_expand_results(limit):
    idx = RelatedSources([], [])
    with pytest.raises(ValueError, match="budget"):
        idx.select("q", [], limit)
    with pytest.raises(ValueError, match="budget"):
        idx.search(None, "q", limit)


def test_no_forged_or_incomplete_sources():
    docs = list(chunks(PUBLIC).values())
    doc = docs[0]
    idx = RelatedSources(docs, [])
    with pytest.raises(ValueError, match="type"):
        idx.select("", docs, links="wrong")
    with pytest.raises(ValueError, match="outside"):
        RelatedSources(docs, [("outside", [("Private", "missing")])])
    with pytest.raises(ValueError, match="duplicate"):
        RelatedSources([doc, doc], [])
    changed = {**doc, "content": "altered"}
    with pytest.raises(ValueError, match="identity"):
        RelatedSources([changed], [])
    with pytest.raises(ValueError, match="Different source"):
        idx.select("", [changed])
    with pytest.raises(ValueError, match="snapshot"):
        idx.select("", [{**doc, "id": "absent"}])
    pieces = list(chunks([{"title": "Book", "text": "x" * 1001}]).values())
    assert len(pieces) == 3
    with pytest.raises(ValueError, match="incomplete"):
        RelatedSources(pieces[1:], [])
    assert RelatedSources(pieces[::-1], []).select("Book", [pieces[0]]) == pieces[:2]


def test_corrupt_author_code_is_rejected_before_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(ref, "BASE", tmp_path)
    (tmp_path / "evaluate_2wiki.py").write_text("raise AssertionError", encoding="utf8")
    with pytest.raises(ValueError, match="Changed SiReRAG"):
        ref.official_score()


def test_strict_evidence_includes_spanning_sentences_and_unresolved_labels():
    row = {"supporting_facts": [("X", 0)], "context": [["X", ["A bc d"]]]}
    titles, spans = ev.labels(row, {"X": 4}, {"X": ["a b", "cD", "Tail"]})
    assert titles == [4] and spans == [[4, [[0, 1]]]]
    example = dict(targets=titles, evidence=spans, linked=[[4, 0], [4, 2]])
    assert ev.outcomes(example, "linked")["all5"]
    assert not ev.outcomes(example, "linked")["sentences"]
    example["linked"].append([4, 1])
    assert ev.outcomes(example, "linked")["sentences"]
    row["supporting_facts"].append(("X", 1))
    example["evidence"] = ev.labels(row, {"X": 4}, {"X": ["a b", "cD", "Tail"]})[1]
    assert not ev.outcomes(example, "linked")["sentences"]


def test_prompts_exclude_gold_context_and_local_replies_are_not_in_reports(tmp_path):
    sample = {(1, 0): {"title": "T", "content": "P", "answer": "hidden"}}
    content = reader.prompt("Q", sample, [[1, 0]])
    assert json.loads(content) == {"question": "Q", "evidence": [{"title": "T", "text": "P"}]}
    path = tmp_path / "answer.json"
    item = reader.checkpoint(
        path, "identity", {"review": "x", "answer_sha256": sha("x"), "completed": True}
    )
    with pytest.raises(ValueError, match="inputs"):
        reader.checkpoint(path, "another")
    result = reader.grade(lambda qa: (qa["predict"] == qa["a"], 1.0), "x", item, content)
    assert result["em"] and result["f1"] == 1.0 and "review" not in result
    item["review"] = "y"
    with pytest.raises(ValueError, match="Mixed"):
        reader.grade(None, "y", item, content)


@pytest.mark.parametrize("error", (TimeoutError(), ResponsesError()))
async def test_failed_answer_is_retained_as_one_attempt_with_zero_credit(error):
    client = SimpleNamespace(completed=0, requests=0, usage={}, response_models={"stale"})

    async def unavailable(**kwargs):
        client.requests += 1
        raise error

    client.create = unavailable
    item = await reader.one(client, "model", "prompt")
    assert item["usage"]["requests"] == 1 and item["observed"] == []
    result = reader.grade(None, "", item, "prompt")
    assert not result["em"] and not result["completed"] and result["f1"] == 0
