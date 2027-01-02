"""Production layout selection, idempotent rollback and the public index builder."""

from contextlib import closing
from unittest.mock import Mock

import pytest

from benchmarks.retrieval.passage_index import write_index
from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
from echomind.retrieval.encoders.e5 import E5Encoder
from echomind.retrieval.knowledge_base import KnowledgeBase
from echomind.retrieval.passages.factory import open_passages
from echomind.retrieval.passages.index import PassageKnowledgeBase
from echomind.retrieval.passages.layout import (
    LAYOUT,
    WindowKnowledgeBase,
    split_passage,
)
from echomind.retrieval.storage import LocalEmbedding


class Encoder(LocalEmbedding):
    collection_name = E5Encoder.collection_name
    collection = E5Encoder.collection

    def query(self, text):
        return self([text])[0]


@pytest.mark.parametrize(
    "body", ["", "workshop " * 200, "a" * 1500, "a" * 1501, "操作说明" * 400, "abc\n" * 900]
)
def test_paragraph_split_is_lossless_on_nonempty_sections(body):
    parts = split_passage(body)
    assert "".join(parts) == body
    assert all(len(p) <= (500 if "操作" in body else 1500) for p in parts)
    if len(body) == 1500:
        assert len(parts) == 1


@pytest.mark.parametrize("first", [True, False])
def test_fresh_legacy_and_rollback_keep_ingestion_immutable(first):
    docs = [
        {"title": "Guide", "content": "The room has thirty seats. " * 49 + "Booking closes Monday."}
    ]
    enc = Encoder()
    with isolated_chroma() as client:

        def connect(quality):
            return closing(
                open_passages(quality=quality, encoder=enc, client=client, fusion="passage")
            )

        with connect(first) as store:
            name = store._collection.name
            assert name == (LAYOUT if first else enc.collection_name)
            assert store.add_documents(docs) == (1 if first else 3)
            count = store.doc_count
            assert enc.collection_name == E5Encoder.collection_name
        for quality in [not first, first]:
            with connect(quality) as store:
                assert type(store) is (
                    WindowKnowledgeBase
                    if first
                    else (PassageKnowledgeBase if quality else KnowledgeBase)
                )
                assert store._collection.name == name
                assert store.add_documents(docs) == 0 and store.doc_count == count
                assert store.rank_depth(10) == (20 if first and quality else 45)
                assert store.rank_prior() == (6 if first and quality else 8)
                assert any("Booking" in r["content"] for r in store.search("Booking closes Monday"))
        assert [str(n) for n in client.list_collections()] == [name]


def test_reject_different_encoder_before_loading():
    with pytest.raises(ValueError, match="E5"):
        open_passages(client=Mock(), encoder=LocalEmbedding(), quality=True)


def test_builder_resumes_without_embedding_old_rows_and_rejects_mutation():
    with isolated_chroma() as client:
        encoder = Encoder()
        store = encoder.collection(client)
        model = Mock(side_effect=encoder)
        rows = [("abc:0", "a", {"title": "x"}), ("abc:1", "b", {"title": "x"})]
        write_index(store, model, iter(rows[:1]))
        write_index(store, model, iter(rows))
        assert [c.args[0] for c in model.call_args_list] == [["a"], ["b"]]
        write_index(store, model, iter(rows))
        assert model.call_count == 2
        with pytest.raises(ValueError, match="Inconsistent"):
            write_index(store, model, iter([("abc:0", "other", {"title": "x"})]))
        with pytest.raises(ValueError, match="mixed"):
            write_index(store, model, iter(rows[:1]))
