"""Concurrent reads must not touch Chroma's process-wide product telemetry buffer."""

import gc
import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from chromadb.telemetry.product import ProductTelemetryClient

from echomind.observability.chroma_telemetry import DisabledTelemetry
from echomind.retrieval.storage import chroma_settings, connect_chroma


def test_persistent_queries_and_lexical_lookups_have_no_telemetry_queue(tmp_path):
    client = connect_chroma("", 0, tmp_path / "threads")
    component = client._system.instance(ProductTelemetryClient)
    assert isinstance(component, DisabledTelemetry)
    assert not hasattr(component, "batched_events")
    collection = client.get_or_create_collection("concurrent", embedding_function=None)
    collection.add(ids=["first", "second"], embeddings=[[1.0, 0.0], [0.0, 1.0]])

    def read(i):
        if i % 2 == 0:
            return collection.query(query_embeddings=[[1.0, 0.0]], n_results=1)["ids"][0]
        return collection.get(ids=["first"])["ids"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(read, range(128))) == [["first"]] * 128
    gc.collect()


def test_http_client_disables_telemetry_without_changing_the_process_environment(monkeypatch):
    monkeypatch.setenv("CHROMA_PRODUCT_TELEMETRY_IMPL", "external.OtherApp")
    with patch("echomind.retrieval.storage.chromadb.HttpClient") as factory:
        assert connect_chroma("db", 8133, None) is factory.return_value
    settings = factory.call_args.kwargs["settings"]
    assert (
        settings.chroma_product_telemetry_impl
        == "echomind.observability.chroma_telemetry.DisabledTelemetry"
    )
    assert not settings.anonymized_telemetry
    assert settings == chroma_settings()
    assert os.environ["CHROMA_PRODUCT_TELEMETRY_IMPL"] == "external.OtherApp"


def test_noop_does_not_inspect_the_event_or_serialize_the_request():
    event = object()
    client = DisabledTelemetry.__new__(DisabledTelemetry)
    assert client.capture(event) is None


def test_storage_errors_still_propagate(tmp_path):
    with patch(
        "echomind.retrieval.storage.chromadb.PersistentClient",
        side_effect=KeyError("storage"),
    ):
        with pytest.raises(KeyError, match="storage"):
            connect_chroma("", 0, tmp_path)
