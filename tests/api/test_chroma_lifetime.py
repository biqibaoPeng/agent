"""Testing with many temporary stores must not accumulate process-global engines."""

from unittest.mock import Mock

import pytest
from chromadb.api.shared_system_client import SharedSystemClient

from echomind.retrieval.storage import connect_chroma
from tests.session import isolated_chroma_systems


def test_chroma_teardown_releases_temporary_systems_and_preserves_outer_client(
    tmp_path, monkeypatch
):
    outer = connect_chroma(None, 0, tmp_path / "outer")
    outer.get_or_create_collection("existing")
    engines = SharedSystemClient._identifier_to_system
    before = engines.copy()
    with pytest.raises(RuntimeError, match="simulated fixture failure"):
        with isolated_chroma_systems():
            inner = connect_chroma(None, 0, tmp_path / "inner")
            inner.get_or_create_collection("persisted").add(ids=["row"], embeddings=[[1.0, 0.0]])
            # Clients with the same directory share an engine until teardown.
            shared = connect_chroma(None, 0, tmp_path / "inner")
            assert shared._system is inner._system
            stop = Mock(wraps=inner._system.stop)
            monkeypatch.setattr(inner._system, "stop", stop)
            raise RuntimeError("simulated fixture failure")
    stop.assert_called_once_with()
    assert engines == before
    assert outer.get_collection("existing").count() == 0
    assert connect_chroma(None, 0, tmp_path / "inner").get_collection("persisted").count() == 1
