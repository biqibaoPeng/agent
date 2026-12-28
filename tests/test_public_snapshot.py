"""Snapshot identity, lifecycle and isolation. No model or network required."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Event

import pytest

from mcp import public_snapshot as public

ARTICLES = [
    {"title": "Summer Road (film)", "text": "The director was Simon Sands."},
    {"title": "Simon Sands", "text": "Simon Sands was born in Narvik."},
    {"title": "Other director", "text": "The director lived in Sicily."},
]
Q = "Where was the director of Summer Road born?"


def test_two_equal_size_public_snapshots_and_same_title_do_not_mix():
    a = deepcopy(ARTICLES)
    b = deepcopy(ARTICLES)
    b[1]["text"] = "Simon Sands was born in Tromsø."
    with (
        public.public_snapshot(a, local=True) as first,
        public.public_snapshot(b, local=True) as second,
    ):
        a[1]["text"] = "New document"
        assert not hasattr(first, "add_documents")
        with pytest.raises(RuntimeError, match="Read-only"):
            first._library.add_documents(b)
        assert first._library.client.database != second._library.client.database
        assert first.search(Q, 2)[1]["content"] == ARTICLES[1]["text"]
        assert second.search(Q, 2)[1]["content"] == b[1]["text"]
        assert first.search("  ") == []
        with pytest.raises(ValueError, match="budget"):
            first.search(Q, 0)
        for budget in (1, 2, 5):
            assert first.search(Q, budget) == first._index.search(first._library, Q, budget)
        first.search(Q, 2)[1]["content"] = "replaced"
        assert first.search(Q, 2)[1]["content"] == ARTICLES[1]["text"]
    with pytest.raises(RuntimeError, match="Closed"):
        first.search(Q)
    with pytest.raises(RuntimeError, match="Closed"):
        second.search(Q)


def test_snapshot_does_not_rescan_or_accept_changed_candidates(monkeypatch):
    with public.public_snapshot(ARTICLES, local=True) as view:

        def fail_get(*args, **kwargs):
            raise AssertionError("unexpected full collection read")

        kb = view._library
        old = kb.candidate_sets

        def changed(*args, **kwargs):
            pools = old(*args, **kwargs)
            for doc in pools[0].documents.values():
                doc["content"] = "not from this snapshot"
            return pools

        monkeypatch.setattr(kb._collection, "get", fail_get)
        assert len(view.search(Q)) == 3
        monkeypatch.setattr(kb, "candidate_sets", changed)
        with pytest.raises(ValueError, match="Different source"):
            view.search(Q)


def test_unexpected_private_storage_change_invalidates_view():
    with public.public_snapshot(ARTICLES, local=True) as view:
        key = next(iter(view._index.chunks))
        view._library._collection.delete(ids=[key])
        with pytest.raises(ValueError, match="snapshot change"):
            view.search(Q)


@pytest.mark.parametrize(
    "articles", [[], [{"title": "x", "text": "  "}], [{"title": "", "text": "OK"}], ARTICLES * 2]
)
def test_bad_source_is_never_published(articles):
    with pytest.raises(ValueError), public.public_snapshot(articles, local=True):
        pytest.fail("invalid snapshot was exposed")


def test_releases_the_isolated_database_on_initialization_and_consumer_errors(monkeypatch):
    created = []
    released = []
    admin = public.chromadb.AdminClient(
        settings=public.chromadb.Settings(anonymized_telemetry=False, is_persistent=False)
    )
    original_create = admin.create_database
    original_delete = admin.delete_database

    def create(name):
        created.append(name)
        return original_create(name)

    def delete(name):
        released.append(name)
        return original_delete(name)

    monkeypatch.setattr(admin, "create_database", create)
    monkeypatch.setattr(admin, "delete_database", delete)
    monkeypatch.setattr(public.chromadb, "AdminClient", lambda **kwargs: admin)
    with (
        pytest.raises(ValueError, match="outside"),
        public.public_snapshot(ARTICLES, [("x", [("unseen", "note")])], local=True),
    ):
        pytest.fail("invalid group forwarded")
    with pytest.raises(LookupError), public.public_snapshot(ARTICLES, local=True):
        raise LookupError
    assert len(created) == 2 and len(set(created)) == 2 and created == released


def test_exit_waits_for_in_flight_search_and_blocks_reuse(monkeypatch):
    started, proceed, closing = Event(), Event(), Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        cm = public.public_snapshot(ARTICLES, local=True)
        view = cm.__enter__()
        original = view._library.candidate_sets

        def block(*args, **kwargs):
            started.set()
            assert proceed.wait(10)
            return original(*args, **kwargs)

        def close():
            closing.set()
            cm.__exit__(None, None, None)

        monkeypatch.setattr(view._library, "candidate_sets", block)
        active = pool.submit(view.search, Q, 2)
        try:
            assert started.wait(10)
            closed = pool.submit(close)
            assert closing.wait(10)
            assert not closed.done()
        finally:
            proceed.set()
        assert active.result(10)[1]["title"] == "Simon Sands"
        closed.result(10)
        with pytest.raises(RuntimeError, match="Closed"):
            view.search(Q)


def test_snapshot_trial_verifies_every_position_and_actual_live_prompt():
    from scripts.verify_public_snapshot import ARCHIVE, metrics, read

    if not (ARCHIVE / "pools.json").exists():
        pytest.skip("Development image without archives")
    sample, test, qa = (read(ARCHIVE / f"{k}.json") for k in ("snapshot", "test", "reader"))
    result = metrics(sample, test, qa)
    assert result["passed"] and result["n"] == 80
    assert result["exact_rebuild"] is False
    assert result["changed"] == {
        "original": ["3c301722808419bf522a"],
        "snapshot": [],
        "checked": [],
    }
    assert result["counts"]["original"] == {"all5": 22, "sentences": 21}
    assert (
        result["counts"]["snapshot"] == result["counts"]["checked"] == {"all5": 75, "sentences": 71}
    )
    first = sample["rows"][0]
    for path, item, value, pattern in (
        (first["snapshot"], "positions", [], "ranking"),
        (first["checked"], "input_sha256", "wrong", "ranking"),
        (first, "order", first["order"][::-1], "order"),
        (first["original"], "us", 0, "timing"),
        (first["snapshot"], "us", first["snapshot"]["us"] + 1, "report"),
    ):
        old = path[item]
        path[item] = value
        with pytest.raises(ValueError, match=pattern):
            metrics(sample, test, qa)
        path[item] = old
