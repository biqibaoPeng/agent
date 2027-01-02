"""Exercise mixed-index storage with an embedded Chroma collection and actual metadata filters."""

import pytest

from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
from echomind.memory.episode_links import MAX_MATCHES
from echomind.memory.episode_ranking import Episode
from echomind.memory.episode_subjects import SCHEMA, subject_filter, subject_key, subject_metadata
from echomind.memory.manager import MemoryManager
from echomind.memory.models import Message, MsgRole


def test_materialized_keys_are_scoped_and_have_no_plaintext_content():
    fields = subject_metadata("owner", "海棠店的常用配色是翡翠绿。")
    assert fields == {"link_schema": SCHEMA, "link_subject": subject_key("owner", "海棠店")}
    assert fields != subject_metadata("other", "海棠店的常用配色是翡翠绿。")
    assert subject_metadata("owner", "海棠店的密码是口令。")["link_subject"] == "-"
    assert subject_metadata("owner", "海棠店的常用配色是什么？")["link_subject"] == "-"
    assert subject_key("owner", "Store Name") == subject_key("owner", "store name")
    assert subject_filter("owner", "海棠店")["$and"][0] == {"user_id": "owner"}


@pytest.mark.parametrize(
    "links,host,mode,indexed",
    [
        (True, "", "temporal", True),
        (False, "", "temporal", False),
        (True, "remote", "temporal", False),
        (True, "", "semantic", False),
    ],
)
async def test_archive_marks_only_configured_embedded_collection(links, host, mode, indexed):
    with isolated_chroma() as db:
        manager = MemoryManager(
            chroma=db, local=True, chroma_host=host, memory_links=links, memory_retrieval=mode
        )
        try:
            text = "海棠店的常用配色是翡翠绿。"
            await manager._archive("alice", "session", Message(MsgRole.USER, text), text)
            row = manager._episodic.get(where={"user_id": "alice"})["metadatas"][0]
            assert ("link_schema" in row) == ("link_subject" in row) == indexed
            if indexed:
                assert row["link_subject"] == subject_key("alice", "海棠店")
        finally:
            await manager.close()


async def test_mixed_lookup_keeps_newer_legacy_fact_despite_many_incoming_mentions():
    with isolated_chroma() as db:
        manager = MemoryManager(chroma=db, local=True, memory_links=True)
        try:
            collection = manager._episodic
            root = Episode("我的常用门店是海棠店。", 1, "2026-01-01")
            items = []

            def put(owner, text, order, schema=SCHEMA):
                meta = {"user_id": owner, "window_us": order, "window_day": "2026-01-01"}
                if schema is not None:
                    meta.update(subject_metadata(owner, text))
                    meta.update(link_schema=schema)
                    if schema != SCHEMA:
                        meta.update(link_subject="old-format")
                items.append((text, meta))

            for i in range(MAX_MATCHES + 3):
                put("alice", f"我的选项{i}是海棠店。", i + 1)
            put("alice", "海棠店的常用配色是青绿色。", 3)
            put("alice", "海棠店的常用配色是浅蓝色。", 5, None)
            put("alice", "海棠店的常用配色是浅蓝色。", 4, SCHEMA + 1)
            put("bob", "海棠店的常用配色是紫红色。", 12)
            put("bob", "海棠店的常用配色是米黄色。", 13, None)
            collection.add(
                ids=[str(i) for i in range(len(items))],
                documents=[x[0] for x in items],
                metadatas=[x[1] for x in items],
            )
            lookup = {"where_document": {"$contains": "海棠店"}, "limit": MAX_MATCHES + 1}
            assert (
                len(collection.get(**lookup, where={"user_id": "alice"})["ids"]) == MAX_MATCHES + 1
            )
            trimmed = collection.get(**lookup, where=subject_filter("alice", "海棠店"))
            assert len(trimmed["ids"]) == 3
            assert {m["user_id"] for m in trimmed["metadatas"]} == {"alice"}
            q = "我上次说的常用门店的常用配色是什么？"
            result = manager._linked_history("alice", q, [root])
            assert result == [root, Episode("海棠店的常用配色是浅蓝色。", 5, "2026-01-01")]
        finally:
            await manager.close()
