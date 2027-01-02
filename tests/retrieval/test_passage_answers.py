"""Public question and citation integrity, without contacting a provider."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.archives import verify_v6_archive as archived
from benchmarks.retrieval import verify_passage_answers as study


def read():
    return json.loads(study.ARCHIVE.read_bytes())


def test_complete_live_citation_pairs_match_the_frozen_public_sample():
    data = read()
    archived.validate_inputs(data)
    stats = study.summarize(data)
    assert stats == data["summary"]
    assert stats["pairs"] == len(study.sample()) == 100
    assert sum(stats["changes"].values()) == 100
    assert data["models"] == [data["model"]]
    for arm in study.ARMS:
        counts = stats[arm]
        assert sum(counts[event] for event in study.EVENTS) == 100
        assert counts["cites_relevant"] <= counts["relevant_in_three"]
        assert (
            counts["evidence_supported"] == counts["cites_relevant"] + counts["cites_unjudged_only"]
        )
        assert data["usage"][arm]["requests"] == 100


@pytest.mark.parametrize("field", ["code", "score", "chunk", "order", "sample", "digest", "size"])
def test_changed_retrieval_inputs_stop_the_experiment(field):
    data = read()
    pair = data["pairs"][0]
    hits = pair["hits"]["after"]
    if field == "code":
        data["code"]["service"] = "changed"
    elif field == "score":
        hits[0][1] = float("nan")
    elif field == "chunk":
        hits[0] = hits[1]
    elif field == "order":
        pair["first"] = "after"
    elif field == "sample":
        data["sample"] = "unknown"
    elif field == "digest":
        pair["digest"] = "f" * 64
    else:
        data["pairs"].pop()
    with pytest.raises(ValueError):
        archived.validate_inputs(data)


@pytest.mark.parametrize("bad", ["citation", "event", "provider", "status", "pair", "swap"])
def test_incomplete_measurements_or_attribution_to_a_different_input_are_rejected(bad):
    data = read()
    item = data["answers"][0]["arms"]["before"]
    if bad == "citation":
        item.update(event="evidence_supported", citations=["nonexistent:0"])
    elif bad == "event":
        item.update(event="evidence_supported", citations=[])
    elif bad == "provider":
        data["models"].append("unexpected")
    elif bad == "status":
        data["usage"]["after"]["requests"] -= 1
    elif bad == "pair":
        data["answers"].pop()
    else:
        data["answers"][:2] = reversed(data["answers"][:2])
    with pytest.raises(ValueError):
        study.summarize(data)


@pytest.mark.parametrize("index", [0, 1])
async def test_same_agent_reads_two_sets_of_documents_and_validates_exact_quotes(index):
    order = []
    docs = {
        key: [dict(id=f"{i}:0", title="sample", score=0.5, chunk=0, content="Full example text.")]
        for i, key in enumerate(study.ARMS)
    }

    def fake_client(arm):
        async def answer(**kwargs):
            order.append(arm)
            sent = kwargs["messages"][0]["content"]
            assert docs[arm][0]["id"] in sent and "Full example text." in sent
            quote = "invented text" if arm == "before" else "Full example text."
            body = json.dumps(
                dict(sufficient=True, answer="Example", evidence=[dict(index=0, quote=quote)])
            )
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=body)])

        return SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=answer)))

    clients = {arm: fake_client(arm) for arm in study.ARMS}
    reply = await study.read_pair("test", clients, index, ("Read this example", docs))
    assert order == list(study.ARMS[:: 1 if index == 0 else -1])
    assert reply["arms"]["before"] == {"event": "evidence_invalid", "citations": []}
    assert reply["arms"]["after"] == {"event": "evidence_supported", "citations": ["1:0"]}
    assert "Full example text." not in json.dumps(reply)
