"""Exercise the real ticket store with catalog and passage tools during answer outages."""

from unittest.mock import Mock

import pytest

from benchmarks.retrieval.verify_retrieval_service import CASES
from echomind.config import Settings
from echomind.retrieval.catalog import models as knowledge_catalog
from echomind.retrieval.encoders import e5 as knowledge_e5
from echomind.retrieval.encoders import reranker as knowledge_reranker
from echomind.retrieval.storage import LocalEmbedding
from tests.responses_gateway import gateway, text_output
from tests.session import session


@pytest.mark.parametrize("profile", ["catalog", "passage"])
@pytest.mark.parametrize("failure", ["all", "answer"])
async def test_provider_outage_is_not_implicit_handoff(
    profile, failure, tmp_path, local_embeddings, monkeypatch
):
    # Replace only model weights. Exercise Chroma, ingestion, /search, /chat and SQLite.
    class Encoder(LocalEmbedding):
        collection = knowledge_e5.E5Encoder.collection
        collection_name = (
            knowledge_e5.E5Encoder.collection_name
            if profile == "passage"
            else knowledge_catalog.CatalogEncoder.collection_name
        )

        def query(self, text):
            return self([text])[0]

    ranker = Mock()
    ranker.score.side_effect = lambda q, hits: list(range(len(hits), 0, -1))
    if profile == "catalog":
        monkeypatch.setattr(knowledge_catalog, "CatalogEncoder", Mock(return_value=Encoder()))
        monkeypatch.setattr(knowledge_catalog, "CatalogReranker", Mock(return_value=ranker))
        models = dict(knowledge_catalog_dir=tmp_path)
    else:
        monkeypatch.setattr(knowledge_e5, "E5Encoder", Mock(return_value=Encoder()))
        monkeypatch.setattr(knowledge_reranker, "BgeReranker", Mock(return_value=ranker))
        models = dict(knowledge_e5_dir=tmp_path, knowledge_reranker_dir=tmp_path)
    with gateway() as stub:
        config = Settings(
            mode="live",
            provider="openai",
            api_key="synthetic-test",
            model="fixture",
            base_url=stub.url,
            allowed_hosts=["test"],
            admin_key="a" * 26,
            users={"owner": "u" * 26},
            data_dir=tmp_path,
            knowledge_fusion=profile,
            retrieval_routing="auto",
            **models,
        )
        assert not config.adaptive_retrieval
        async with session(config) as (http, runtime):
            cases = CASES[profile]
            await runtime.ingest([dict(title=t, content=d) for t, d, *_ in cases])
            headers = {"Authorization": "Bearer " + "u" * 26}
            query = cases[0][2]
            result = await http.post(
                "/search", headers=headers, params={"query": query, "top_k": 3}
            )
            assert result.raise_for_status().json()["results"]
            reply = stub.reply

            def failing_answer(body):
                prompt = body["input"][0]["content"]
                if prompt.startswith("You classify customer messages"):
                    return text_output('{"intent":"query","confidence":0.98}')
                output = reply(body)
                if "搜索子查询" in prompt:
                    stub.fail = True
                return output

            stub.fail = failure == "all"
            stub.reply = failing_answer

            async def ask(message):
                response = await http.post(
                    "/chat", headers=headers, json={"message": message, "conv_id": "incident"}
                )
                assert response.status_code == 200
                return response.json()

            def tickets():
                with runtime.tickets.connection() as db:
                    return db.execute("SELECT count(*) FROM ticket").fetchone()[0]

            failed = await ask(query)
            assert stub.fail and "knowledge_search" in failed["trace"]
            assert failed["degraded"] and not failed["agents"]
            assert tickets() == 0
            assert not failed["escalated"] and not failed["ticket_id"]
            assert (
                "answer_unavailable" in failed["trace"] and "create_ticket" not in failed["trace"]
            )
            assert "retrieval_direct" not in failed["trace"]
            assert "retrieval_provider_fallback" not in failed["trace"]
            assert not failed["knowledge_used"] and not failed["sources"]
            assert "转人工" in failed["response"]
            calls = len(stub.calls)
            first = await ask("转人工")
            again = await ask("转人工")
            assert first["escalated"] and first["ticket_id"] == again["ticket_id"]
            assert tickets() == 1 and len(stub.calls) == calls
            assert runtime.tickets.get(first["ticket_id"], "owner")["reason"] == "requested"


@pytest.mark.parametrize("question", ["包裹显示签收但我没收到", "快递超过 7 天还没收到，我要投诉"])
async def test_lookup_survives_shipping_answer_outage_without_false_citation(
    question, tmp_path, local_embeddings
):
    with gateway() as stub:
        config = Settings(
            mode="live",
            provider="openai",
            api_key="synthetic-test",
            model="fixture",
            base_url=stub.url,
            allowed_hosts=["test"],
            admin_key="a" * 26,
            users={"owner": "u" * 26},
            data_dir=tmp_path,
        )
        async with session(config) as (http, runtime):
            lookup = runtime.tools.search_with_rewrite
            results = []

            async def inspect(*args, **kwargs):
                result = await lookup(*args, **kwargs)
                results.append(result)
                return result

            runtime.tools.search_with_rewrite = inspect
            stub.fail = True
            result = await http.post(
                "/chat",
                headers={"Authorization": "Bearer " + "u" * 26},
                json={"message": question},
            )
            data = result.raise_for_status().json()
            assert len(results) == 1 and results[0].success
            assert "订单查询" in [d["title"] for d in results[0].data]
            assert data["degraded"] and not data["ticket_id"] and not data["escalated"]
            assert not data["sources"] and not data["knowledge_used"]
            assert "answer_unavailable" in data["trace"]
            assert "retrieval_provider_fallback" in data["trace"]
            assert len(stub.calls) == 2
            with runtime.tickets.connection() as db:
                assert db.execute("SELECT count(*) FROM ticket").fetchone()[0] == 0
