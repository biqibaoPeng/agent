"""Exercise absolute retrieval deadlines with synthetic requests. Never use network providers."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from echomind.config import Settings
from echomind.providers.client import before_deadline
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager
from tests.responses_gateway import gateway
from tests.session import session


def manager():
    lookup = AsyncMock(
        return_value=[
            {"id": str(i), "title": "退款", "content": "退款受理条件", "score": 0.9 - i * 0.01}
            for i in range(4)
        ]
    )
    kb = type("KB", (), {"search_handler": staticmethod(lookup)})()
    tools = ToolManager("", client=object())
    tools.register(knowledge_tool(kb))
    return tools, lookup


@pytest.mark.parametrize("mode", ["full", "auto", "adaptive"])
async def test_503_answers_do_not_authorize_tickets_in_adaptive_service(
    mode, tmp_path, local_embeddings
):
    # An actual HTTP gateway replying 503 to every phase, including specialist
    # answers, fallback agents, and the model-assisted status lookup.
    with gateway() as stub:
        stub.fail = True
        config = Settings(
            mode="live",
            provider="openai",
            allowed_hosts=["test"],
            model="fixture",
            api_key="synthetic-test",
            base_url=stub.url,
            admin_key="a" * 26,
            users={"owner": "u" * 26, "other": "v" * 26},
            retrieval_routing=mode,
            data_dir=tmp_path,
        )
        async with session(config) as (http, runtime):

            async def ask(text, conv="faq", key="u"):
                response = await http.post(
                    "/chat",
                    headers={"Authorization": "Bearer " + key * 26},
                    json={"message": text, "conv_id": conv},
                )
                assert response.status_code == 200 and "private upstream" not in response.text
                return response.json()

            def count():
                with runtime.tickets.connection() as db:
                    return db.execute("SELECT count(*) FROM ticket").fetchone()[0]

            first = await ask("忘记账户密码后如何重置？")
            assert first["degraded"] and not first["agents"] and stub.calls
            assert "knowledge_search" in first["trace"]
            if mode == "full":
                assert first["escalated"] and first["ticket_id"] and count() == 1
                return
            assert len(stub.calls) == 2  # intent and answer only
            for reply in [
                first,
                await ask("申请退款要审核多久？"),
                await ask("登录报错且重复扣款", "dual"),
                await ask("包裹一直没到该怎么办？", "delivery"),
            ]:
                assert reply["degraded"] and not reply["agents"] and not reply["ticket_id"]
                assert (
                    not reply["escalated"] and not reply["sources"] and not reply["knowledge_used"]
                )
                assert (
                    "answer_unavailable" in reply["trace"] and "create_ticket" not in reply["trace"]
                )
                assert "稍后重试" in reply["response"] and "转人工" in reply["response"]
                assert "retrieval_provider_fallback" in reply["trace"]
                assert not any(event.startswith("retrieval_budget_") for event in reply["trace"])
            assert all(
                "搜索子查询" not in body["input"][0]["content"]
                and "按相关性打分" not in body["input"][0]["content"]
                for _, _, body in stub.calls
            )
            refused = await ask("不要转人工，退款什么时候到账？")
            assert refused["degraded"] and "转人工" not in refused["response"]
            assert not refused["escalated"] and count() == 0
            before = len(stub.calls)
            request = await ask("请帮我转人工客服")
            ticket = request["ticket_id"]
            assert ticket and request["escalated"] and len(stub.calls) == before and count() == 1
            lookup = await ask("查询工单 " + ticket)
            foreign = await ask("查询工单 " + ticket, key="v")
            assert "open" in lookup["response"] and "未找到" in foreign["response"]
            assert len(stub.calls) == before and not lookup["degraded"] and not foreign["degraded"]
            assert all(r["trace"] == ["intent", "ticket_status"] for r in (lookup, foreign))
            question = f"请问工单 {ticket} 的进度如何？"
            lookup = await ask(question)
            foreign = await ask(question, key="v")
            assert "open" in lookup["response"] and "未找到" in foreign["response"]
            assert all("ticket_lookup_fallback" in r["trace"] for r in (lookup, foreign))
            assert count() == 1
            urgent = await ask("紧急，账号被盗", "urgent")
            assert urgent["escalated"] and count() == 2


@pytest.mark.parametrize("imported", [False, True])
async def test_final_answer_failure_creates_no_ticket_even_after_ingest(
    tmp_path, local_embeddings, imported
):
    with gateway() as stub:
        config = Settings(
            mode="live",
            provider="openai",
            allowed_hosts=["test"],
            model="fixture",
            api_key="synthetic-test",
            base_url=stub.url,
            admin_key="a" * 26,
            users={"owner": "u" * 26},
            retrieval_routing="auto",
            data_dir=tmp_path,
        )
        async with session(config) as (http, runtime):
            if imported:
                await runtime.ingest([{"title": "其他问题", "content": "服务时间为工作日。"}])
            reply = stub.reply

            def fail_after_intent(body):
                output = reply(body)
                if "客服意图分析专家" in body["input"][0]["content"]:
                    stub.fail = True
                return output

            stub.reply = fail_after_intent
            result = await http.post(
                "/chat",
                headers={"Authorization": "Bearer " + "u" * 26},
                json={"message": "退款多久审核"},
            )
            assert result.status_code == 200
            data = result.json()
            assert ("retrieval_direct" in data["trace"]) is not imported
            assert (
                "answer_unavailable" in data["trace"]
                and "retrieval_provider_fallback" not in data["trace"]
            )
            assert data["degraded"] and not data["escalated"] and not data["ticket_id"]
            assert not data["agents"] and not data["sources"] and not data["knowledge_used"]
            calls = [r[2]["input"][0]["content"] for r in stub.calls]
            assert sum(p.startswith("参考数据") for p in calls) == 2
            with runtime.tickets.connection() as db:
                assert db.execute("SELECT count(*) FROM ticket").fetchone()[0] == 0


async def test_intent_outage_keeps_evidence_and_allows_later_recovery(tmp_path, local_embeddings):
    with gateway() as stub:
        config = Settings(
            mode="live",
            provider="openai",
            allowed_hosts=["test"],
            model="fixture",
            api_key="synthetic-test",
            base_url=stub.url,
            admin_key="a" * 26,
            users={"owner": "u" * 26},
            retrieval_routing="auto",
            data_dir=tmp_path,
        )
        async with session(config) as (http, runtime):
            recognizer = runtime.chat.pipeline.orch.recognizer
            original = recognizer._llm_recognize

            async def transient(*args, **kwargs):
                stub.fail = True
                try:
                    return await original(*args, **kwargs)
                finally:
                    stub.fail = False

            async def ask(conv):
                result = await http.post(
                    "/chat",
                    headers={"Authorization": "Bearer " + "u" * 26},
                    json={"message": "申请退款后多久可以审核？", "conv_id": conv},
                )
                assert result.status_code == 200
                return result.json()

            recognizer._llm_recognize = transient
            failed = await ask("initial")
            assert failed["degraded"] and not failed["escalated"] and not failed["ticket_id"]
            assert failed["sources"][0]["title"] == "退款政策" and len(stub.calls) == 2
            assert failed["trace"] == [
                "intent",
                "retrieval_provider_fallback",
                "knowledge_search",
                "evidence_supported",
            ]
            recognizer._llm_recognize = original
            healthy = await ask("resumed")
            assert "客服意图分析专家" in stub.calls[2][-1]["input"][0]["content"]
            assert not healthy["degraded"] and "retrieval_provider_fallback" not in healthy["trace"]
            assert healthy["sources"][0]["title"] == "退款政策"


async def test_failed_provider_preserves_filtered_original_search_and_does_not_disable_later_calls():
    tools, lookup = manager()
    tools.rewrite_query = AsyncMock(return_value=["退款"])
    tools._rerank = AsyncMock(return_value=([], False))
    options = {"allow_generation": False, "probe_original": True}
    result = await tools.search_with_rewrite("knowledge_search", "退款", top_k=3, **options)
    assert result.success and not result.direct and not result.reranked
    assert not result.budget_stage and len(result.data) == 3
    filtered = await tools.search_with_rewrite("knowledge_search", "注销账户", **options)
    assert filtered.success and not filtered.data
    assert lookup.await_count == 2
    tools.rewrite_query.assert_not_called()
    tools._rerank.assert_not_called()
    await tools.search_with_rewrite("knowledge_search", "退款", top_k=3)
    tools.rewrite_query.assert_awaited_once()
    tools._rerank.assert_awaited_once()


async def test_expired_budget_skips_optional_generation_and_reuses_original_once():
    tools, lookup = manager()
    tools.rewrite_query = AsyncMock()
    tools._rerank = AsyncMock()
    result = await tools.search_with_rewrite(
        "knowledge_search",
        "退款",
        3,
        probe_original=True,
        optional_until=asyncio.get_running_loop().time() - 1,
    )
    assert not result.direct and result.success and result.budget_stage == "rewrite"
    assert [x["id"] for x in result.data] == ["0", "1", "2"]
    lookup.assert_awaited_once()
    tools.rewrite_query.assert_not_called()
    tools._rerank.assert_not_called()


async def test_rank_cancellation_not_a_new_rewrite_or_recall():
    tools, lookup = manager()
    tools.rewrite_query = AsyncMock(return_value=["退款"])
    cancelled = asyncio.Event()

    async def stall(*args):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    tools._rerank = stall
    deadline = asyncio.get_running_loop().time() + 0.12
    result = await tools.search_with_rewrite("knowledge_search", "退款", 3, optional_until=deadline)
    assert cancelled.is_set()
    assert result.success and result.budget_stage == "rerank" and not result.reranked
    assert [x["id"] for x in result.data] == ["0", "1", "2"]
    lookup.assert_awaited_once()
    tools.rewrite_query.assert_awaited_once()


async def test_concurrent_lookups_share_docs_only_not_cancellation_budget_or_final_ranking():
    tools, lookup = manager()
    entered, resume = asyncio.Event(), asyncio.Event()

    async def hold(*args):
        entered.set()
        await resume.wait()
        return lookup.return_value

    lookup.side_effect = hold
    tools.rewrite_query = AsyncMock(return_value=["退款"])
    tools._rerank = AsyncMock(return_value=(lookup.return_value[::-1][:3], True))
    now = asyncio.get_running_loop().time()

    async def ask(until):
        return await tools.search_with_rewrite(
            "knowledge_search", "退款", top_k=3, probe_original=True, optional_until=until
        )

    # Ambiguous original hits must be ranked only for callers with time remaining.
    leader = asyncio.create_task(ask(now + 10))
    await asyncio.wait_for(entered.wait(), 2)
    waiters = [asyncio.create_task(ask(now - 1)) for _ in range(20)]
    await asyncio.sleep(0)
    cancelled = waiters.pop()
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    resume.set()
    normal, *limited = await asyncio.gather(leader, *waiters)
    assert normal.reranked and not normal.budget_stage and normal.data[0]["id"] == "3"
    for response in limited:
        assert response.budget_stage == "rewrite" and not response.reranked
        assert [v["id"] for v in response.data] == ["0", "1", "2"]
    limited[0].data[0]["title"] = "private change"
    assert limited[1].data[0]["title"] == "退款"
    assert tools.get_stats()["knowledge_search"]["cache_hits"] == 19
    tools.rewrite_query.assert_awaited_once()
    tools._rerank.assert_awaited_once()
    lookup.assert_awaited_once()


@pytest.mark.parametrize("probe", [True, False])
@pytest.mark.parametrize("failure", ["deadline", "unavailable"])
async def test_rank_failure_preserves_original_document_before_unrelated_rewrites(probe, failure):
    tools, lookup = manager()
    original = {"id": "policy", "title": "退款", "content": "退款审核时限", "score": 0.21}
    unrelated = [
        {"id": str(i), "title": "其他", "content": "其他条款", "score": 0.99 - i * 0.01}
        for i in range(4)
    ]

    async def by_query(params, context):
        if params["query"] == "退款":
            return [original]
        return [{**original, "score": 0.65}, *unrelated]

    lookup.side_effect = by_query
    tools.rewrite_query = AsyncMock(return_value=["退款", "其他条款"])
    called = asyncio.Event()

    async def rank(query, candidates, k):
        called.set()
        if failure == "deadline":
            await asyncio.Event().wait()
        return candidates[:k], False

    tools._rerank = rank
    result = await tools.search_with_rewrite(
        "knowledge_search",
        "退款",
        3,
        probe_original=probe,
        optional_until=asyncio.get_running_loop().time() + 0.2,
    )
    assert called.is_set() and lookup.await_count == 2
    assert result.success and not result.reranked and not result.direct
    assert result.budget_stage == ("rerank" if failure == "deadline" else None)
    assert result.data == [original, *unrelated[:2]]


async def test_deadline_is_shared_and_never_stops_required_knowledge_lookup():
    tools, lookup = manager()
    tools.rewrite_query = AsyncMock(return_value=["退款"])
    tools._rerank = AsyncMock()

    async def slow_lookup(*args):
        await asyncio.sleep(0.12)
        return lookup.return_value

    lookup.side_effect = slow_lookup
    deadline = asyncio.get_running_loop().time() + 0.06
    result = await tools.search_with_rewrite("knowledge_search", "退款", 3, optional_until=deadline)
    assert result.success and result.budget_stage == "rerank" and len(result.data) == 3
    tools._rerank.assert_not_called()
    tools.rewrite_query.assert_awaited_once()


async def test_unrelated_timeout_and_caller_cancellation_propagate():
    until = asyncio.get_running_loop().time() + 30
    failure = AsyncMock(side_effect=TimeoutError("dependency"))
    with pytest.raises(TimeoutError, match="dependency"):
        await before_deadline(until, failure)
    started = asyncio.Event()

    async def stall():
        started.set()
        await asyncio.Event().wait()

    call = asyncio.create_task(before_deadline(until, stall))
    await started.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call


@pytest.mark.parametrize("mode, expected", [("full", 504), ("adaptive", 200)])
async def test_slow_rewrite_preserves_checked_sources_without_writes_or_background_calls(
    mode, expected, local_embeddings, tmp_path
):
    with gateway() as stub:
        config = Settings(
            mode="live",
            provider="openai",
            allowed_hosts=["test"],
            model="fixture",
            api_key="synthetic-test",
            base_url=stub.url,
            admin_key="a" * 26,
            users={"user": "u" * 26},
            retrieval_routing=mode,
            chat_timeout=2,
            data_dir=tmp_path,
        )
        cancelled = asyncio.Event()

        async def stalled_rewrite(*args, **kwargs):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async with session(config) as (http, runtime):
            runtime.tools.rewrite_query = stalled_rewrite
            response = await http.post(
                "/chat",
                headers={"Authorization": "Bearer " + "u" * 26},
                json={"message": "订单号 SF12345678901，退款需要多久审核？"},
            )
            assert response.status_code == expected
            assert cancelled.is_set()
            with runtime.tickets.connection() as db:
                assert db.execute("SELECT count(*) FROM ticket").fetchone()[0] == 0
            if mode == "adaptive":
                data = response.json()
                assert data["degraded"] and not data["escalated"]
                assert data["sources"][0]["title"] == "退款政策"
                assert "evidence_supported" in data["trace"]
                assert "retrieval_budget_rewrite" in data["trace"]
                assert "retrieval_direct" not in data["trace"]
                assert runtime.tools.get_stats()["knowledge_search"]["total"] == 1
                metrics = (
                    await http.get("/metrics", headers={"Authorization": "Bearer " + "a" * 26})
                ).text
                assert 'echomind_retrieval_budget_exhausted_total{stage="rewrite"} 1.0' in metrics
                assert 'echomind_chat_retrieval_total{route="full"} 1.0' in metrics
                assert "SF12345678901" not in metrics


@pytest.mark.parametrize(
    "provider,strategy,policy,fusion,active",
    [
        ("openai", "retrieval", "verified", "confidence", True),
        ("anthropic", "retrieval", "verified", "confidence", False),
        ("openai", "static", "verified", "confidence", False),
        ("openai", "retrieval", "legacy", "confidence", False),
        ("openai", "retrieval", "verified", "rrf", False),
    ],
)
def test_auto_scope_respects_unmeasured_configurations(provider, strategy, policy, fusion, active):
    config = Settings(
        mode="live",
        provider=provider,
        api_key="synthetic",
        model="placeholder",
        base_url="https://test.invalid",
        admin_key="a" * 24,
        users={"user": "u" * 24},
        allowed_hosts=["test"],
        intent_strategy=strategy,
        evidence_policy=policy,
        knowledge_fusion=fusion,
        retrieval_routing="auto",
    )
    assert config.adaptive_retrieval is active


def test_data_signature_uses_all_chunk_identities_even_after_reopening():
    from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
    from echomind.retrieval.knowledge_base import KnowledgeBase

    with isolated_chroma() as db:
        kb = KnowledgeBase(client=db, local=True)
        try:
            assert kb.calibrated_corpus()
            docs = kb._collection.get(limit=1)
            text = docs["documents"][0]
            title = docs["metadatas"][0]["title"]
            assert kb.add_documents([{"title": title, "content": text}]) == 0
            assert kb.calibrated_corpus()
        finally:
            kb.close()
        reopened = KnowledgeBase(client=db, local=True)
        try:
            assert reopened.calibrated_corpus()
            assert reopened.add_documents([{"title": title, "content": text + " 新条款。"}]) == 1
            assert not reopened.calibrated_corpus()
            reopened._collection.delete(ids=docs["ids"])
            assert reopened.doc_count == 6
        finally:
            reopened.close()
        changed = KnowledgeBase(client=db, local=True)
        try:
            assert changed.doc_count == 6 and not changed.calibrated_corpus()
        finally:
            changed.close()


async def test_version_change_during_probe_drops_stale_hit():
    tools, lookup = manager()
    started, finish = asyncio.Event(), asyncio.Event()

    async def hold(*args):
        if not started.is_set():
            started.set()
            await finish.wait()
            return [{"title": "退款", "content": "旧值", "score": 0.95}]
        return [{"title": "退款", "content": "新值", "score": 0.95}]

    lookup.side_effect = hold
    tools.rewrite_query = AsyncMock(return_value=["退款"])
    request = asyncio.create_task(
        tools.search_with_rewrite("knowledge_search", "退款", 3, probe_original=True)
    )
    await started.wait()
    tools.invalidate()
    finish.set()
    result = await request
    assert not result.direct
    assert result.data[0]["content"] == "新值"
    assert lookup.await_count == 2


async def test_ingestion_disables_auto_for_existing_pipeline_and_new_evaluator(
    local_embeddings, tmp_path
):
    with gateway() as stub:
        config = Settings(
            mode="live",
            provider="openai",
            base_url=stub.url,
            model="synthetic",
            api_key="synthetic",
            admin_key="a" * 26,
            users={"a": "u" * 26, "b": "v" * 26},
            data_dir=tmp_path,
            allowed_hosts=["test"],
            retrieval_routing="auto",
        )
        async with session(config) as (http, runtime):

            async def ask(user, query):
                return (
                    await http.post(
                        "/chat",
                        headers={"Authorization": "Bearer " + user * 26},
                        json={"message": query, "conv_id": "faq"},
                    )
                ).json()

            assert "retrieval_direct" in (await ask("u", "退款多久审核"))["trace"]
            assert runtime.kb.calibrated_corpus()
            result = await runtime.ingest([{"title": "补充资料", "content": "周一营业。"}])
            assert result["added_chunks"] == 1 and not runtime.kb.calibrated_corpus()
            assert "retrieval_direct" not in (await ask("v", "退款多久审核？"))["trace"]
            prompts = [r[2]["input"][0]["content"] for r in stub.calls]
            assert sum("搜索子查询" in p for p in prompts) == 1
            # The evaluator has an independent registry, but must observe corpus changes.
            tools = runtime.evaluator()._orchestrator.tools
            evaluated = await tools.search_with_rewrite(
                "knowledge_search",
                "退款多久审核",
                3,
                probe_original=True,
                optional_until=asyncio.get_running_loop().time() - 1,
            )
            assert not evaluated.direct and not evaluated.budget_stage
            body = (
                await http.get("/metrics", headers={"Authorization": "Bearer " + "a" * 26})
            ).text
            for route in ("direct", "full"):
                assert 'echomind_chat_retrieval_total{route="' + route + '"} 1.0' in body


@pytest.mark.parametrize("strategy", ["retrieval", "static"])
async def test_expired_intent_keeps_local_vote_and_does_not_poison_cache(strategy):
    from echomind.intent.models import IntentCategory
    from echomind.intent.recognizer import IntentRecognizer

    recognizer = IntentRecognizer("", client=object(), intent_strategy=strategy)
    recognizer._llm_recognize = AsyncMock(
        return_value={"intent": IntentCategory.BILLING, "confidence": 0.99}
    )
    text = "申请退款"
    past = asyncio.get_running_loop().time() - 1
    first = await recognizer.recognize(text, model_until=past)
    assert first.intent is IntentCategory.BILLING and first.provider_failed and first.budget_expired
    recognizer._llm_recognize.assert_not_called()
    second = await recognizer.recognize(text)
    assert second.intent is IntentCategory.BILLING and not second.provider_failed
    assert not second.budget_expired
    recognizer._llm_recognize.assert_awaited_once()
    explicit = await recognizer.recognize("转人工", model_until=past)
    assert explicit.intent is IntentCategory.ESCALATION
    assert not explicit.provider_failed and not explicit.budget_expired


async def test_slow_intent_returns_verified_answer_with_safe_degradation(
    local_embeddings, tmp_path
):
    with gateway() as stub:
        config = Settings(
            mode="live",
            provider="openai",
            base_url=stub.url,
            model="fixture",
            api_key="synthetic",
            admin_key="a" * 26,
            users={"test": "u" * 26},
            data_dir=tmp_path,
            chat_timeout=2,
            allowed_hosts=["test"],
            retrieval_routing="auto",
        )
        async with session(config) as (http, runtime):
            cancelled = asyncio.Event()

            async def stalled(*args):
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

            runtime.chat.pipeline.orch.recognizer._llm_recognize = stalled
            result = await http.post(
                "/chat",
                headers={"Authorization": "Bearer " + "u" * 26},
                json={"message": "申请退款后多久可以审核？"},
            )
            assert result.status_code == 200 and cancelled.is_set()
            reply = result.json()
            assert reply["degraded"] and not reply["escalated"]
            assert "retrieval_budget_intent" in reply["trace"]
            assert "retrieval_budget_rewrite" in reply["trace"]
            assert "retrieval_direct" not in reply["trace"]
            assert "evidence_supported" in reply["trace"]
            assert len(stub.calls) == 1 and reply["sources"][0]["title"] == "退款政策"
