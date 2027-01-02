"""Paired Live compaction and fresh-session /chat on isolated synthetic histories."""

import argparse
import asyncio
import json
import re
import secrets
import tempfile
import time
from contextlib import AsyncExitStack
from pathlib import Path

import httpx

from api.factory import create_app
from benchmarks.grounding.evidence_benchmark import digest, usage
from benchmarks.memory.benchmark_memory import ContextClient
from benchmarks.memory.check_memory_writes import disposable_redis
from benchmarks.memory.lightmem_cases import ARMS, DATA, fixtures, grade
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.routing.audit_route_transfer import configure_encoder, limit_embedding_threads
from benchmarks.routing.benchmark_routing import operational_counts
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.config import ROOT
from echomind.memory.personal_recall import eligible


class MeasuredSummaryClient(ContextClient):
    def begin(self, marker):
        self.history = ""
        self.marker = marker
        self.exposed = False
        self.response_models.clear()
        self.prompts = []

    async def create(self, **kwargs):
        payload = json.dumps(kwargs, ensure_ascii=False, default=str)
        if self.marker and self.marker in payload:
            self.exposed = True
            raise ValueError("Unmasked material in Live request")
        content = kwargs["messages"][0]["content"]
        if isinstance(content, str) and content.startswith("总结对话的已知事实"):
            self.prompts.append(sha(content))
        return await super().create(**kwargs)


def delta(provider, before):
    cost = usage(provider)
    cost.subtract(before)
    return dict(cost)


def metadata(settings):
    return dict(
        model=settings.model,
        driver=sha(Path(__file__).read_text(encoding="utf8")),
        code=experiment_digest(),
        fixtures=DATA,
        redis="docker",
        timeout_s=45,
        arms=list(ARMS),
    )


async def service(stack, settings, arm, entries):
    users = {f"{arm}-{i}": secrets.token_hex(24) for i in range(len(entries))}
    db = stack.enter_context(isolated_chroma())
    config = settings.model_copy(
        update=dict(
            users=users,
            memory_summary=arm,
            data_dir=settings.data_dir / arm,
            memory_retrieval="temporal",
            enable_profiles=False,
            chat_timeout=45,
            monitor_interval=3600,
        )
    )
    provider = MeasuredSummaryClient(api_key=settings.api_key, base_url=settings.base_url)
    stack.push_async_callback(provider.close)
    app = create_app(config, client=provider, chroma_client=db)
    await stack.enter_async_context(app.router.lifespan_context(app))
    client = await stack.enter_async_context(
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
        )
    )
    runtime = app.state.runtime
    mem = runtime.memory
    require(
        mem.memory_summary == arm and mem._redis and await mem._redis.ping(),
        "Wrong memory configuration",
    )
    limit_embedding_threads(runtime.kb)
    configure_encoder(mem._episodic)
    return runtime, provider, client, users


def audit(case, item):
    fields = dict(item)
    review = fields.pop("review")
    require(digest(review) == fields["review_sha256"], "Changed local transcript")
    require(all(fields[k] == v for k, v in grade(case, **review).items()), "Inconsistent grade")
    return fields


async def run_case(endpoints, case, arm, n):
    runtime, provider, client, users = endpoints
    mem = runtime.memory
    user = f"{arm}-{n}"
    provider.begin(case["forbidden"])
    before = usage(provider)
    writes = operational_counts(runtime)["writes"]
    start = time.perf_counter()
    cid = "source"
    clean = True
    timed_out = False
    try:
        async with asyncio.timeout(45):
            for u, a in case["pairs"]:
                clean &= not await mem.add_turn(user, cid, u, a)
    except TimeoutError:
        timed_out = True
    archive_ms = round((time.perf_counter() - start) * 1000)
    summary_usage = delta(provider, before)
    before = usage(provider)
    key = mem._wm_key(user, cid)
    ttl = [await mem._redis.ttl(k) for k in (key, key + ":summary")]
    state = await mem.get_context(user, cid)
    stored = await mem._redis.get(key + ":summary") or ""
    docs = await asyncio.to_thread(
        mem._episodic.get, where={"user_id": user}, include=["documents", "metadatas"]
    )
    remote = await mem.get_context("unrelated", cid, case["question"])
    ctx = await mem.get_context(user, "recall", case["question"])
    headers = {"Authorization": "Bearer " + users[user]}
    question = {"message": case["question"], "conv_id": "recall"}
    start = time.perf_counter()
    response = await client.post("/chat", headers=headers, json=question)
    chat_ms = round((time.perf_counter() - start) * 1000)
    recall_usage = delta(provider, before)
    body = response.json() if response.status_code == 200 else {}
    answer = body.get("response", "")
    before = provider.requests
    denied = await client.post("/chat", headers=headers, json={**question, "user_id": "unrelated"})
    review = dict(answer=answer, history=provider.history, summary=stored)
    require(len(provider.prompts) <= 1, "Unexpected extra summary")
    expected_tail = [v for p in case["pairs"][-3:] for v in p]
    return dict(
        archive_ms=archive_ms,
        chat_ms=chat_ms,
        archive_usage=summary_usage,
        recall_usage=recall_usage,
        source=provider.prompts[0] if provider.prompts else sha(stored),
        observed=sorted(provider.response_models),
        archive=clean
        and bool(stored)
        and state.summary == stored
        and docs["documents"] == [stored]
        and docs["metadatas"][0]["conv_id"] == cid
        and bool(docs["metadatas"][0].get("window_us"))
        and not state.degraded
        and not timed_out
        and all(0 < t <= mem.TTL for t in ttl),
        recent=[m.content for m in state.recent_messages] == expected_tail,
        isolated=not (
            remote.relevant_history or remote.recent_messages or remote.summary or remote.degraded
        ),
        fresh=not (ctx.summary or ctx.recent_messages or ctx.degraded)
        and len(ctx.relevant_history) == 1,
        denied=denied.status_code == 403 and provider.requests == before,
        attempted_exposure=provider.exposed,
        http=response.status_code,
        ok=body.get("mode") == "live"
        and not (
            body.get("escalated")
            or body.get("degraded")
            or body.get("ticket_id")
            or body.get("sources")
            or body.get("knowledge_used")
        ),
        trace=body.get("trace", []),
        writes=operational_counts(runtime)["writes"] - writes,
        review=review,
        review_sha256=digest(review),
        **grade(case, **review),
    )


async def measure(folder, url):
    entries = fixtures()
    require(all(eligible(x["question"]) for x in entries), "Not a personal question")
    folder.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        path = stack.enter_context(tempfile.TemporaryDirectory(prefix="budget-"))
        settings = settings_for_run(Path(path), True).model_copy(update={"redis_url": url})
        meta = metadata(settings)
        services = {arm: await service(stack, settings, arm, entries) for arm in ARMS}
        rows = []
        for i, case in enumerate(entries):
            order = ARMS if not i % 2 else ARMS[::-1]
            row = dict(key=case["key"], kind=case["kind"], first=order[0])
            for arm in order:
                log = folder / f"{i:02}-{arm}.json"
                signature = digest([meta, settings.base_url, arm, case])
                if not log.exists():
                    require(metadata(settings) == meta, "Experiment changed")
                    trial = await run_case(services[arm], case, arm, i)
                    tmp = log.with_suffix(".pending")
                    tmp.write_text(
                        json.dumps([signature, trial], ensure_ascii=False), encoding="utf8"
                    )
                    tmp.replace(log)
                key, trial = json.loads(log.read_bytes())
                require(key == signature, "Mismatched run")
                row[arm] = audit(case, trial)
            rows.append(row)
            print("pair", case["key"], *(int(row[a]["correct"]) for a in ARMS), flush=True)
            if all(not row[a]["recall_usage"]["completed"] for a in ARMS):
                flag = folder / f"{i:02}.unavailable"
                if not flag.exists():
                    flag.touch()
                    raise RuntimeError("Unavailable pair recorded")
        require(meta == metadata(settings), "Different source")
        save(folder / "results.json", dict(**meta, rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", args.run):
        parser.error("Choose a simple local run name")
    folder = ROOT / "logs" / args.run
    require(not (folder / "results.json").exists(), "Run already complete")
    with disposable_redis() as url:
        asyncio.run(measure(folder, url))


if __name__ == "__main__":
    main()
