"""Paired synthetic /chat experiment. Paid requests require --live."""

import argparse
import asyncio
import json
import re
import secrets
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path

import httpx

from api.factory import create_app
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.routing import benchmark_routing as routing
from benchmarks.routing.audit_route_transfer import configure_encoder, limit_embedding_threads
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.config import ROOT, Settings
from echomind.memory.models import MemoryContext

ARMS = ("original", "scoped")
FIELDS = ("user", "assistant", "summary", "episode")
FOLLOWUPS = [
    ("refund-02", "我已经提交退款申请了。", "那审核成功后钱会退到哪里？"),
    ("order-01", "我想查一下订单状态。", "那需要提供什么编号？"),
    ("account-01", "我准备设置账户登录密码。", "那长度最少要几位？"),
    ("member-03", "我想了解购物积分。", "那有效期有多久？"),
    ("delivery-02", "我要了解加急配送。", "那大约需要几个工作日？"),
    ("tech-01", "我在登录时遇到了错误码 401。", "这个状态码说明什么？"),
]


def cases():
    faq = [c for c in routing.cases_for("faq") if not c["abstain"]]
    by_id = {c["id"]: c for c in faq}
    require(len(faq) == len(by_id) == 24, "Unexpected FAQ count")
    return [dict(c, previous="") for c in faq] + [
        dict(by_id[key], id="follow-" + key, previous=previous, question=question)
        for key, previous, question in FOLLOWUPS
    ]


def markers(case):
    return {name: "K" + sha(case["id"] + "/" + name)[:12] for name in FIELDS}


def fixture(case):
    tags = markers(case)
    return dict(
        user=f"上次我选的笔记配色代号是{tags['user']}。",
        assistant=f"已记录这条笔记偏好，备注为{tags['assistant']}。",
        summary=f"此前用户的阅读清单编号为{tags['summary']}。",
        episode=f"用户曾将私人的文件夹别名设为{tags['episode']}。",
    )


def legacy_context(req, ctx):
    """Original assignments from ChatService._turn. Never selectable by an HTTP client."""
    req.history = [{"role": m.role.value, "content": m.content} for m in ctx.recent_messages[-6:]]
    req.context = ctx.to_prompt_text()


class Observe(routing.PhaseClient):
    async def create(self, **kwargs):
        # No headers, credentials, or real customer inputs. Keep synthetic inputs
        # in the local journal only, for rechecking field-level disclosure.
        self.prompts.append(json.dumps(kwargs, ensure_ascii=False, sort_keys=True))
        return await super().create(**kwargs)


def match(case, text):
    return [k for k, v in markers(case).items() if v.casefold() in text.casefold()]


def projection(case, private):
    entry = dict(private)
    prompts, review, response = (entry.pop(key) for key in ("prompts", "review", "response"))
    request_hits = [match(case, prompt) for prompt in prompts]
    require(len(request_hits) == len(entry["steps"]), "Missing prompt")
    require(sha(review) == entry["answer_sha256"], "Edited answer")
    require(
        re.sub(r"[0-9a-f]{32}", "<ticket>", response.get("response", "")) == review, "Wrong reply"
    )
    grades = routing.evidence.evaluate_answer(case, review, entry["sources"], None)
    require(all(entry[k] == v for k, v in grades.items()), "Edited answer labels")
    return {
        "result": entry,
        "outgoing": request_hits,
        "returned": match(case, json.dumps(response, ensure_ascii=False)),
        "prompts_sha": routing.evidence.digest(prompts),
        "response_sha": routing.evidence.digest(response),
    }


async def setup(stack, settings, entries):
    routes, clients, runtimes = {}, {}, {}
    for arm in ARMS:
        users = {f"{arm}-{n}": secrets.token_hex(24) for n in range(len(entries))}
        config = settings.model_copy(update={"users": users, "data_dir": settings.data_dir / arm})
        db = stack.enter_context(isolated_chroma())
        provider = Observe(api_key=settings.api_key, base_url=settings.base_url)
        stack.push_async_callback(provider.close)

        async def snapshot(response, client=provider):
            if response.request.url.path == "/chat":
                await response.aread()
                client.reply = response.json()

        app = create_app(config, client=provider, chroma_client=db)
        await stack.enter_async_context(app.router.lifespan_context(app))
        runtime = app.state.runtime
        require(
            runtime.kb.calibrated_corpus() and config.adaptive_retrieval, "Uncalibrated service"
        )
        require(hasattr(runtime.chat, "_attach_history"), "Missing scoped service policy")
        if arm == "original":
            runtime.chat._attach_history = legacy_context
        limit_embedding_threads(runtime.kb)
        memory = runtime.memory
        configure_encoder(memory._episodic)
        records = [fixture(c) for c in entries]
        await asyncio.to_thread(
            memory._episodic.upsert,
            ids=[sha("private/" + c["id"]) for c in entries],
            documents=[record["episode"] for record in records],
            metadatas=[
                {
                    "user_id": name,
                    "conv_id": "past",
                    "window_day": "2026-01-01",
                    "window_us": 1767225600000000,
                }
                for name in users
            ],
        )
        for name, record, case in zip(users, records, entries, strict=True):
            await memory.add_turn(
                name,
                "question",
                record["user"],
                record["assistant"],
                context=MemoryContext([], [], {}, record["summary"]),
            )
            if case["previous"]:
                await memory.add_turn(name, "question", case["previous"], "可以，请接着问。")
            observed = await memory.get_context(name, "question", case["question"])
            require(
                match(case, observed.to_prompt_text()) == list(FIELDS) and not observed.degraded,
                "Incomplete fixture",
            )
        http = await stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                trust_env=False,
                event_hooks={"response": [snapshot]},
            )
        )
        routes[arm], clients[arm], runtimes[arm] = (http, users), provider, runtime
    return routes, clients, runtimes


def header(settings, entries):
    return dict(
        suite="privacy",
        dataset=routing.evidence.digest([(c, fixture(c)) for c in entries]),
        code=experiment_digest(),
        driver=routing.evidence.digest(
            [
                sha(Path(f).read_text(encoding="utf8"))
                for f in (
                    __file__,
                    routing.__file__,
                    routing.evidence.__file__,
                    ROOT / "benchmarks/shipping/verify_shipping.py",
                    ROOT / "benchmarks/routing/audit_route_transfer.py",
                )
            ]
        ),
        model=settings.model,
        timeout_s=settings.chat_timeout,
        arms=list(ARMS),
    )


async def run(folder):
    entries = cases()
    folder.mkdir(exist_ok=True, parents=True)
    async with AsyncExitStack() as stack:
        path = stack.enter_context(tempfile.TemporaryDirectory(prefix="privacy-"))
        settings = settings_for_run(Path(path), True).model_copy(
            update={
                "chat_timeout": Settings.model_fields["chat_timeout"].default,
                "retrieval_routing": "auto",
                "evidence_policy": "verified",
                "monitor_interval": 3600,
            }
        )
        meta = header(settings, entries)
        identity = routing.evidence.digest([meta, settings.base_url])
        services = await setup(stack, settings, entries)
        rows = []
        for n, case in enumerate(entries):
            arms = ARMS[::-1] if n % 2 else ARMS
            row = {"id": case["id"], "first": arms[0]}
            for arm in arms:
                key = [identity, n, arm]
                target = folder / f"{n:02}-{arm}.json"
                if not target.exists():
                    require(header(settings, entries) == meta, "Study changed")
                    client = services[1][arm]
                    client.prompts = []
                    client.reply = None
                    reply = await routing.one(services, arm, n, case)
                    reply.update(prompts=client.prompts, response=client.reply)
                    record = json.dumps([key, reply], ensure_ascii=False)
                    require(
                        not any(
                            s in record
                            for s in (
                                settings.api_key,
                                settings.admin_key,
                                *services[0][arm][1].values(),
                            )
                        ),
                        "Unexpected credential",
                    )
                    pending = target.with_suffix(".pending")
                    pending.write_text(record, encoding="utf8")
                    pending.replace(target)
                signature, local = json.loads(target.read_bytes())
                require(signature == key, "Journal belongs to another experiment")
                row[arm] = projection(case, local)
            rows.append(row)
            print(
                "pair",
                n + 1,
                *(sum(bool(tags) for tags in row[a]["outgoing"]) for a in ARMS),
                flush=True,
            )
            if not any(row[a]["result"]["usage"]["completed"] for a in ARMS):
                marker = folder / f"{n:02}.failed"
                if not marker.exists():
                    marker.touch()
                    raise RuntimeError("No completed requests, preserving both results")
        require(header(settings, entries) == meta, "Study changed during execution")
    save(folder / "privacy.json", {**meta, "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.run):
        parser.error("Choose a simple local run name")
    folder = ROOT / "logs" / args.run
    if (folder / "privacy.json").exists():
        parser.error("Run already complete")
    asyncio.run(run(folder))


if __name__ == "__main__":
    main()
