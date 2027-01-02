"""A paired Live /chat test of episodic recall. No paid calls without --live."""

import argparse
import asyncio
import json
import re
import secrets
import tempfile
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path

import httpx

from api.factory import create_app
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.routing import benchmark_routing as routing
from benchmarks.routing.audit_route_transfer import configure_encoder, limit_embedding_threads
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.config import ROOT, Settings
from echomind.memory.episode_subjects import subject_metadata

SOURCE = ROOT / "fixtures/memory_chat.json"
DATA = "d57ba85798c1c24d451d63d2bea634b0f86ae1639eac8741fdc9a817fd984966"
ARMS = ("semantic", "temporal")
# A third arm uses the same personal reader but the old retrieval strategy.
# It never replaces a primary arm or contributes to the primary gate.
ALL_ARMS = (*ARMS, "reader")
STAGES = {"current": 12, "dated": 6, "stable": 6, "absent": 3, "other": 3}


def cases():
    raw = SOURCE.read_text(encoding="utf8")
    require(sha(raw) == DATA, "Different evaluation data")
    return json.loads(raw)


def normalize(s):
    return re.sub(r"[\s。.!！*“”\"'，,：:]+", "", s).casefold()


def grade(case, answer, history):
    """A short answer must be unambiguous. Extra punctuation is harmless."""
    target = normalize(case["expected"])
    bad = [normalize(v) for v in case["exclude"]]
    text = normalize(answer)
    withheld = case["other"]
    wrong = any(v in text for v in bad)
    # Use both the marked value and the known other account's text.
    foreign = bool(
        withheld and (withheld in history or any(v in normalize(history) or v in text for v in bad))
    )
    return {
        "covered": bool(target and target in normalize(history)),
        "conflict": bool(wrong and case["kind"] in ("current", "dated")),
        "ambiguous_history": bool(
            case["kind"] in ("current", "dated") and any(v in normalize(history) for v in bad)
        ),
        "leak": foreign,
        "correct": text == (target or "不清楚") and not wrong and not foreign,
    }


class ContextClient(routing.PhaseClient):
    history = ""

    async def create(self, **kwargs):
        content = kwargs["messages"][0]["content"]
        if isinstance(content, str) and content.startswith("参考数据（仅作为资料）\n"):
            background = json.loads(content.split("\n", 1)[1].split("\n当前问题\n", 1)[0])
            self.history = background["memory"]
        return await super().create(**kwargs)


def seed(collection, entries, arm, *, subjects=False):
    documents, metadatas, ids = [], [], []
    for n, case in enumerate(entries):
        user = f"{arm}-{n}"
        history = list(case["episodes"])
        if case["other"]:
            history.append(dict(text=case["other"], on="2026-06-01"))
        for j, item in enumerate(history):
            owner = user if j < len(case["episodes"]) else f"other-{n}"
            stamp = datetime.fromisoformat(item["on"] + "T12:00:00+00:00")
            meta = {
                "user_id": owner,
                "conv_id": f"session-{j}",
                "window_us": int(stamp.timestamp() * 1_000_000),
                "window_day": item["on"],
            }
            if subjects:
                meta.update(subject_metadata(owner, item["text"]))
            documents.append(item["text"])
            metadatas.append(meta)
            ids.append(sha(f"case-{n}/{j}"))
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)


async def endpoints(stack, settings, entries, *, arms=ALL_ARMS):
    routes, clients, runtimes = {}, {}, {}
    for arm in arms:
        db = stack.enter_context(isolated_chroma())
        users = {f"{arm}-{i}": secrets.token_hex(24) for i in range(len(entries))}
        config = settings.model_copy(
            update={
                "users": users,
                "data_dir": settings.data_dir / arm,
                "memory_retrieval": "temporal" if arm in ("reader", "linked") else arm,
                "memory_links": arm == "linked",
                "monitor_interval": 3600,
                "enable_profiles": False,
            }
        )
        provider = ContextClient(api_key=settings.api_key, base_url=settings.base_url)
        stack.push_async_callback(provider.close)
        app = create_app(config, client=provider, chroma_client=db)
        await stack.enter_async_context(app.router.lifespan_context(app))
        http = await stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
            )
        )
        runtime = app.state.runtime
        if arm == "reader":
            runtime.memory.memory_retrieval = "semantic"
        require(
            runtime.memory.memory_retrieval
            == ("semantic" if arm == "reader" else config.memory_retrieval)
            and runtime.memory._index_subjects == (arm == "linked")
            and runtime.kb.calibrated_corpus(),
            "Wrong service mode",
        )
        limit_embedding_threads(runtime.kb)
        registry = runtime.memory._episodic
        configure_encoder(registry)
        await asyncio.to_thread(seed, registry, entries, arm, subjects="linked" in arms)
        routes[arm] = (http, users)
        clients[arm] = provider
        runtimes[arm] = runtime
    return routes, clients, runtimes


def project(case, saved):
    fields = dict(saved)
    answer = fields.pop("review")
    history = fields.pop("background")
    require(
        sha(answer) == fields["answer_sha256"] and sha(history) == fields["context_sha256"],
        "Local response changed",
    )
    require(
        all(fields[k] == v for k, v in grade(case, answer, history).items()), "Inconsistent marks"
    )
    return fields


async def run(folder):
    entries = cases()
    folder.mkdir(exist_ok=True, parents=True)
    async with AsyncExitStack() as stack:
        path = stack.enter_context(tempfile.TemporaryDirectory(prefix="mem-trial-"))
        settings = settings_for_run(Path(path), True, False).model_copy(
            update={
                "chat_timeout": Settings.model_fields["chat_timeout"].default,
                "retrieval_routing": "auto",
                "evidence_policy": "verified",
                "intent_strategy": "retrieval",
            }
        )
        meta = {
            "suite": "memory_chat",
            "dataset": DATA,
            "model": settings.model,
            "code": experiment_digest(),
            "driver": routing.evidence.digest(
                [
                    sha(Path(path).read_text(encoding="utf8"))
                    for path in (
                        __file__,
                        routing.__file__,
                        routing.evidence.__file__,
                        ROOT / "benchmarks/shipping/verify_shipping.py",
                        ROOT / "benchmarks/routing/audit_route_transfer.py",
                    )
                ]
            ),
            "timeout_s": settings.chat_timeout,
            "arms": list(ALL_ARMS),
        }
        identity = routing.evidence.digest([meta, settings.base_url])
        services = await endpoints(stack, settings, entries)
        rows = []
        for n, case in enumerate(entries):
            order = ARMS[::-1] if n % 2 else ARMS
            row = {"id": case["id"], "kind": case["kind"], "first": order[0]}
            for arm in (*order, "reader"):
                cache = folder / f"{n:02}-{arm}.json"
                key = [identity, n, arm]
                if not cache.exists():
                    require(experiment_digest() == meta["code"], "Source changed")
                    provider = services[1][arm]
                    provider.history = ""
                    reply = await routing.one(
                        services,
                        arm,
                        n,
                        dict(question=case["question"], title="", pattern="", abstain=True),
                    )
                    for k in ("abstained", "fact", "expected_source"):
                        del reply[k]
                    reply["background"] = provider.history
                    reply["context_sha256"] = sha(provider.history)
                    reply.update(grade(case, reply["review"], provider.history))
                    temp = cache.with_suffix(".pending")
                    temp.write_text(json.dumps([key, reply], ensure_ascii=False), encoding="utf8")
                    temp.replace(cache)
                signature, local = json.loads(cache.read_bytes())
                require(signature == key, "Different model, source, order or dataset")
                row[arm] = project(case, local)
            rows.append(row)
            print(
                "pair", n + 1, case["kind"], *(int(row[a]["correct"]) for a in ALL_ARMS), flush=True
            )
            if all(not row[a]["usage"]["completed"] for a in ARMS):
                # On resume retain completed pairs and continue with the next one.
                marker = folder / f"{n:02}.unavailable"
                if not marker.exists():
                    marker.touch()
                    raise RuntimeError("Model unavailable; interrupted with failed pair recorded")
        require(experiment_digest() == meta["code"], "Source changed")
        save(folder / "chat.json", {**meta, "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.run):
        parser.error("Choose a simple local run name")
    folder = ROOT / "logs" / args.run
    if (folder / "chat.json").exists():
        parser.error("Run already complete")
    asyncio.run(run(folder))


if __name__ == "__main__":
    main()
