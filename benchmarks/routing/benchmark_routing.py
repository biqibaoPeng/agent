"""Cold-cache, paired /chat routing experiment. Invoke --live explicitly to spend API calls.

Only synthetic questions from the frozen files may be sent. Raw replies live under logs/.
The redacted archive can be validated offline by scripts.verify_routing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import secrets
import tempfile
import time
from collections import Counter
from contextlib import AsyncExitStack
from hashlib import sha256
from pathlib import Path

import httpx

from api.factory import create_app
from benchmarks.grounding import evidence_benchmark as evidence
from benchmarks.retrieval.hybrid_benchmark import questions
from benchmarks.shipping.tau_shipping_benchmark import (
    MeasuredClient,
    experiment_digest,
    isolated_chroma,
    settings_for_trial,
)
from echomind.config import ROOT, Settings
from echomind.retrieval.knowledge_base import KnowledgeBase
from echomind.retrieval.routing import DIRECT_MARGIN, cheapest_within, original_support

ARMS = ("full", "adaptive")
SUITES = {
    "faq": evidence.DIGESTS["faq"],
    "unseen": "1aaeaa0e41d9e917aea35c050029264f6073b5d6c5a1ace2d6f58b892dadd30c",
}
FIELDS = ("trace", "degraded", "escalated", "intent", "agents")
PHASES = {
    "你是客服意图分析专家": "intent",
    "You classify customer messages": "intent",
    "将以下用户查询改写": "rewrite",
    "根据用户查询，对以下检索结果": "rank",
    "参考数据（仅作为资料）": "answer",
}


class PhaseClient(MeasuredClient):
    """Track each request, including failed streams, without keeping prompt text."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.steps = []

    async def create(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        phase = next(
            (
                name
                for prefix, name in PHASES.items()
                if isinstance(prompt, str) and prompt.startswith(prefix)
            ),
            "other",
        )
        step = {"phase": phase, "completed": False}
        self.steps.append(step)
        started = time.perf_counter()
        try:
            reply = await super().create(**kwargs)
            step["completed"] = True
            return reply
        finally:
            step["ms"] = round((time.perf_counter() - started) * 1000)
            print(
                "model", phase, step["ms"], "ok" if step["completed"] else "incomplete", flush=True
            )


def cases_for(suite):
    if suite == "faq":
        return evidence.load_cases("faq")
    if suite != "unseen":
        raise ValueError("Unknown suite")
    data = (ROOT / "fixtures/routing_unseen.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != SUITES[suite]:
        raise ValueError("Frozen questions changed")
    return [
        {"id": k, "question": q, "title": title, "pattern": pat, "abstain": not title}
        for k, q, title, pat in json.loads(data)
    ]


def fingerprint():
    return evidence.digest(
        [
            sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for path in (__file__, evidence.__file__)
        ]
    )


def trial_options(settings, service_defaults):
    """Keep the original 120 s trial distinct from the guarded 45 s service path."""
    if service_defaults:
        settings = settings.model_copy(
            update={"chat_timeout": Settings.model_fields["chat_timeout"].default}
        )
    return settings, {
        "timeout_s": settings.chat_timeout,
        "candidate": "auto" if service_defaults else "adaptive",
    }


def trial_identity(report):
    if "candidate" not in report and "timeout_s" not in report:
        # Historical runs from 2993752 were pinned to these conditions.
        return "adaptive", 120
    key = report.get("candidate"), report.get("timeout_s")
    if key not in (("adaptive", 120), ("auto", 45)):
        raise ValueError("Unknown routing trial conditions")
    return key


async def endpoints(stack, settings, count, *, candidate="adaptive"):
    routes, providers, runtimes = {}, {}, {}
    for arm in ARMS:
        db = stack.enter_context(isolated_chroma())
        users = {f"{arm}-{i}": secrets.token_hex(24) for i in range(count)}
        config = settings.model_copy(
            update={
                "data_dir": settings.data_dir / arm,
                "intent_strategy": "retrieval",
                "evidence_policy": "verified",
                "knowledge_fusion": "confidence",
                "retrieval_routing": candidate if arm == "adaptive" else "full",
                "users": users,
                "monitor_interval": 3600,
                "enable_profiles": False,
            }
        )
        client = PhaseClient(api_key=settings.api_key, base_url=settings.base_url)
        stack.push_async_callback(client.close)
        app = create_app(config, client=client, chroma_client=db)
        await stack.enter_async_context(app.router.lifespan_context(app))
        http = await stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
            )
        )
        providers[arm] = client
        routes[arm] = http, users
        runtimes[arm] = app.state.runtime
        if runtimes[arm].kb.doc_count != 6:
            raise ValueError("Expected the six seed documents")
        if candidate == "auto" and arm == "adaptive":
            if not config.adaptive_retrieval or not runtimes[arm].kb.calibrated_corpus():
                raise ValueError("Service candidate disabled or unknown corpus")
    return routes, providers, runtimes


def operational_counts(runtime):
    with runtime.tickets.connection() as connection:
        tickets = connection.execute("SELECT count(*) FROM ticket").fetchone()[0]
    stats = runtime.tools.get_stats()["knowledge_search"]
    return Counter(lookups=stats["total"], cache_hits=stats["cache_hits"], writes=tickets)


async def one(services, arm, i, case):
    routes, providers, runtimes = services
    runtime, provider = runtimes[arm], providers[arm]
    runtime.tools.invalidate()
    before = evidence.usage(provider) + operational_counts(runtime)
    errors = provider.failures.copy()
    provider.response_models.clear()
    provider.steps = []
    start = time.perf_counter()
    reply = await evidence.chat_answer(routes, arm, i, case)
    ms = round((time.perf_counter() - start) * 1000)
    counts = evidence.usage(provider)
    counts.update(operational_counts(runtime))
    counts.subtract(before)
    sources = [s["title"] for s in reply["sources"]]
    text = re.sub(r"[0-9a-f]{32}", "<ticket>", reply["response"])
    return {
        **evidence.evaluate_answer(case, text, sources, None),
        **{k: reply[k] for k in FIELDS},
        "sources": sources,
        "mode": reply.get("mode", "error"),
        "usage": dict(counts),
        "steps": provider.steps,
        "failures": dict(provider.failures - errors),
        "response_models": sorted(provider.response_models),
        "latency_ms": ms,
        "answer_sha256": sha256(text.encode()).hexdigest(),
        "review": text,
    }


def load_journal(path, signature, cases):
    saved = {}
    if path.exists():
        for i, line in enumerate(path.read_text(encoding="utf8").splitlines()):
            item = json.loads(line)
            if (
                i >= len(cases)
                or item["signature"] != signature
                or item["id"] != cases[i]["id"]
                or item["id"] in saved
            ):
                raise ValueError("Mismatched run, select another --run name")
            for arm in ARMS:
                reply = item[arm]
                if sha256(reply["review"].encode()).hexdigest() != reply["answer_sha256"]:
                    raise ValueError("Review digest mismatch")
            saved[item["id"]] = item
    return saved


def pending_reply(path, identity, first):
    """Recover an already billed first arm if a process stopped during the second arm."""
    if not path.exists():
        return None
    saved = json.loads(path.read_bytes())
    if set(saved) != {*identity, first} or any(saved[k] != v for k, v in identity.items()):
        raise ValueError("Mismatched pending reply")
    reply = saved[first]
    if sha256(reply["review"].encode()).hexdigest() != reply["answer_sha256"]:
        raise ValueError("Pending reply digest mismatch")
    return reply


async def run(suite, folder, *, service_defaults=False):
    cases = cases_for(suite)
    folder.mkdir(exist_ok=True, parents=True)
    journal = folder / f"{suite}.jsonl"
    partial = folder / f"{suite}.pending.json"
    async with AsyncExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="routing-live-"))
        settings, options = trial_options(
            settings_for_trial(Path(tmp), live=True), service_defaults
        )
        header = {
            "suite": suite,
            "dataset": SUITES[suite],
            "model": settings.model,
            "code": experiment_digest(),
            "driver": fingerprint(),
            "intent": "retrieval",
            "evidence": "verified",
            "fusion": "confidence",
            "reuse": False,
            **options,
        }
        signature = evidence.digest([header, settings.base_url])
        saved = load_journal(journal, signature, cases)
        if partial.exists():
            prior = json.loads(partial.read_bytes())
            completed = saved.get(prior.get("id"))
            if completed and prior == {k: completed.get(k) for k in prior}:
                partial.unlink()
        services = await endpoints(stack, settings, len(cases), candidate=options["candidate"])
        for i, case in enumerate(cases):
            if case["id"] in saved:
                continue
            order = ARMS if i % 2 == 0 else ARMS[::-1]
            row = {
                "signature": signature,
                "id": case["id"],
                "abstain": case["abstain"],
                "first": order[0],
            }
            first, second = order
            previous = pending_reply(partial, row, first)
            if previous is None:
                row[first] = await one(services, first, i, case)
                staged = partial.with_suffix(".tmp")
                staged.write_text(json.dumps(row, ensure_ascii=False), encoding="utf8")
                staged.replace(partial)
            else:
                row[first] = previous
            row[second] = await one(services, second, i, case)
            saved[case["id"]] = row
            with journal.open("a", encoding="utf8") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            partial.unlink()
            completed = sum(row[a]["usage"]["completed"] for a in ARMS)
            requests = sum(row[a]["usage"]["requests"] for a in ARMS)
            print(suite, i + 1, "/", len(cases), completed, "/", requests, flush=True)
            if (requests and not completed) or any(
                {"http_401", "http_403", "http_429"} & set(row[a]["failures"]) for a in ARMS
            ):
                raise RuntimeError("Provider unavailable, kept the failed pair in the journal")
        rows = []
        for row in saved.values():
            row.pop("signature")
            for arm in ARMS:
                row[arm].pop("review")
            rows.append(row)
        archive = {**header, "rows": rows}
        destination = folder / f"{suite}.json"
        destination.write_text(
            json.dumps(archive, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8"
        )
        print(suite, "saved", destination, flush=True)


def calibrate():
    """Use only the existing template regression set. No model generation."""
    cases = questions("regression")
    rows = []
    with isolated_chroma() as db:
        kb = KnowledgeBase(client=db, local=False)
        try:
            for key, text, target in cases:
                hits = kb.search(text, 5)
                rows.append((key, target, [h["title"] for h in hits], original_support(text, hits)))
        finally:
            kb.close()
    sweep = {}
    for margin in (0.1, 0.2, 0.25, 0.3, DIRECT_MARGIN, 0.4, 0.5):
        direct = [r for r in rows if cheapest_within([r[3], 1.0], margin) == 0]
        sweep[str(margin)] = {
            "direct": len(direct),
            "correct": sum(bool(hits) and hits[0] in target for _, target, hits, _ in direct),
        }
    stats = {
        "cases": len(cases),
        "dataset": evidence.digest(cases),
        "positive": sum(bool(t) for _, _, t in cases),
        "top3": sum(bool(set(hits[:3]) & set(target)) for _, target, hits, _ in rows),
        "rejected": sum(not target and not hits for _, target, hits, _ in rows),
        "sweep": sweep,
    }
    print(json.dumps(stats, indent=2))
    if stats["top3"] != stats["positive"] or stats["rejected"] != len(cases) - stats["positive"]:
        raise ValueError("Retrieval regression")
    selected = sweep[str(DIRECT_MARGIN)]
    if selected["direct"] != selected["correct"]:
        raise ValueError("Inaccurate shortcut")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--calibrate", action="store_true", help="Check existing retrieval templates"
    )
    group.add_argument("--live", action="store_true", help="Send frozen synthetic cases to Live")
    parser.add_argument("--run", default="", help="Unique run name under logs")
    parser.add_argument("--suite", choices=SUITES, action="append")
    parser.add_argument(
        "--service-defaults", action="store_true", help="Test auto with the service timeout"
    )
    args = parser.parse_args()
    if args.calibrate:
        calibrate()
        return
    if not args.live or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.run):
        parser.error("Use --live and a safe --run name")
    for suite in args.suite or SUITES:
        asyncio.run(run(suite, ROOT / "logs" / args.run, service_defaults=args.service_defaults))


if __name__ == "__main__":
    main()
