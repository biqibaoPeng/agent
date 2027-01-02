"""Paired Live catalog lookups on old misses, synthetic negatives and ordinary product probes."""

import argparse
import asyncio
import hashlib
import json
import re
import time
from pathlib import Path
from statistics import median

from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.live_intent_benchmark import COUNTERS, now, save, snapshot
from benchmarks.retrieval import hybrid_benchmark as base
from benchmarks.retrieval import rag_latency as prev
from benchmarks.retrieval import retrieval_profiles as profiles
from benchmarks.retrieval.retrieval_corpus import read_corpus
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.providers.openai_responses import OpenAIResponsesClient
from echomind.retrieval.catalog import models as catalog
from echomind.retrieval.catalog.products import ProductKnowledgeBase
from echomind.retrieval.catalog.recall import product_probe
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager

ROOT = prev.ROOT
ARCHIVE = prev.ARCHIVE.parent / "v6/catalog_live.json"
ARMS = ("before", "after")
CONTROLS = 12
K = 10
CPU = ARCHIVE.with_name("catalog_cpu.json")
PILOT_SHA = "d09c4abf6b1d4e7f89e59a5aaf6cd3cf3654a1036d482833cd5c82888f79abe7"
SAMPLE_SHA = "e95a136abf86e7c6795d103c5e69226dc65fc12646223ffef165fd686c752b35"


def sources():
    return prev.sources() | {
        path: file_hash(ROOT / path)
        for path in (
            "echomind/retrieval/catalog/recall.py",
            "echomind/retrieval/catalog/products.py",
            "echomind/tools/manager.py",
            "echomind/providers/openai_responses.py",
            "benchmarks/retrieval/catalog_live.py",
            "echomind/bootstrap.py",
        )
    }


def reference(sample=None):
    fixed = prev.ARCHIVE / "ecom.json"
    require(
        file_hash(fixed) == "593b82a8392b5eaae9e3de11fe2399b22fa226b5910a633e51ad6dfef5da71a4",
        "Incorrect reference run",
    )
    empty = [(k, g) for k, g, p in json.loads(fixed.read_bytes())["rows"] if not p["after"]]
    require(len(empty) == 17, "Unexpected reference cohort")
    cases = empty + [(f"absent-{i}", []) for i in range(CONTROLS)]
    if sample is not None:
        require(
            isinstance(sample, list)
            and len(set(sample)) == len(sample) == 60
            and hashlib.sha256("\n".join(sample).encode()).hexdigest() == SAMPLE_SHA,
            "Different nonempty control sample",
        )
        gold = {k: g for k, g, p in json.loads(fixed.read_bytes())["rows"] if p["after"]}
        cases.extend((k, gold[k]) for k in sample)
    return cases


def supported_cases():
    rows = base.questions("ecom")
    exclude = prev.v4.pilot_ids(rows) | {k for k, _ in reference()}
    candidates = [k for k, q, _ in rows if k not in exclude and product_probe(q)]
    return sorted(
        candidates, key=lambda k: hashlib.sha256(("catalog-nonempty-v1:" + k).encode()).digest()
    )[:60]


def messages(sample=None):
    queries = {i: q for i, q, _ in base.questions("ecom")}
    unknown = {}
    for k, gold in reference():
        if not gold:
            value = hashlib.sha256(("catalog-negative:" + k).encode()).hexdigest()
            unknown[k] = "px" + value[:5] + "m" + value[5:11]
    require(all(product_probe(code) for code in unknown.values()), "Ineligible model code")
    corpus = "\n".join(re.sub(r"[^a-z0-9]", "", d["text"].casefold()) for d in read_corpus("ecom"))
    require(not any(code in corpus for code in unknown.values()), "Known product in negative set")
    return {k: (queries if gold else unknown)[k] for k, gold in reference(sample)}


def summarize(data, *, partial=False, check_code=False):
    sample = data.get("sample")
    cases = reference(sample)
    rows = data["rows"]
    require(len(rows) <= len(cases) and (partial or len(rows) == len(cases)), "Incomplete Live set")
    if check_code:
        require(sample is not None and data["code"] == sources(), "Changed product recovery source")
    scored = []
    for pos, (entry, (qid, gold)) in enumerate(zip(rows, cases[: len(rows)], strict=True)):
        require(entry["id"] == qid and set(entry["arms"]) == set(ARMS), "Changed comparison")
        require(entry["first"] == ARMS[pos % 2], "Incorrect order")
        pair = {}
        for arm, item in entry["arms"].items():
            u = item["usage"]
            require(
                set(u) == set(COUNTERS)
                and all(type(x) is int and x >= 0 for x in u.values())
                and 0 <= u["reported_requests"] <= u["completed"] <= u["requests"] <= 1,
                "Bad usage",
            )
            require(arm != "before" or u["requests"] == 1, "Baseline did not request a rewrite")
            require(
                type(item["ok"]) is bool
                and type(item["reranked"]) is bool
                and type(item["ms"]) is int
                and item["ms"] >= 0,
                "Invalid observation",
            )
            ids = item["docs"]
            require(
                isinstance(ids, list)
                and len(ids) == len(set(ids)) <= K
                and all(isinstance(i, str) and i.isascii() and i.isdecimal() for i in ids),
                "Invalid documents",
            )
            require(item["ok"] or not ids, "Failed lookup returned documents")
            if sample is not None:
                require(
                    type(item["failed_branches"]) is int and 0 <= item["failed_branches"] <= 4,
                    "Invalid branch status",
                )
            pair[arm] = ids
        scored.append((qid, gold, pair))
    if partial:
        return None
    if sample is None:
        return scores(rows, scored)
    n = len(rows) - len(sample)
    return {
        "misses_and_controls": scores(rows[:n], scored[:n], extended=True),
        "nonempty": scores(rows[n:], scored[n:], extended=True),
        "all": scores(rows, scored, extended=True),
    }


def scores(rows, scored, *, extended=False):
    result = {}
    for arm in ARMS:
        obs = [e["arms"][arm] for e in rows]
        result[arm] = base.score(scored, arm, K) | {
            "empty": sum(bool(g) and not p[arm] for _, g, p in scored),
            "unmatched_nonempty": sum(
                bool(g and p[arm]) and not set(g).intersection(p[arm]) for _, g, p in scored
            ),
            "errors": sum(not r["ok"] for r in obs),
            "rank_fallbacks": sum(len(r["docs"]) > 1 and not r["reranked"] for r in obs),
            "usage": {k: sum(r["usage"][k] for r in obs) for k in COUNTERS},
            "reranked": sum(r["reranked"] for r in obs),
        }
        if extended:
            result[arm].update(
                median_ms=median(r["ms"] for r in obs),
                failed_branches=sum(r["failed_branches"] for r in obs),
            )
    return result


async def observe(manager, provider, query):
    stats = manager._tools["knowledge_search"].stats
    initial = stats.failed + stats.circuit_rejections
    start = time.perf_counter()
    first = snapshot(provider)
    try:
        async with asyncio.timeout(100):
            result = await manager.search_with_rewrite("knowledge_search", query, K)
        ok = bool(result.success and not result.error)
        docs = base.document_ids(result.data, True) if ok else []
        ranked = bool(result.reranked)
    except TimeoutError:
        ok, docs, ranked = False, [], False
    end = snapshot(provider)
    return dict(
        docs=docs,
        ok=ok,
        reranked=ranked,
        failed_branches=stats.failed + stats.circuit_rejections - initial,
        ms=round((time.perf_counter() - start) * 1000),
        usage={k: end[k] - first[k] for k in COUNTERS},
    )


async def measure(path, device):
    require((ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch path")
    sample = supported_cases()
    cases = reference(sample)
    texts = messages(sample)
    settings = settings_for_run(ROOT / "logs", True)
    meta = dict(
        code=sources(),
        sample=sample,
        model=settings.model,
        device=device,
        endpoint=hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest(),
    )
    data = meta | {"rows": [], "models": [], "started": now()}
    if path.exists():
        data = json.loads(path.read_bytes())
        require(all(data[k] == v for k, v in meta.items()), "Changed run")
    summarize(data, partial=True)
    if len(data["rows"]) == len(cases):
        if "summary" not in data:
            data["summary"] = summarize(data, check_code=True)
            save(path, data)
        return
    encoder = catalog.CatalogEncoder(prev.MODELS / catalog.ENCODER, device=device)
    model = catalog.CatalogReranker(prev.MODELS / catalog.RERANKER, device=device)
    with profiles.open_index("ecom", "catalog", encoder) as kb:
        kb.reranker = model
        enhanced = ProductKnowledgeBase(
            client=kb.client, encoder=encoder, reranker=model, fusion="catalog"
        )
        provider = OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
        try:
            managers = {}
            for key, store in zip(ARMS, (kb, enhanced), strict=True):
                # Warm up both local query encoders and rankers outside timed observations.
                await asyncio.to_thread(store.search, "旅行保温水壶", K)
                manager = ToolManager("", model=settings.model, client=provider)
                manager.register(knowledge_tool(store))
                managers[key] = manager
            for i in range(len(data["rows"]), len(cases)):
                qid, _ = cases[i]
                require(sources() == meta["code"], "Changed source")
                order = ARMS if i % 2 == 0 else ARMS[::-1]
                observations = {
                    arm: await observe(managers[arm], provider, texts[qid]) for arm in order
                }
                data["rows"].append(dict(id=qid, first=order[0], arms=observations))
                data["updated"] = now()
                data["models"] = sorted(set(data["models"]) | provider.response_models)
                save(path, data)
                print(i + 1, snapshot(provider), flush=True)
                if i >= 2 and not any(
                    r["arms"]["before"]["usage"]["completed"] for r in data["rows"][-3:]
                ):
                    raise RuntimeError("Provider unavailable, pairs retained")
        finally:
            await provider.close()
            enhanced.close()
    data["summary"] = summarize(data, check_code=True)
    save(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Up to 178 billable rewrite requests")
    parser.add_argument("--report", type=Path, default=ARCHIVE)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--check-code", action="store_true")
    parser.add_argument("--check-splits", action="store_true")
    args = parser.parse_args()
    if args.live:
        asyncio.run(measure(args.report, args.device))
    data = json.loads(args.report.read_bytes())
    if data.get("sample") is None:
        require(file_hash(args.report) == PILOT_SHA, "Unrecognized CPU pilot")
    if args.check_splits:
        require(data.get("sample") == supported_cases(), "Different public sample")
        messages(data["sample"])
    result = summarize(data, check_code=args.check_code)
    require(result == data["summary"], "Changed results")
    print(result)


if __name__ == "__main__":
    main()
