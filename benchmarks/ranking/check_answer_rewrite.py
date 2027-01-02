"""Compare the V6 tool's actual generated rewrites with the separately measured V7 votes."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.live_intent_benchmark import COUNTERS, now, save, snapshot
from benchmarks.ranking import answer_live as live
from benchmarks.ranking import answer_quality as study
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.providers.openai_responses import OpenAIResponsesClient
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager


def sources():
    return live.sources() | {
        "benchmarks/ranking/check_answer_rewrite.py": file_hash(Path(__file__))
    }


def inputs(folder, *, check_code):
    path = folder / "fiqa.json"
    votes = folder / "fiqa_live.json"
    data = json.loads(path.read_bytes())
    run = json.loads(votes.read_bytes())
    require(
        data["key"] == "fiqa"
        and run["source"] == file_hash(path)
        and data["summary"] == study.summary(data, check_code=check_code)
        and run["summary"] == live.summary(data, run, check_code=check_code),
        "Different V7 control",
    )
    rows, _, _ = live.paired(data, run)
    return (
        dict(
            source=file_hash(votes),
            model=run["model"],
            endpoint=run["endpoint"],
            device=run["device"],
        ),
        rows,
        data["digest"],
    )


def validate(rows, run, *, partial=False):
    n = len(run["records"])
    require(n <= len(rows) and (partial or n == len(rows)), "Incomplete rewrite run")
    counts = Counter()
    for (qid, _, _), (key, branches, ranked, ok, api, lookup, hits) in zip(
        rows[:n], run["records"], strict=True
    ):
        require(
            key == qid
            and type(branches) is int
            and 1 <= branches <= 4
            and type(ranked) is bool
            and type(ok) is bool
            and (ok or not ranked and not hits)
            and all(type(t) is int and t > 0 for t in (api, lookup))
            and isinstance(hits, list)
            and len(hits) == len(set(hits)) <= study.K
            and all(isinstance(k, str) and re.fullmatch("[0-9]+", k) for k in hits),
            "Invalid rewrite evidence",
        )
        counts[branches] += 1
    usage = run["usage"]
    require(
        set(usage) == set(COUNTERS)
        and all(type(v) is int and v >= 0 for v in usage.values())
        and usage["requests"] == n
        and n >= usage["completed"] >= max(n - counts[1], usage["reported_requests"])
        and set(run["models"]) <= {run["model"]},
        "Invalid rewrite usage",
    )
    return {str(k): v for k, v in sorted(counts.items())}


def summarize(rows, run):
    counts = validate(rows, run)
    paired = []
    times = []
    for (qid, gold, output), (_, _, _, _, api, lookup, ids) in zip(
        rows, run["records"], strict=True
    ):
        paired.append([qid, gold, {"before": ids, "after": output["after"]}])
        times.append((api + lookup) / 1000)
    return dict(
        comparison=study.stats(paired),
        branch_counts=counts,
        reranked=sum(r[2] for r in run["records"]),
        successful_searches=sum(r[3] for r in run["records"]),
        p50_ms=round(float(np.percentile(times, 50)), 3),
        p95_ms=round(float(np.percentile(times, 95)), 3),
    )


async def observe(kb, client, model, gate, qid, query):
    """Observe the unmodified rewrite and merge paths. Exclude only benchmark queueing."""
    calls = 0
    acquired = None
    branches = 0
    api = 0

    async def create(**kwargs):
        nonlocal calls
        messages = kwargs["messages"]
        require(
            calls == 0
            and kwargs["model"] == model
            and kwargs["max_tokens"] == 256
            and set(kwargs) == {"model", "max_tokens", "temperature", "messages"}
            and len(messages) == 1
            and messages[0]["role"] == "user"
            and ToolManager._clean_text(query) in messages[0]["content"],
            "Unexpected rewrite input",
        )
        calls += 1
        return await client.messages.create(**kwargs)

    manager = ToolManager(
        "", model=model, client=SimpleNamespace(messages=SimpleNamespace(create=create))
    )
    manager.register(knowledge_tool(kb))
    rewrite = manager.rewrite_query

    async def tracked(*args, **kwargs):
        nonlocal api, branches, acquired
        queries = await rewrite(*args, **kwargs)
        api = time.perf_counter_ns() - started
        branches = len(queries)
        await gate.acquire()
        acquired = time.perf_counter_ns()
        return queries

    manager.rewrite_query = tracked
    started = time.perf_counter_ns()
    try:
        result = await manager.search_with_rewrite("knowledge_search", query, study.K)
    finally:
        if acquired is not None:
            gate.release()
    require(acquired is not None and calls == 1, "Missing original rewrite")
    lookup = time.perf_counter_ns() - acquired
    ids = study.base.document_ids(result.data or [], True)
    return [qid, branches, result.reranked, result.success, api // 1000, lookup // 1000, ids]


async def measure(path, meta, rows, digest, models, parallel):
    require((study.ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch path")
    settings = settings_for_run(path.parent, True)
    questions = study.questions("fiqa")
    require(
        settings.model == meta["model"]
        and hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest() == meta["endpoint"]
        and study.base.digest(questions) == digest
        and len(rows) == len(questions),
        "Changed provider or public questions",
    )
    config = meta | dict(code=sources(), parallel=parallel)
    run = config | dict(started=now(), records=[], models=[], usage=dict.fromkeys(COUNTERS, 0))
    if path.exists():
        run = json.loads(path.read_bytes())
        require(all(run[k] == v for k, v in config.items()), "Changed run")
        validate(rows, run, partial=True)
    if len(run["records"]) < len(rows):
        provider = OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
        previous = run["usage"]
        gate = asyncio.Lock()
        try:
            with study.engines("fiqa", meta["device"], models) as (kb, _, _):
                for start in range(len(run["records"]), len(rows), parallel):
                    batch = questions[start : start + parallel]
                    old = snapshot(provider)
                    results = await asyncio.gather(
                        *(
                            observe(kb, provider, settings.model, gate, qid, text)
                            for qid, text, _ in batch
                        ),
                        return_exceptions=True,
                    )
                    for result in results:
                        if isinstance(result, BaseException):
                            raise result
                    run["records"].extend(results)
                    run["usage"] = {k: v + previous[k] for k, v in snapshot(provider).items()}
                    run["models"] = sorted(set(run["models"]) | provider.response_models)
                    run["updated"] = now()
                    require(run["code"] == sources(), "Source changed")
                    validate(rows, run, partial=True)
                    save(path, run)
                    print(len(run["records"]), run["usage"], flush=True)
                    require(
                        snapshot(provider)["completed"] > old["completed"] or len(batch) < parallel,
                        "Provider unavailable, original-query fallbacks retained",
                    )
        finally:
            await provider.close()
    run["summary"] = summarize(rows, run)
    save(path, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=study.ARCHIVE)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--live", action="store_true", help="Up to 648 billable public rewrites")
    parser.add_argument("--check-code", action="store_true")
    parser.add_argument("--models", type=Path, default=study.MODELS)
    parser.add_argument("--parallel", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    check = args.check_code or args.live
    meta, rows, digest = inputs(args.folder, check_code=check)
    path = args.report or args.folder / "rewrite.json"
    if args.live:
        asyncio.run(measure(path, meta, rows, digest, args.models, args.parallel))
    data = json.loads(path.read_bytes())
    require(all(data[k] == v for k, v in meta.items()), "Different comparison")
    if check:
        require(data["code"] == sources(), "Different rewrite implementation")
    result = summarize(rows, data)
    require(result == data["summary"], "Different rewrite metrics")
    print(result, data["usage"])


if __name__ == "__main__":
    main()
