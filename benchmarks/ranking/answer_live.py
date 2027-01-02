"""Opt-in public Live comparison through the real registered knowledge tool."""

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
from benchmarks.ranking import answer_quality as local
from benchmarks.retrieval import passage_index
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.providers.client import extract_text_content
from echomind.providers.openai_responses import OpenAIResponsesClient
from echomind.retrieval.passages.ranking import parse_order, payload, result_order
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager

K = local.K
ARMS = local.ARMS


def sources():
    return local.sources("fiqa") | {
        path: file_hash(local.ROOT / path)
        for path in (
            "api/main.py",
            "api/factory.py",
            "echomind/application/pipeline.py",
            "echomind/retrieval/factory.py",
            "echomind/providers/factory.py",
            "echomind/tools/knowledge.py",
            "echomind/tools/registry.py",
            "echomind/bootstrap.py",
            "echomind/config.py",
            "echomind/providers/openai_responses.py",
            "echomind/providers/client.py",
            "echomind/tools/manager.py",
            "benchmarks/shipping/verify_shipping.py",
            "benchmarks/ranking/answer_live.py",
        )
    }


def sample(study):
    """All test questions. On dev use a deterministic ID-only pilot, including unrankable cases."""
    positions = list(range(len(study["rows"])))
    if study["key"] == "fiqa_dev":

        def key(i):
            return hashlib.sha256(("slate-dev-1:" + study["rows"][i][0]).encode()).digest()

        return sorted(positions, key=key)[:72]
    require(study["key"] == "fiqa", "Expected public FiQA queries")
    return positions


def paired(study, run, *, partial=False):
    positions = sample(study)
    n = len(run["records"])
    require(
        0 < n <= len(positions) and (partial or n == len(positions)) and study["key"] == run["key"],
        "Incomplete live comparison",
    )
    rows, times, statuses = [], [], Counter()
    for i, (qid, state, lookup, vote, order) in zip(positions[:n], run["records"], strict=True):
        expected, gold, scores = study["rows"][i]
        slate = study["slates"][i]
        require(qid == expected and type(lookup) is int and type(vote) is int, "Changed cases")
        require(
            (not slate and state == "ineligible" and lookup == vote == 0)
            or (slate and state in {"live", "fallback"} and lookup > 0 and vote > 0),
            "Inconsistent request state",
        )
        output = raw = scores["after"]
        if state == "live":
            require(
                isinstance(order, list)
                and len(order) == min(len(slate), K)
                and all(type(p) is int and 1 <= p <= len(slate) for p in order)
                and len(set(order)) == len(order),
                "Invalid permutation",
            )
            raw = [slate[p - 1].split(":")[0] for p in order]
            output = [slate[p - 1].split(":")[0] for p in result_order(order, K)]
        else:
            require(order == [], "Invalid fallback")
        rows.append(
            [
                qid,
                gold,
                {"before": scores["before"], "local": scores["after"], "raw": raw, "after": output},
            ]
        )
        statuses[state] += 1
        if slate:
            times.append([lookup, vote, lookup + vote])
    usage = run["usage"]
    require(
        set(usage) == set(COUNTERS)
        and all(type(v) is int and v >= 0 for v in usage.values())
        and usage["requests"] == len(times)
        and usage["requests"] >= usage["completed"] >= statuses["live"]
        and usage["completed"] >= usage["reported_requests"]
        and (
            not usage["reported_requests"] or min(usage["input_tokens"], usage["output_tokens"]) > 0
        ),
        "Incorrect usage counts",
    )
    require(
        bool(run["model"])
        and set(run["models"]) <= {run["model"]}
        and re.fullmatch(r"[a-f0-9]{64}", run["endpoint"]),
        "Different model or endpoint",
    )
    return rows, times, dict(statuses)


def comparison(rows, left):
    return local.stats(
        [[qid, gold, {"before": p[left], "after": p["after"]}] for qid, gold, p in rows]
    )


def summary(study, run, *, check_code=False):
    if check_code:
        require(run["code"] == sources(), "Different Live implementation")
    rows, times, counts = paired(study, run)
    require(bool(times), "No eligible public requests")
    timing = {}
    for pos, name in enumerate(("lookup", "provider", "combined")):
        values = np.asarray(times)[:, pos] / 1000
        timing[name] = {
            metric: round(float(value), 3)
            for metric, value in zip(
                ("p50", "p95", "mean"),
                [*np.percentile(values, [50, 95]), values.mean()],
                strict=True,
            )
        }
    return {
        "v6_to_live": comparison(rows, "before"),
        "local_to_live": comparison(rows, "local"),
        "protection": comparison(rows, "raw"),
        "status": counts,
        "timing_ms": timing,
        "slate_or_local_hits": sum(
            bool(set(g).intersection([k.split(":")[0] for k in study["slates"][i]] or p["local"]))
            for i, (_, g, p) in zip(sample(study), rows, strict=True)
        ),
    }


async def search(kb, client, model, gate, query, slate, expected):
    """Serialize GPU work, overlap network I/O. Reject any unexpected provider input."""
    await gate.acquire()
    start = time.perf_counter_ns()
    sent = None
    reply = None

    async def checked(**kwargs):
        nonlocal sent, reply
        require(
            sent is None
            and kwargs
            == {
                "model": model,
                "system": expected[0],
                "max_tokens": 220,
                "messages": [{"role": "user", "content": expected[1]}],
            },
            "Unexpected prompt",
        )
        sent = time.perf_counter_ns()
        gate.release()
        reply = await client.messages.create(**kwargs)
        return reply

    try:
        tools = ToolManager(
            api_key="",
            model=model,
            client=SimpleNamespace(messages=SimpleNamespace(create=checked)),
        )
        tools.register(knowledge_tool(kb))
        result = await tools.search_with_rewrite("knowledge_search", query, K)
    finally:
        if sent is None:
            gate.release()
    end = time.perf_counter_ns()
    require(sent is not None, "Search did not reproduce the public candidate payload")
    require(
        result.success and result.reranked and result.answer_ranking in {"live", "fallback"},
        "Unexpected tool failure",
    )
    ids = [item["id"] for item in result.data]
    order = [slate.index(key) + 1 for key in ids]
    if result.answer_ranking == "fallback":
        require(ids == slate[:K], "Fallback changed local results")
        raw = []
    else:
        raw = parse_order(extract_text_content(reply.content), len(slate), K)
        require(order == result_order(raw, K), "Unexpected post-processing")
    return [result.answer_ranking, (sent - start) // 1000, (end - sent) // 1000, raw]


async def measure(study, path, anchor, models, parallel):
    require((local.ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch path")
    cases = local.questions(study["key"])
    require(local.base.digest(cases) == study["digest"], "Public questions changed")
    require(passage_index.identity()["sha256"] == local.legacy.WINDOW_SHA, "Changed corpus")
    # Do not send arbitrary checkpoint text to a provider. Check each request against
    # the original public query and the ordered, pinned chunks from the paired run.
    contents = {key: body for key, body, _ in passage_index.rows()}
    settings = settings_for_run(path.parent, True)
    meta = dict(
        key=study["key"],
        source=anchor,
        code=sources(),
        model=settings.model,
        endpoint=hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest(),
        parallel=parallel,
        device=study["device"],
    )
    run = meta | dict(started=now(), records=[], usage=dict.fromkeys(COUNTERS, 0), models=[])
    if path.exists():
        run = json.loads(path.read_bytes())
        require(all(run[k] == v for k, v in meta.items()), "Changed Live run")
        paired(study, run, partial=True)
    positions = sample(study)
    if len(run["records"]) < len(positions):
        previous = run["usage"]
        client = OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
        gate = asyncio.Lock()
        try:
            with local.engines("fiqa", study["device"], models) as (_, kb, _):
                kb.answer_ranking = "live"

                async def one(i):
                    qid, query, _ = cases[i]
                    slate = study["slates"][i]
                    if not slate:
                        return [qid, "ineligible", 0, 0, []]
                    expected = payload(query.strip(), [{"content": contents[k]} for k in slate], K)
                    return [
                        qid,
                        *await search(kb, client, settings.model, gate, query, slate, expected),
                    ]

                for offset in range(len(run["records"]), len(positions), parallel):
                    batch = positions[offset : offset + parallel]
                    results = await asyncio.gather(*(one(i) for i in batch), return_exceptions=True)
                    for record in results:
                        if isinstance(record, BaseException):
                            raise record
                    run["records"].extend(results)
                    run["models"] = sorted(set(run["models"]) | client.response_models)
                    run["usage"] = {k: v + previous[k] for k, v in snapshot(client).items()}
                    run["updated"] = now()
                    require(sources() == run["code"], "Source changed")
                    rows, _, counts = paired(study, run, partial=True)
                    save(path, run)
                    if offset % (parallel * 4) == 0 or len(rows) == len(positions):
                        print(
                            len(rows),
                            counts,
                            run["usage"],
                            local.base.score(rows, "after", K),
                            flush=True,
                        )
                    if len(rows) >= 6 and all(r[1] == "fallback" for r in run["records"][-6:]):
                        raise ValueError("Provider unhealthy. Paused with fallbacks retained.")
        finally:
            await client.close()
    run["summary"] = summary(study, run, check_code=True)
    save(path, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=local.ARCHIVE / "fiqa.json")
    parser.add_argument("--report", type=Path, default=local.ARCHIVE / "fiqa_live.json")
    parser.add_argument("--live", action="store_true", help="Issue billable calls for public FiQA")
    parser.add_argument("--models", type=Path, default=local.MODELS)
    parser.add_argument("--parallel", choices=range(1, 5), type=int, default=3)
    parser.add_argument("--check-code", action="store_true")
    args = parser.parse_args()
    study = json.loads(args.source.read_bytes())
    check = args.check_code or args.live
    require(local.summary(study, check_code=check) == study["summary"], "Changed comparison")
    anchor = file_hash(args.source)
    if args.live:
        asyncio.run(measure(study, args.report, anchor, args.models, args.parallel))
    run = json.loads(args.report.read_bytes())
    result = summary(study, run, check_code=check)
    require(
        run["source"] == anchor and run["device"] == study["device"] and run["summary"] == result,
        "Changed Live results",
    )
    print(result["status"], run["usage"], result["v6_to_live"]["metrics"], result["timing_ms"])


if __name__ == "__main__":
    main()
