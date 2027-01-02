"""Paired intent benchmark for EchoMind's live Responses provider. No model weights."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.intent.dynamic_label_benchmark import (
    DATASETS,
    HOLDOUT,
    ROOT,
    digest,
    load_dataset,
    paired,
    score,
)
from echomind.config import Settings
from echomind.intent.recognizer import IntentRecognizer
from echomind.providers.openai_responses import OpenAIResponsesClient, ResponsesError

ARMS = ("static", "adaptive", "retrieval", "dynamic")
SPLITS = (*DATASETS, HOLDOUT)
COMPARISONS = (("static", "adaptive"), ("static", "retrieval"), ("retrieval", "dynamic"))
INPUTS = (
    "echomind/intent/recognizer.py",
    "echomind/intent/models.py",
    "echomind/intent/patterns.py",
    "echomind/intent/templates.py",
    "echomind/intent/service.py",
    "echomind/intent/contrast.py",
    "echomind/intent/support.py",
    "echomind/intent/recovery.py",
    "echomind/evidence.py",
    "echomind/lexicon.py",
    "echomind/config.py",
    "echomind/intent/boundaries.py",
    "echomind/intent/examples.py",
    "echomind/providers/openai_responses.py",
    "echomind/support/shipping.py",
    "echomind/providers/client.py",
)
COUNTERS = ("requests", "completed", "reported_requests", "input_tokens", "output_tokens")
REQUEST_TIMEOUT_S = 60


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(path, data):
    """Replace only a complete JSON checkpoint, even on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def fingerprint():
    h = hashlib.sha256()
    for rel in INPUTS:
        h.update(rel.encode() + b"\0")
        h.update((ROOT / rel).read_text(encoding="utf-8").encode())
    return h.hexdigest()


def snapshot(client):
    return {"requests": client.requests, "completed": client.completed, **client.usage}


class PairedRequests:
    """Share byte-equivalent inputs inside one case only, including failed requests."""

    def __init__(self, provider):
        self.provider = provider
        self.messages = self
        self.seen = {}
        self.ids = []
        self.calls = []

    async def create(self, **kwargs):
        key = json.dumps(kwargs, ensure_ascii=False, sort_keys=True)
        if key not in self.seen:
            started = time.perf_counter()
            try:
                # A stream can send keep-alives without ever yielding response.completed.
                async with asyncio.timeout(REQUEST_TIMEOUT_S):
                    value = await self.provider.messages.create(**kwargs)
                status = "completed"
            except TimeoutError:
                value = ResponsesError()
                status = "deadline"
            except asyncio.CancelledError:
                # The recognizer can cancel just the refinement after its deadline.
                self.ids.append(len(self.calls))
                self.calls.append(["cancelled", round((time.perf_counter() - started) * 1000)])
                raise
            except ResponsesError as exc:
                value = exc
                status = str(exc.status or "transport_or_protocol")
            elapsed = round((time.perf_counter() - started) * 1000)
            self.seen[key] = (len(self.calls), value)
            self.calls.append([status, elapsed])
        index, value = self.seen[key]
        self.ids.append(index)
        if isinstance(value, ResponsesError):
            raise value
        return value


class ObservedRecognizer(IntentRecognizer):
    """Record only the parsed business label before fusion. Never retain raw model text."""

    model_label = None

    async def _llm_recognize(self, *args, **kwargs):
        data = await super()._llm_recognize(*args, **kwargs)
        self.model_label = "failed" if data.get("failed") else data["intent"].value
        return data


async def evaluate_case(client, model, case, index, strategies=ARMS):
    shared = PairedRequests(client)
    arms = {}
    # Alternate which prompt runs first. Each strategy receives a fresh cache.
    order = strategies if index % 2 == 0 else strategies[::-1]
    for arm in order:
        rec = ObservedRecognizer("", model=model, client=shared, intent_strategy=arm)
        shared.ids = []
        result = await rec.recognize(case.message, history=(case.context or {}).get("history"))
        arms[arm] = {
            "prediction": result.intent.value,
            "model_label": rec.model_label,
            "failed": result.provider_failed,
            "calls": shared.ids,
            "stats": {k: v for k, v in rec.dynamic_stats.items() if v},
        }
    return {"arms": arms, "calls": shared.calls}


def summarize(gold, rows):
    systems = {}
    for arm in ARMS:
        results = [row["arms"][arm] for row in rows]
        stats = Counter()
        for result in results:
            stats.update(result["stats"])
        predicted = [result["prediction"] for result in results]
        systems[arm] = {
            **score(gold, predicted),
            "predictions": predicted,
            "model_labels": [r["model_label"] for r in results],
            "classification_failed_indices": [i for i, r in enumerate(results) if r["failed"]],
            "rule_only": sum(not r["calls"] for r in results),
            "logical_calls": sum(len(r["calls"]) for r in results),
            "stats": dict(stats),
        }
    changes = {
        f"{a}_to_{b}": paired(gold, systems[a]["predictions"], systems[b]["predictions"])
        for a, b in COMPARISONS
    }
    return systems, changes


def describe(checkpoint):
    n = len(checkpoint["rows"])
    if not n or n != len(checkpoint["gold"]):
        raise ValueError("cannot publish an interrupted run")
    if checkpoint["usage"]["requests"] and not checkpoint["usage"]["completed"]:
        raise RuntimeError("no live responses completed")
    gold = checkpoint["gold"][:n]
    systems, changes = summarize(gold, checkpoint["rows"])
    return {
        **{k: v for k, v in checkpoint.items() if k not in ("rows", "gold")},
        "samples": n,
        "gold": gold,
        "systems": systems,
        "changes": changes,
        "calls": [row["calls"] for row in checkpoint["rows"]],
        "call_map": {
            arm: [row["arms"][arm]["calls"] for row in checkpoint["rows"]] for arm in ARMS
        },
    }


def recheck_plan(report):
    """Only retry transport failures and unparseable classifications, never label errors."""
    plan = {}
    for i, calls in enumerate(report["calls"]):
        affected = [
            a
            for a in ARMS
            if report["systems"][a]["model_labels"][i] == "failed"
            or any(calls[k][0] != "completed" for k in report["call_map"][a][i])
        ]
        if affected:
            plan[str(i)] = affected
    return plan


def report_id(report):
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


async def recheck(client, cases, report, path):
    """One additional observation per affected arm. Never overwrite first-pass results."""
    plan = recheck_plan(report)
    result = {
        "source": report_id(report),
        "rows": {},
        "usage": dict.fromkeys(COUNTERS, 0),
        "response_models": [],
    }
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["source"] != result["source"]:
            raise ValueError("recheck does not match original results")
        result = previous
    for key, strategies in plan.items():
        if key in result["rows"]:
            continue
        before = snapshot(client)
        row = await evaluate_case(client, report["model"], cases[int(key)], int(key), strategies)
        result["rows"][key] = row
        after = snapshot(client)
        for k in COUNTERS:
            result["usage"][k] += after[k] - before[k]
        result["response_models"] = sorted(set(result["response_models"]) | client.response_models)
        save(path, result)
        if any(s in {"401", "402", "403", "404", "429"} for s, _ in row["calls"]):
            raise RuntimeError("provider unavailable during recheck")
    print(report["dataset"], "rechecked cases", len(plan), result["usage"], flush=True)


def prepare(name, settings, path, limit):
    cases, _, meta = load_dataset(name, False)
    cases = cases[:limit]
    identity = {
        "version": 1,
        "dataset": name,
        **meta,
        "test_sha256": digest(cases),
        "gold": [x.expected_intent for x in cases],
        "model": settings.model,
        "provider": settings.provider,
        "recognizer_sha256": fingerprint(),
        "endpoint_sha256": hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest(),
        "strategies": list(ARMS),
    }
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if any(data.get(k) != v for k, v in identity.items()):
            raise ValueError(f"{name}: checkpoint does not match the run")
        if len(data["rows"]) > len(cases):
            raise ValueError("checkpoint exceeds split size")
        # Earlier checkpoints recorded the previous batch's stop condition.
        # Keep its failures, and allow a new explicit --live invocation to continue.
        if data.get("blocked"):
            del data["blocked"]
        return cases, data
    return cases, {
        **identity,
        "rows": [],
        "usage": dict.fromkeys(COUNTERS, 0),
        "response_models": [],
        "elapsed_s": 0.0,
    }


async def run_split(client, cases, data, path, concurrency):
    name = data["dataset"]
    offset = len(data["rows"])
    data.setdefault("started", now())
    print(f"{name}: {offset}/{len(cases)}", flush=True)
    for start in range(offset, len(cases), concurrency):
        t0 = time.perf_counter()
        before = snapshot(client)
        batch = await asyncio.gather(
            *(
                evaluate_case(client, data["model"], case, i)
                for i, case in enumerate(cases[start : start + concurrency], start)
            )
        )
        after = snapshot(client)
        for k in COUNTERS:
            data["usage"][k] += after[k] - before[k]
        data["rows"].extend(batch)
        data["elapsed_s"] = round(data["elapsed_s"] + time.perf_counter() - t0, 3)
        data["response_models"] = sorted(set(data["response_models"]) | client.response_models)
        data["updated"] = now()
        statuses = [s for row in batch for s, _ in row["calls"]]
        blocked = any(s in {"401", "402", "403", "404", "429"} for s in statuses) or bool(
            statuses and "completed" not in statuses
        )
        save(path, data)
        n = len(data["rows"])
        if n == len(cases) or start == offset or n // 20 != start // 20:
            print(f"{name}: {n}/{len(cases)}  {data['usage']}", flush=True)
        if blocked:
            raise RuntimeError(f"{name}: provider unavailable, stopped after saving this batch")
    report = describe(data)
    print(name, {a: r["correct"] for a, r in report["systems"].items()}, flush=True)
    return report


async def run(args):
    settings = Settings.from_env()
    if settings.mode != "live" or settings.provider != "openai":
        raise ValueError("configure the live OpenAI Responses provider")
    # Fail before the first billable request if any split or checkpoint is unusable.
    jobs = []
    for name in dict.fromkeys(args.dataset):
        path = args.directory / f"{name}.checkpoint.json"
        cases, data = prepare(name, settings, path, args.limit)
        if args.recheck_failures and len(data["rows"]) != len(cases):
            raise ValueError(f"{name}: recheck requires a completed first pass")
        jobs.append((cases, data, path))
    for cases, data, path in jobs:
        if args.recheck_failures:
            client = OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
            try:
                retry_path = args.directory / f"{data['dataset']}.recheck.json"
                await recheck(client, cases, describe(data), retry_path)
            finally:
                await client.close()
            continue
        if len(data["rows"]) < len(cases):
            client = OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
            try:
                report = await run_split(client, cases, data, path, args.concurrency)
            finally:
                await client.close()
        else:
            report = describe(data)
        save(args.directory / f"{data['dataset']}.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", required=True, action="store_true", help="Send billable API requests"
    )
    parser.add_argument("--dataset", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument(
        "--directory", type=Path, required=True, help="Dedicated resumable run directory"
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Prefix for smoke testing only")
    parser.add_argument(
        "--recheck-failures",
        action="store_true",
        help="Retry failed classifications once in a separate file",
    )
    args = parser.parse_args()
    if not 1 <= args.concurrency <= 8 or (args.limit is not None and args.limit < 1):
        parser.error("concurrency must be 1..8 and limit must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
