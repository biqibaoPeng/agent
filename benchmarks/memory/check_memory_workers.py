"""Replay simultaneous commits from two Python processes against a temporary Redis."""

import argparse
import asyncio
import multiprocessing
import re
from contextlib import ExitStack
from pathlib import Path

from benchmarks.memory.check_memory_writes import disposable_redis
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from echomind.memory.manager import MemoryManager

CONVERSATIONS = 8
PAIRS = 15


def _process(url, worker, barrier):
    import chromadb

    async def run():
        db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
        client = MemoryManager(redis_url=url, chroma=db, local=True)
        try:
            for index in range(CONVERSATIONS):
                conv = f"stress-{index}"
                for step in range(PAIRS):
                    ctx = await client.get_context("one", conv)
                    # Each process owns a distinct event loop and connection.
                    # Neither may commit until both have read the same starting state.
                    barrier.wait()
                    tag = 2 * step + worker
                    failed = await client.add_turn(
                        "one", conv, f"Q{tag:02}", f"R{tag:02}", context=ctx
                    )
                    require(not failed, "Unexpected degraded write")
                    barrier.wait()
        finally:
            await client.close()

    asyncio.run(run())


async def _read(url):
    import chromadb

    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    reader = MemoryManager(redis_url=url, chroma=db, local=True)
    try:
        records = []
        for idx in range(CONVERSATIONS):
            conv = f"stress-{idx}"
            key = reader._wm_key("one", conv)
            stored = await reader._redis.lrange(key, 0, -1)
            recent = reader._decode(stored)
            summary = await reader._redis.get(key + ":summary") or ""
            lines = summary.splitlines() + [f"{m.role.value}: {m.content}" for m in recent]
            tags = []
            for j in range(0, len(lines), 2):
                question = re.fullmatch(r"user: Q(\d\d)", lines[j])
                require(
                    question is not None
                    and j + 1 < len(lines)
                    and lines[j + 1] == "assistant: R" + question[1],
                    "Unpaired message",
                )
                tags.append(int(question[1]))
            records.append(
                dict(
                    conversation=idx,
                    committed=tags,
                    tail=len(recent),
                    ttl=min(
                        await reader._redis.ttl(key), await reader._redis.ttl(key + ":summary")
                    ),
                )
            )
        return records
    finally:
        await reader.close()


def score(data):
    require(data["redis"] == "docker" and data["processes"] == 2, "Wrong Redis setup")
    rows = data["rows"]
    require([r["conversation"] for r in rows] == list(range(CONVERSATIONS)), "Incomplete run")
    first = [0, 0]
    complete = missing = 0
    for row in rows:
        require(set(row) == {"conversation", "committed", "tail", "ttl"}, "Invalid worker record")
        tags = row["committed"]
        require(
            len(tags) == len(set(tags))
            and all(type(t) is int and 0 <= t < PAIRS * 2 for t in tags),
            "Duplicate or invalid turn",
        )
        sequence = [t // 2 for t in tags]
        require(sequence == sorted(sequence), "Reordered across synchronized batches")
        missing += PAIRS * 2 - len(tags)
        complete += len(tags) == PAIRS * 2
        for a, b in zip(tags, tags[1:]):
            if a // 2 == b // 2:
                first[a % 2] += 1
        require(
            0 < row["ttl"] <= MemoryManager.TTL
            and MemoryManager.KEEP <= row["tail"] <= MemoryManager.WORKING_MAX
            and row["tail"] % 2 == 0,
            "Window failure",
        )
    return {
        "conversations": len(rows),
        "complete": complete,
        "turns": len(rows) * PAIRS * 2,
        "missing": missing,
        "first_by_worker": first,
    }


def measure():
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2, timeout=60)
    with disposable_redis() as url, ExitStack() as cleanup:
        jobs = [ctx.Process(target=_process, args=(url, i, barrier)) for i in range(2)]
        for proc in jobs:
            proc.start()
            cleanup.callback(proc.join, 5)
            cleanup.callback(lambda job=proc: job.terminate() if job.is_alive() else None)
        for proc in jobs:
            proc.join(180)
            require(proc.exitcode == 0, "Redis worker failed or stalled")
        return {
            "code": experiment_digest(),
            "driver": sha(Path(__file__).read_text(encoding="utf8")),
            "redis": "docker",
            "processes": 2,
            "rows": asyncio.run(_read(url)),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--redis",
        action="store_true",
        required=True,
        help="Start an isolated Docker Redis and stop it on exit",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--observe", action="store_true", help="Report baseline losses without failing"
    )
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output")
    data = measure()
    if args.output:
        save(args.output, data)
    result = score(data)
    print(result)
    if result["missing"] and not args.observe:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
