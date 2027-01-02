"""Replay same-clock messages on two independent writers and check both storage layers."""

import argparse
import asyncio
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from benchmarks.memory.check_memory_writes import disposable_redis
from benchmarks.memory.memory_reference import require, save
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from echomind.memory.manager import MemoryManager
from echomind.memory.models import Message, MsgRole

PLANS = [
    (pattern, turns, first)
    for pattern in ("unique", "repeat_question", "repeat_reply", "repeat_both")
    for turns in (8, 13)
    for first in (0, 1)
]


def turn(pattern, number):
    q = "Q" if pattern in ("repeat_question", "repeat_both") else f"Q{number}"
    a = "A" if pattern in ("repeat_reply", "repeat_both") else f"A{number}"
    stamp = datetime(2026, 5, 1)
    return [Message(MsgRole.USER, q, stamp), Message(MsgRole.ASSISTANT, a, stamp)]


def lines(messages):
    return [f"{m.role.value}: {m.content}" for m in messages]


def expected(pattern, turns):
    all_lines = [line for i in range(turns) for line in lines(turn(pattern, i))]
    archives = ["\n".join(all_lines[i : i + 10]) for i in range(0, len(all_lines) - 6, 10)]
    return all_lines, sorted(archives)


async def trial(workers, pattern, turns, first):
    user, conv = uuid4().hex, "overlap"
    degraded = 0
    for i in range(turns):
        incoming = turn(pattern, i)
        degraded += await workers[(first + i) % 2]._append(user, conv, incoming)
    reader = workers[(first + turns) % 2]
    key = reader._wm_key(user, conv)

    async def snapshot():
        rows = await reader._redis.lrange(key, 0, -1)
        summary = await reader._redis.get(key + ":summary") or ""
        archives = await asyncio.to_thread(reader._episodic.get, where={"user_id": user})
        return rows, summary, sorted(archives["documents"])

    previous = await snapshot()
    # Reuse the just-committed objects, exactly as when EXEC succeeded but the ACK was lost.
    degraded += await reader._append(user, conv, incoming)
    current = await snapshot()
    rows, summary, archives = current
    return dict(
        pattern=pattern,
        turns=turns,
        first=first,
        degraded=degraded,
        retry_unchanged=previous == current,
        recent=lines(reader._decode(rows)),
        summary=summary.splitlines(),
        archives=archives,
    )


async def measure(url=None):
    with isolated_chroma() as db:
        workers = [MemoryManager(chroma=db, local=True, redis_url=url) for _ in range(2)]
        if not url:
            from fakeredis import FakeServer
            from fakeredis.aioredis import FakeRedis

            server = FakeServer()
            for worker in workers:
                worker._redis = FakeRedis(server=server, decode_responses=True)
        try:
            rows = [await trial(workers, *plan) for plan in PLANS]
        finally:
            for worker in workers:
                await worker.close()
    return dict(code=experiment_digest(), redis="docker" if url else "fake", rows=rows)


def score(data):
    rows = data["rows"]
    require([(r["pattern"], r["turns"], r["first"]) for r in rows] == PLANS, "Unexpected schedule")
    passed = complete = windows = unchanged = recorded = missing = 0
    for row in rows:
        require(row["degraded"] == 0, "Unexpected Redis error")
        sequence, archives = expected(row["pattern"], row["turns"])
        actual = row["summary"] + row["recent"]
        matches = actual == sequence and len(row["recent"]) == 6
        intact = row["archives"] == archives
        retry = row["retry_unchanged"] is True
        complete += matches
        windows += intact
        unchanged += retry
        passed += matches and intact and retry
        recorded += len(actual)
        missing += max(0, len(sequence) - len(actual))
    return dict(
        total=len(rows),
        passed=passed,
        history=complete,
        archives=windows,
        retry=unchanged,
        recorded=recorded,
        missing=missing,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis", action="store_true", help="Run on an isolated temporary Redis.")
    parser.add_argument(
        "--observe", action="store_true", help="Report a failing historical baseline."
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output file")
    if args.redis:
        with disposable_redis() as url:
            data = asyncio.run(measure(url))
    else:
        data = asyncio.run(measure())
    report = score(data)
    if args.output:
        save(args.output, data)
    print(data["redis"], report)
    return int(not args.observe and report["passed"] != report["total"])


if __name__ == "__main__":
    raise SystemExit(main())
