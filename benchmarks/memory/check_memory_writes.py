"""Exercise two independent chat workers reading one Redis snapshot before either write."""

import argparse
import asyncio
import re
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from echomind.memory.manager import MemoryManager
from echomind.memory.models import MsgRole

REDIS = "redis:7-alpine@sha256:7f7d30b7fdd09467bac58198a1f166dd69789d348d4fe859cccb20e0cf287fbe"
# Initial turns, intervening committed turns from the first worker.
PLANS = [(1, 1), (6, 2), (7, 1), (7, 3), (8, 5), (11, 2), (12, 1), (12, 6)]


@contextmanager
def disposable_redis():
    """Never touch an existing Redis instance or compose project."""

    def docker(*args):
        return subprocess.check_output(["docker", *args], text=True, timeout=90).strip()

    cid = docker(
        "run",
        "--rm",
        "-d",
        "-p",
        "127.0.0.1::6379",
        REDIS,
        "redis-server",
        "--save",
        "",
        "--appendonly",
        "no",
    )
    if not re.fullmatch(r"[a-f0-9]{64}", cid):
        raise RuntimeError("Expected newly created Redis container ID")
    try:
        for _ in range(30):
            if docker("exec", cid, "redis-cli", "ping") == "PONG":
                break
            time.sleep(0.2)
        else:
            raise RuntimeError("Redis not ready")
        address = docker("port", cid, "6379/tcp")
        if not re.fullmatch(r"127\.0\.0\.1:\d+", address):
            raise RuntimeError("Unexpected test binding")
        yield "redis://" + address + "/0"
    finally:
        docker("stop", "-t", "2", cid)


async def interleave(a, b, turns, gap, user):
    """Represent a slow request B while A answers several requests, then inspect durable storage."""
    conv = "overlap"
    failures = 0

    async def write(worker, number, ctx=None):
        return await worker.add_turn(user, conv, f"Q{number:02}", f"R{number:02}", context=ctx)

    for n in range(turns):
        failures += await write(a, n)
    early, stale = await asyncio.gather(a.get_context(user, conv), b.get_context(user, conv))
    for n in range(turns, turns + gap):
        failures += await write(a, n, early if n == turns else None)
    failures += await write(b, turns + gap, stale)
    key = b._wm_key(user, conv)
    # Inspect the server, independently of either local recovery buffer.
    recent = b._decode(await b._redis.lrange(key, 0, -1))
    summary = await b._redis.get(key + ":summary") or ""
    expected = list(range(turns + gap + 1))
    questions = [int(i) for i in re.findall(r"user: Q(\d+)", summary)]
    answers = [int(i) for i in re.findall(r"assistant: R(\d+)", summary)]
    questions.extend(int(m.content[1:]) for m in recent if m.role == MsgRole.USER)
    answers.extend(int(m.content[1:]) for m in recent if m.role == MsgRole.ASSISTANT)
    isolated = await b.get_context(user + "-other", conv)
    ttl = [await b._redis.ttl(key)]
    if summary:
        ttl.append(await b._redis.ttl(key + ":summary"))
    return {
        "turns": turns,
        "gap": gap,
        "degraded": failures,
        "questions": questions,
        "answers": answers,
        "tail": len(recent),
        "ttl": all(0 < t <= b.TTL for t in ttl),
        "isolated": not isolated.recent_messages and not isolated.summary,
        "ordered": questions == answers == expected,
    }


async def measure(url=None):
    import chromadb

    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    workers = [MemoryManager(chroma=db, local=True, redis_url=url) for _ in range(2)]
    if not url:
        from fakeredis import FakeServer
        from fakeredis.aioredis import FakeRedis

        server = FakeServer()
        for worker in workers:
            worker._redis = FakeRedis(server=server, decode_responses=True)
    rows = []
    try:
        for turns, gap in PLANS:
            for i in range(2):
                item = await interleave(workers[i], workers[1 - i], turns, gap, uuid4().hex)
                rows.append({"first": i, **item})
    finally:
        for worker in workers:
            await worker.close()
    return {"code": experiment_digest(), "redis": "docker" if url else "fake", "rows": rows}


def score(report):
    rows = report["rows"]
    if [(r["turns"], r["gap"], r["first"]) for r in rows] != [
        (t, g, i) for t, g in PLANS for i in range(2)
    ]:
        raise ValueError("Missing schedule")
    lost = passed = 0
    for r in rows:
        expected = list(range(r["turns"] + r["gap"] + 1))
        ordered = expected == r["questions"] == r["answers"]
        if ordered != r["ordered"] or not r["ttl"] or not r["isolated"] or r["degraded"]:
            raise ValueError("Invalid state or unexpected degradation")
        lost += len(set(expected) - set(r["questions"]))
        passed += int(ordered)
    return {"passed": passed, "total": len(rows), "missing_turns": lost}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--redis", action="store_true", help="Start and remove one disposable local Redis container"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--observe", action="store_true", help="Capture an old baseline, including failed schedules"
    )
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new path")
    if args.redis:
        with disposable_redis() as url:
            data = asyncio.run(measure(url))
    else:
        data = asyncio.run(measure())
    summary = score(data)
    if args.output:
        from benchmarks.memory.memory_reference import save

        save(args.output, data)
    print(data["redis"], summary)
    return int(not args.observe and summary["passed"] != summary["total"])


if __name__ == "__main__":
    raise SystemExit(main())
