"""Inject a stalled summary after a completed demo answer. No model API calls."""

import argparse
import asyncio
import tempfile
import time
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace

import httpx

from api.factory import create_app
from benchmarks.memory.check_memory_writes import disposable_redis
from benchmarks.memory.memory_reference import require, save
from benchmarks.routing.benchmark_routing import operational_counts
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from echomind.config import Settings
from echomind.memory.personal_recall import records

SCENARIOS = ("healthy", "error", "stall")
ARMS = ("standard", "adaptive")
VALUE = "双列"
MARKER = "738109"
TIMEOUT = 2


class SummaryProbe:
    def __init__(self, stage):
        self.stage = stage
        self.messages = self
        self.calls = self.cancelled = 0

    async def create(self, **kwargs):
        self.calls += 1
        prompt = kwargs["messages"][0]["content"]
        require(
            prompt.startswith("总结对话的已知事实") and MARKER not in prompt,
            "Invalid injected request",
        )
        if self.stage == "stall":
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled += 1
        if self.stage == "error":
            raise TimeoutError("Injected model failure")
        return SimpleNamespace(content=["- 用户的看板布局是双列。"])


async def trial(http, runtime, arm, stage):
    mem = runtime.memory
    mem.memory_summary = arm
    user = arm + "-" + stage
    conv = "window"
    key = mem._wm_key(user, conv)
    probe = SummaryProbe(stage)
    mem._client = probe
    seed = [
        ("我想整理文档。", "请先保存。"),
        ("验证码是 " + MARKER, "请不要透露验证码。"),
        ("我的看板布局是双列。", "已记录。"),
        ("怎么添加批注？", "选中一段文字。"),
        ("有没有其他方式？", "可以在侧边栏操作。"),
        ("第六轮", "收到"),
        ("第七轮", "收到"),
    ]
    for q, a in seed:
        require(not await mem.add_turn(user, conv, q, a), "Seed failed")
    before = operational_counts(runtime)["writes"]
    started = time.perf_counter()
    question = "申请退款"
    reply = await http.post("/chat", json={"message": question, "conv_id": conv, "user_id": user})
    elapsed = round((time.perf_counter() - started) * 1000)
    body = reply.json()
    summary = await mem._redis.get(key + ":summary") or ""
    tail = mem._decode(await mem._redis.lrange(key, 0, -1))
    docs = await asyncio.to_thread(mem._episodic.get, where={"user_id": user})
    ctx = await mem.get_context(user, "new", "看板布局")
    outsider = await mem.get_context(user + "-other", "new", "看板布局")
    evidence = " ".join(records(ctx))
    return dict(
        arm=arm,
        stage=stage,
        http=reply.status_code,
        ms=elapsed,
        calls=probe.calls,
        cancelled=probe.cancelled,
        degraded=body.get("degraded"),
        trace=body.get("trace", []),
        answer="审核" in body.get("response", ""),
        recent=[m.content for m in tail]
        == [v for p in seed[-2:] for v in p] + [question, body.get("response")],
        archive=bool(summary) and docs["documents"] == [summary] and VALUE in summary,
        visible=VALUE in evidence,
        private=MARKER not in summary + evidence and not outsider.relevant_history,
        writes=operational_counts(runtime)["writes"] - before,
    )


async def measure(url=None):
    async with AsyncExitStack() as stack:
        folder = stack.enter_context(tempfile.TemporaryDirectory(prefix="lm-stall-"))
        db = stack.enter_context(isolated_chroma())
        settings = Settings(
            mode="demo",
            data_dir=Path(folder),
            redis_url=url or "",
            chat_timeout=TIMEOUT,
            monitor_interval=3600,
        )
        app = create_app(settings, chroma_client=db)
        await stack.enter_async_context(app.router.lifespan_context(app))
        http = await stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
            )
        )
        rt = app.state.runtime
        if not url:
            from fakeredis.aioredis import FakeRedis

            rt.memory._redis = FakeRedis(decode_responses=True)
        rows = [await trial(http, rt, a, s) for a in ARMS for s in SCENARIOS]
        return dict(
            code=experiment_digest(),
            redis="docker" if url else "fake",
            timeout_s=TIMEOUT,
            rows=rows,
        )


def score(report):
    rows = report["rows"]
    require(
        [(r["arm"], r["stage"]) for r in rows] == [(a, s) for a in ARMS for s in SCENARIOS]
        and report["timeout_s"] == TIMEOUT,
        "Missing timeout control",
    )
    passed = 0
    for row in rows:
        require(
            row["calls"] == 1
            and row["cancelled"] == int(row["stage"] == "stall")
            and row["private"]
            and not row["writes"],
            "Unexpected provider or storage behavior",
        )
        degraded = row["stage"] != "healthy"
        passed += int(
            row["http"] == 200
            and all(row[k] for k in ("answer", "recent", "archive", "visible"))
            and row["degraded"] is degraded
            and ("memory_summary_fallback" in row["trace"]) == degraded
        )
    return dict(
        passed=passed,
        total=len(rows),
        timeouts=sum(r["http"] == 504 for r in rows),
        archived=sum(r["archive"] for r in rows),
        visible=sum(r["visible"] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis", action="store_true")
    parser.add_argument("--observe", action="store_true", help="Save a failing pre-fix baseline.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output")
    if args.redis:
        with disposable_redis() as url:
            data = asyncio.run(measure(url))
    else:
        data = asyncio.run(measure())
    summary = score(data)
    if args.output:
        save(args.output, data)
    print(data["redis"], summary)
    return int(not args.observe and summary["passed"] != summary["total"])


if __name__ == "__main__":
    raise SystemExit(main())
