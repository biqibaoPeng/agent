"""Time-bound /chat under a stalled provider. No text generation or external model requests.

The provider double responds deterministically except at one chosen stage, where
only cancellation unblocks it. Storage, retrieval, orchestration, evidence checks,
request timers and authorization run through the application.
"""

import argparse
import asyncio
import json
import re
import secrets
import tempfile
import time
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace

import httpx

from api.factory import create_app
from benchmarks.routing.benchmark_routing import PHASES
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from benchmarks.shipping.verify_tau_evidence import require
from echomind.config import ROOT, Settings

ARCHIVE = ROOT / "docs/evidence/routing/timeout.json"
SCENARIOS = {
    "healthy": "退款申请多久审核",
    "intent": "申请退款后多久可以审核？",
    "rewrite": "订单号 SF12345678901，退款需要多久审核？",
    "rank": "订单号 SF12345678902，提交退款后多久审核？",
    "answer": "我的退款申请要几天审核？",
    "handoff": "请帮我转人工客服",
}
PACED = {"paced": "订单号 SF12345678903，退款申请几天能审核？"}
STEP_SHARE = 0.18


class StalledProvider:
    def __init__(self, seconds=45):
        self.pace = seconds * STEP_SHARE
        self.messages = self
        self.reset("healthy")

    def reset(self, stage):
        self.stage = stage
        self.called = []
        self.cancelled = []

    async def create(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        phase = next(v for k, v in PHASES.items() if prompt.startswith(k))
        self.called.append(phase)
        if self.stage == "paced":
            await asyncio.sleep(self.pace)
        if phase == self.stage:
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled.append(phase)
        if phase == "intent":
            data = {"intent": "billing", "confidence": 0.99}
        elif phase == "rewrite":
            data = ["订单查询", "账户安全", "会员积分"]
        elif phase == "rank":
            # Exercise a functioning ranker on the paced path. Replaying the
            # first three indices blindly can discard the original passage.
            query = prompt.splitlines()[1]
            choices = re.findall(r'^(\d+)\. .*?"title": "([^"]+)"', prompt, flags=re.M)
            data = [int(i) for i, title in choices if title[:2] in query]
        else:
            docs = json.loads(prompt.split("\n", 2)[1])["documents"]
            index = next(i for i, d in enumerate(docs) if d["title"] == "退款政策")
            quote = next(s for s in docs[index]["content"].split("。") if "工作日内审核" in s)
            data = {
                "sufficient": True,
                "answer": quote + "。",
                "evidence": [{"index": index, "quote": quote}],
            }
        return SimpleNamespace(content=[{"type": "text", "text": json.dumps(data)}])


async def arm(mode, seconds):
    async with AsyncExitStack() as stack:
        folder = stack.enter_context(tempfile.TemporaryDirectory(prefix="route-deadline-"))
        db = stack.enter_context(isolated_chroma())
        cases = {**SCENARIOS, **PACED}
        users = {k: secrets.token_hex(24) for k in cases}
        config = Settings(
            mode="live",
            provider="openai",
            model="local-test-double",
            base_url="https://test.invalid/v1",
            api_key=secrets.token_hex(24),
            users=users,
            admin_key=secrets.token_hex(24),
            data_dir=Path(folder),
            allowed_hosts=["test"],
            monitor_interval=3600,
            chat_timeout=seconds,
            retrieval_routing=mode,
        )
        provider = StalledProvider(seconds)
        app = create_app(config, client=provider, chroma_client=db)
        await stack.enter_async_context(app.router.lifespan_context(app))
        http = await stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
            )
        )
        rows = {}
        previous_count = 0
        for name, question in cases.items():
            provider.reset(name)
            t0 = time.perf_counter()
            response = await http.post(
                "/chat",
                headers={"Authorization": "Bearer " + users[name]},
                json={"message": question, "conv_id": "timeout"},
            )
            duration = round((time.perf_counter() - t0) * 1000)
            reply = response.json()
            with app.state.runtime.tickets.connection() as conn:
                count = conn.execute("SELECT count(*) FROM ticket").fetchone()[0]
            rows[name] = {
                "http": response.status_code,
                "ms": duration,
                "calls": provider.called,
                "cancelled": provider.cancelled,
                "trace": reply.get("trace", []),
                "degraded": reply.get("degraded"),
                "tickets": count - previous_count,
                "sources": [d["title"] for d in reply.get("sources", [])],
            }
            previous_count = count
            print(mode, name, response.status_code, duration, count, flush=True)
        return rows


async def measure(seconds):
    version = experiment_digest()
    # Serial runs avoid contention between the two Chroma embedding pools.
    full = await arm("full", seconds)
    auto = await arm("auto", seconds)
    require(version == experiment_digest(), "Application code changed while measuring")
    return {
        "code": version,
        "seconds": seconds,
        "external_model": False,
        "paced_call_share": STEP_SHARE,
        "full": full,
        "auto": auto,
    }


def validate(report):
    require(bool(re.fullmatch(r"[0-9a-f]{64}", report["code"])), "Invalid experiment digest")
    require(report["external_model"] is False, "This experiment uses an injected provider")
    require(0 < report["seconds"] <= 120, "Invalid chat timeout")
    limit = report["seconds"] * 1000
    paced = "paced_call_share" in report
    if paced:
        require(report["paced_call_share"] == STEP_SHARE, "Wrong paced call duration")
    for mode in ("full", "auto"):
        rows = report[mode]
        require(
            set(rows) == (set(SCENARIOS) | set(PACED) if paced else set(SCENARIOS)), "Missing case"
        )
        for name, row in rows.items():
            require(
                type(row["tickets"]) is int and row["tickets"] == int(name == "handoff"),
                f"Unexpected side effect {mode} {name}",
            )
            require(type(row["ms"]) is int and row["ms"] >= 0, "Incorrect elapsed time")
            calls = row["calls"]
            require(
                set(calls) <= set(PHASES.values()) and len(calls) == len(set(calls)),
                "Unexpected duplicate or unknown call",
            )
            if name in {"handoff", "healthy"}:
                require(not row["cancelled"], "Healthy requests should not be cancelled")
            if name == "handoff":
                require(
                    row["http"] == 200 and row["calls"] == [] and "create_ticket" in row["trace"],
                    "Handoff path changed",
                )
                continue
            if name == "paced":
                require(
                    row["http"] == 200
                    and row["degraded"] is False
                    and not row["cancelled"]
                    and calls == ["intent", "rewrite", "rank", "answer"]
                    and "retrieval_direct" not in row["trace"]
                    and not any(event.startswith("retrieval_budget_") for event in row["trace"])
                    and "evidence_supported" in row["trace"]
                    and row["sources"] == ["退款政策"]
                    and limit * STEP_SHARE * 4 - 10 <= row["ms"] < limit,
                    "Premature cancellation in paced pipeline",
                )
                continue
            if name != "healthy":
                require(
                    row["cancelled"] == [name] and row["calls"].count(name) == 1,
                    f"Failed to cancel {mode} {name}",
                )
            if name == "answer" or (mode == "full" and name != "healthy"):
                require(row["http"] == 504, "Stalled required step should time out")
                require(row["ms"] >= limit - 5 and calls[-1] == name, "Wrong outer timeout")
                require(not row["sources"] and not row["trace"], "Unexpected timeout response")
                continue
            require(
                row["http"] == 200
                and row["sources"] == ["退款政策"]
                and "evidence_supported" in row["trace"],
                f"Lost evidence {mode} {name}",
            )
            if name == "healthy":
                require(not row["degraded"], "Unexpected degradation")
                require(("retrieval_direct" in row["trace"]) == (mode == "auto"), "Wrong route")
            else:
                stage = "rerank" if name == "rank" else name
                require(
                    row["degraded"] and "retrieval_budget_" + stage in row["trace"],
                    f"Hidden degradation {name}",
                )
                require(row["calls"][-1] == "answer", "Missing final answer")
                cutoff = limit * 2 / 3 if paced else limit / 2
                require(cutoff - 5 <= row["ms"] < limit, "Optional deadline not respected")
    return {
        mode: {name: r["http"] for name, r in report[mode].items()} for mode in ("full", "auto")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measure", type=Path, help="Run the synthetic fault experiment, saving to a new file"
    )
    parser.add_argument(
        "--seconds", type=float, default=Settings.model_fields["chat_timeout"].default
    )
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.measure:
        if args.measure.exists():
            parser.error("Choose a new output path")
        report = asyncio.run(measure(args.seconds))
        args.measure.parent.mkdir(exist_ok=True, parents=True)
        with args.measure.open("x", encoding="utf8") as out:
            json.dump(report, out, ensure_ascii=False, indent=2)
            out.write("\n")
    else:
        report = json.loads(args.archive.read_bytes())
    print(json.dumps(validate(report)))


if __name__ == "__main__":
    main()
