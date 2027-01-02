"""Live smoke through real summary, Redis, Chroma and authenticated /chat. Synthetic data only."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path

import httpx

from api.factory import create_app
from benchmarks.grounding.evidence_benchmark import usage
from benchmarks.memory.benchmark_memory import ContextClient, normalize
from benchmarks.memory.check_memory_writes import disposable_redis
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.routing.audit_route_transfer import configure_encoder, limit_embedding_threads
from benchmarks.routing.benchmark_routing import operational_counts
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.config import ROOT, Settings

VALUES = ("银杏黄", "湖水蓝", "风帆")
ASK = "你还记得我目前常用的笔记主题颜色是什么吗？"
CHECKS = (
    ("owner", "owner", ASK, VALUES[1]),
    ("other", "other", ASK, "不清楚"),
    ("independent", "owner", "还记得我之前提到的书签图案是什么吗？", VALUES[2]),
)


class FlowClient(ContextClient):
    summaries = 0

    async def create(self, **kwargs):
        result = await super().create(**kwargs)
        content = kwargs["messages"][0]["content"]
        if isinstance(content, str) and content.startswith("总结对话的已知事实"):
            self.summaries += 1
        return result


def verify(data, *, pilot=False):
    require(
        set(data)
        == {
            "code",
            "driver",
            "model",
            "observed",
            "timeout_s",
            "redis",
            "usage",
            "writes",
            "denied",
            "rows",
        },
        "Unexpected flow data",
    )
    rows = data["rows"]
    count = 2 if pilot else len(VALUES)
    require(len(rows) == count * 2, "Incomplete memory flow")
    for i, row in enumerate(rows[:count]):
        require(
            set(row)
            == {
                "stage",
                "turns",
                "before",
                "recent",
                "summary_calls",
                "summary_contains_value",
                "archive_matches",
                "redis_matches",
                "dated",
                "summary_sha256",
                "ok",
            }
            and re.fullmatch("[a-f0-9]{64}", row["summary_sha256"])
            and row["stage"] == f"archive-{i}"
            and row["turns"] == 8
            and row["before"] == 14
            and row["recent"] == 6
            and row["summary_calls"] == 1
            and row["summary_contains_value"]
            and row["archive_matches"]
            and row["redis_matches"]
            and row["dated"],
            f"Missing committed summary at archive-{i}",
        )
    for i, row in enumerate(rows[count:]):
        require(
            set(row) == {"stage", "correct", "fresh", "isolated", "response_sha256", "trace", "ok"}
            and re.fullmatch("[a-f0-9]{64}", row["response_sha256"])
            and row["stage"] == CHECKS[i][0]
            and row["ok"]
            and row["correct"]
            and row["fresh"]
            and row["trace"]
            == [
                "intent",
                "memory_recall",
                "memory_insufficient" if CHECKS[i][1] == "other" else "memory_supported",
            ]
            and row["isolated"],
            "Failed independent recall",
        )
    require(
        data["denied"] == 403
        and data["writes"] == 0
        and data["model"]
        and data["observed"] == [data["model"]]
        and data["redis"] == "docker"
        and data["timeout_s"] == 45
        and data["usage"]["requests"] == data["usage"]["completed"] > 2,
        "Memory flow side effect or outage",
    )
    for row in rows[:count]:
        require(row["ok"] is True, f"Source chat failed or degraded at {row['stage']}")
    return {
        "archives": count,
        "recall": count,
        "denied": data["denied"],
        "requests": data["usage"]["requests"],
    }


async def measure(url, folder):
    folder.mkdir(exist_ok=True, parents=True)
    code = experiment_digest()
    async with AsyncExitStack() as stack:
        root = stack.enter_context(tempfile.TemporaryDirectory(prefix="memory-flow-"))
        db = stack.enter_context(isolated_chroma())
        settings = settings_for_run(Path(root), True).model_copy(
            update={
                "chat_timeout": Settings.model_fields["chat_timeout"].default,
                "redis_url": url,
                "enable_profiles": False,
                "memory_retrieval": "temporal",
                "evidence_policy": "verified",
                "retrieval_routing": "auto",
            }
        )
        provider = FlowClient(api_key=settings.api_key, base_url=settings.base_url)
        stack.push_async_callback(provider.close)
        app = create_app(settings, client=provider, chroma_client=db)
        await stack.enter_async_context(app.router.lifespan_context(app))
        http = await stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
            )
        )
        runtime = app.state.runtime
        mem = runtime.memory
        limit_embedding_threads(runtime.kb)
        configure_encoder(mem._episodic)
        require(mem._redis is not None and await mem._redis.ping(), "Expected Redis")
        rows = []
        # Only the fixed synthetic workload is run here. Keep the text out of the archive.
        local_review = []

        async def post(who, cid, message, **extra):
            provider.history = ""
            return await http.post(
                "/chat",
                headers={"Authorization": "Bearer " + settings.users[who]},
                json={"message": message, "conv_id": cid, **extra},
            )

        def ok(response):
            if response.status_code != 200:
                return False
            body = response.json()
            return body["mode"] == "live" and not (
                body["escalated"] or body["degraded"] or body.get("ticket_id")
            )

        # User fact and compaction-triggering turn go through authenticated /chat.
        # Import six uninformative exchanges between them via the normal write method.
        for i, value in enumerate(VALUES):
            cid = f"notes-{i}"
            before = provider.summaries
            field = "常用笔记主题颜色" if i < 2 else "书签图案"
            fact = f"我的{field}是{value}。"
            initial = await post("owner", cid, fact)
            clean = ok(initial)
            for _ in range(6):
                degraded = await mem.add_turn("owner", cid, "好的。", "收到。")
                clean &= not degraded
            messages_before = await mem._redis.llen(mem._wm_key("owner", cid))
            last = await post("owner", cid, "谢谢，今天先聊到这。")
            ctx = await mem.get_context("owner", cid)
            stored = await mem._redis.get(mem._wm_key("owner", cid) + ":summary")
            records = await asyncio.to_thread(
                mem._episodic.get, where={"user_id": "owner"}, include=["documents", "metadatas"]
            )
            entries = [
                (text, info)
                for text, info in zip(records["documents"], records["metadatas"], strict=True)
                if info.get("conv_id") == cid
            ]
            summary, meta = entries[0] if entries else ("", {})
            local_review.append({"summary": ctx.summary})
            rows.append(
                dict(
                    stage=f"archive-{i}",
                    turns=messages_before // 2 + int(ok(last)),
                    before=messages_before,
                    recent=len(ctx.recent_messages),
                    summary_calls=provider.summaries - before,
                    summary_contains_value=value in ctx.summary,
                    archive_matches=len(entries) == 1 and summary == ctx.summary,
                    redis_matches=stored == ctx.summary,
                    dated=bool(meta.get("window_day") and meta.get("window_us")),
                    summary_sha256=sha(ctx.summary),
                    ok=clean and ok(last) and not ctx.degraded,
                )
            )
            print("archive", i, rows[-1], flush=True)
        for stage, who, question, expected in CHECKS:
            cid = "new-notes" if stage != "independent" else "new-bookmark"
            ctx = await mem.get_context(who, cid, question)
            resp = await post(who, cid, question)
            body = resp.json() if resp.status_code == 200 else {}
            answer = body.get("response", "")
            local_review.append({"history": provider.history, "answer": answer})
            rows.append(
                dict(
                    stage=stage,
                    correct=normalize(answer) == expected,
                    fresh=not ctx.recent_messages and not ctx.summary,
                    isolated=(
                        expected in provider.history
                        if who == "owner"
                        else not ctx.relevant_history
                        and not provider.history
                        and not any(v in answer for v in VALUES)
                    ),
                    response_sha256=sha(answer),
                    trace=body.get("trace", []),
                    ok=ok(resp) and not body.get("sources") and not body.get("knowledge_used"),
                )
            )
            print("recall", stage, rows[-1], flush=True)
        before = provider.requests
        forbidden = await post("other", "wrong-owner", ASK, user_id="owner")
        require(provider.requests == before, "Spoofed identity reached the provider")
        require(code == experiment_digest(), "Build changed during smoke")
        with (folder / "private.json").open("x", encoding="utf8") as handle:
            json.dump(local_review, handle, ensure_ascii=False)
        return {
            "code": code,
            "driver": sha(Path(__file__).read_text(encoding="utf8")),
            "model": settings.model,
            "observed": sorted(provider.response_models),
            "timeout_s": settings.chat_timeout,
            "redis": "docker",
            "usage": dict(usage(provider)),
            "writes": operational_counts(runtime)["writes"],
            "denied": forbidden.status_code,
            "rows": rows,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--live", action="store_true", required=True)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", args.run):
        parser.error("Choose a simple run name")
    target = ROOT / "logs" / args.run
    output = target / "flow.json"
    if output.exists() or (target / "private.json").exists():
        parser.error("Choose a new run name")
    with disposable_redis() as url:
        data = asyncio.run(measure(url, target))
    save(output, data)
    print(json.dumps(verify(data)))


if __name__ == "__main__":
    main()
