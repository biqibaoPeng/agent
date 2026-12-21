"""Run a synthetic customer journey against the local demo instance."""

import argparse
import asyncio
import json
import math
import statistics
import time
from pathlib import Path
from uuid import uuid4

import httpx


def check(condition, description):
    if not condition:
        raise RuntimeError(description)


async def run(port, requests, concurrency):
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=50
    ) as api:

        async def get(path):
            resp = await api.get(path)
            resp.raise_for_status()
            return resp.json()

        check((await get("/health"))["mode"] == "demo", "仅允许本地 demo 模式")
        print("就绪", await get("/ready"))
        user = "demo-" + uuid4().hex

        async def chat(question, conv=None):
            resp = await api.post(
                "/chat", json={"message": question, "user_id": user, "conv_id": conv}
            )
            resp.raise_for_status()
            result = resp.json()
            check(not result["degraded"], "对话发生降级")
            check(result["request_id"] == resp.headers["X-Request-ID"], "追踪编号不一致")
            return result

        conv = uuid4().hex
        for text, expected in [
            ("想要申请退款", "审核"),
            ("那多久能到账？", "5-7"),
            ("登录报错 401，还重复扣款", "交易凭证"),
        ]:
            answer = await chat(text, conv)
            check(expected in answer["response"], f"回复缺少 {expected}")
            print(
                text,
                answer["agents"],
                [s["title"] for s in answer["sources"]],
                answer["response"][:80],
            )
        check(answer["agents"] == ["technical", "billing"], "复合问题路由不符")
        tickets = await asyncio.gather(*(chat("转人工，登录报错还扣款", conv) for _ in range(3)))
        ticket_id = tickets[0]["ticket_id"]
        check(ticket_id and all(item["ticket_id"] == ticket_id for item in tickets), "重复创建工单")
        path = f"/tickets/{ticket_id}"
        for version, state in [(1, "in_progress"), (2, "resolved")]:
            changed = await api.patch(path, json={"version": version, "status": state})
            changed.raise_for_status()
            if version == 1:
                duplicate = await api.patch(path, json={"version": 1, "status": "in_progress"})
                check(duplicate.status_code == 409, "过期版本未被拒绝")
        ticket = await get(path)
        check(
            [e["status"] for e in ticket["events"]] == ["open", "in_progress", "resolved"],
            "工单记录不完整",
        )
        print("工单", ticket_id, "open → in_progress → resolved")
        lookup = await chat("查询工单 " + ticket_id, conv)
        check("resolved" in lookup["response"] and not lookup["escalated"], "工具查询失败")
        check(lookup["ticket_id"] is None and "ticket_status" in lookup["trace"], "查单产生写入")
        print("同一会话查询", lookup["response"], lookup["trace"])

        report = (await api.post("/eval/run")).raise_for_status().json()
        print("离线评测", report["passed"], "/", report["total"], report["avg_scores"])
        check(report["pass_rate"] == 1 and not report["regressions"], "评测未通过")

        mixed = await chat("物流还没到，退款可以吗")
        check(mixed["agents"] == ["billing", "general"], "物流和退款未分工")
        check("查件" in mixed["response"] and "审核" in mixed["response"], "遗漏查件或退款信息")
        check(not mixed["ticket_id"], "普通物流咨询意外建单")
        dataset = Path(__file__).resolve().parents[1] / "evaluation" / "datasets" / "shipping.json"
        cases = json.loads(dataset.read_text(encoding="utf-8"))
        shipping = (await api.post("/eval/run", json=cases)).raise_for_status().json()
        print("物流评测", shipping["passed"], "/", shipping["total"], mixed["agents"])
        check(
            shipping["pass_rate"] == 1 and shipping["avg_scores"]["intent_accuracy"] == 1,
            "物流评测未通过",
        )
        if requests:
            semaphore = asyncio.Semaphore(concurrency)
            samples = ["退款申请流程", "标准配送要多久", "积分如何抵扣", "应用登录报错 401"]

            for example in samples:
                await chat(example)

            async def measure(i):
                async with semaphore:
                    started = time.perf_counter()
                    result = await chat(samples[i % len(samples)])
                    check(result["knowledge_used"], "压测知识库为空")
                    return 1000 * (time.perf_counter() - started)

            start = time.perf_counter()
            timings = sorted(await asyncio.gather(*(measure(i) for i in range(requests))))
            rate = requests / (time.perf_counter() - start)
            print(
                f"本机 demo 热缓存，{requests} 请求，并发 {concurrency}，"
                f"中位 {statistics.median(timings):.1f} ms，"
                f"P95 {timings[math.ceil(.95*requests)-1]:.1f} ms，{rate:.1f} req/s"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    if not (0 <= args.requests <= 500 and 1 <= args.concurrency <= 16):
        parser.error("requests 取 0 至 500，concurrency 取 1 至 16")
    asyncio.run(run(args.port, args.requests, args.concurrency))
