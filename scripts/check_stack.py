"""Exercise persistence and Redis recovery in a disposable local Compose project."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import httpx

ROOT = Path(__file__).resolve().parents[1]


def check(ok, description):
    if not ok:
        raise RuntimeError(description)


def wait_until(poll, description, timeout=45):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if poll():
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.4)
    raise RuntimeError(description)


def run(project):
    def compose(*args):
        return subprocess.run(
            ["docker", "compose", "--env-file", ".env.example", "-p", project, *args],
            check=True,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            timeout=90,
        ).stdout.strip()

    def endpoint(service, port):
        address = compose("port", service, str(port))
        check(address.startswith("127.0.0.1:"), "只允许本机回环端口")
        return "http://" + address

    user = "recovery-" + uuid4().hex
    conv = uuid4().hex
    key = "demo:wm:" + hashlib.sha256(json.dumps([user, conv]).encode()).hexdigest()
    questions = ["申请退款", "退款要多久", "那多久能到账？"] + [
        f"退款查询第{i}轮" for i in range(4, 9)
    ]
    with httpx.Client(base_url=endpoint("echomind", 8000), trust_env=False, timeout=12) as api:

        def ready():
            return api.get("/ready").status_code == 200

        def chat(message, session=conv):
            return (
                api.post("/chat", json={"message": message, "user_id": user, "conv_id": session})
                .raise_for_status()
                .json()
            )

        status = api.get("/ready").raise_for_status().json()
        check(
            status["mode"] == "demo"
            and status["redis"] == "connected"
            and status["chroma"] == "server",
            "需要独立 Compose 演示环境",
        )
        topic = "test" + uuid4().hex
        doc = {"title": topic, "content": topic + " 以下为临时演示资料"}
        api.post("/knowledge/add", json={"documents": [doc]}).raise_for_status()
        ticket_id = chat("请转人工", user)["ticket_id"]
        check(ticket_id, "未创建工单")
        check(not chat(questions[0])["degraded"], "初始状态异常")
        compose("restart", "echomind")
        # Docker can allocate a different host port on restart when published with :0:.
        restarted = endpoint("echomind", 8000)
        if api.base_url.port != httpx.URL(restarted).port:
            print("应用重启后宿主机映射端口变化，已按 Compose 返回值重新连接", flush=True)
        api.base_url = restarted
        wait_until(ready, "应用重启后未就绪")
        check(
            api.get("/tickets/" + ticket_id).raise_for_status().json()["status"] == "open",
            "重启后无法读取工单",
        )
        hits = api.post("/search", params={"query": topic}).raise_for_status().json()["results"]
        check(hits and hits[0]["title"] == topic, "重启后无法检索已导入的文档")
        print("应用重启后工单和知识索引可用")
        try:
            compose("stop", "redis")
            check(
                api.get("/health").status_code == 200 and api.get("/ready").status_code == 503,
                "存活与就绪探针没有区分",
            )
            check(chat(questions[1])["degraded"], "未标记 Redis 降级")
            print("Redis 停止后 health=200 ready=503 chat.degraded=true")
        finally:
            compose("start", "redis")
        wait_until(ready, "Redis 恢复后未就绪")
        follow = chat(questions[2])
        check(not follow["degraded"] and follow["intent"] == "billing", "断连期间的上下文未恢复")

        def redis(*args):
            return compose(
                "exec",
                "-T",
                "redis",
                "sh",
                "-c",
                'test -n "$REDISCLI_AUTH" || unset REDISCLI_AUTH; exec redis-cli --raw "$@"',
                "check",
                *args,
            )

        def working():
            return [json.loads(s) for s in reversed(redis("LRANGE", key, "0", "-1").splitlines())]

        rows = working()
        check(
            [row["content"] for row in rows[::2]] == questions[:3], "旧数据丢失，或待写入消息重复"
        )
        for question in questions[3:]:
            check(not chat(question)["degraded"], "压缩前写入异常")
        rows = working()
        check([row["content"] for row in rows[::2]] == questions[-3:], "压缩后顺序错误")
        check([row["role"] for row in rows] == ["user", "assistant"] * 3, "角色顺序错误")
        check(
            0 < int(redis("TTL", key)) <= 86400 and int(redis("TTL", key + ":summary")) > 0,
            "过期策略缺失",
        )
        check(redis("STRLEN", key + ":summary") != "0", "未生成摘要")
        print("恢复后完整保留前三轮，八轮后保留最近六条消息与摘要，TTL 生效")
        try:
            compose("stop", "chromadb")
            check(not ready(), "Chroma 中断后仍报告就绪")
            same = chat("紧急，请转人工", user)
            check(same["ticket_id"] == ticket_id, "存储故障时重复建单")
            lookup = chat("查询紧急工单 " + ticket_id, user)
            check("open" in lookup["response"] and not lookup["escalated"], "存储故障影响工单查询")
            check(chat("检测云端配送服务" + uuid4().hex)["degraded"], "检索不可用时未标记降级")
            print("Chroma 停止后检索降级，人工工单创建和查询可用")
        finally:
            compose("start", "chromadb")
        wait_until(ready, "Chroma 恢复后未就绪")
        for version, state in enumerate(["in_progress", "resolved"], 1):
            api.patch(
                "/tickets/" + ticket_id, json={"version": version, "status": state}
            ).raise_for_status()
        metrics = endpoint("prometheus", 9090)

        def observed():
            rows = (
                api.get(
                    metrics + "/api/v1/query",
                    params={
                        "query": 'echomind_chat_requests_total{job="echomind-app",status="degraded"}'
                    },
                )
                .raise_for_status()
                .json()["data"]["result"]
            )
            return bool(rows) and float(rows[0]["value"][1]) >= 1

        wait_until(observed, "Prometheus 未采集到降级请求")
        print("Prometheus 已采集降级请求")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", required=True, choices=["echomindci", "echomindreview", "echomindtest"]
    )
    parser.add_argument(
        "--exercise-recovery",
        required=True,
        action="store_true",
        help="同意在指定测试栈重启应用并分别短暂停止 Redis 与 Chroma",
    )
    run(parser.parse_args().project)
