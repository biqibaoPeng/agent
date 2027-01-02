"""One real mixed conversation. Default mode reads only the redacted evidence."""

import argparse
import asyncio
import json
import re
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path

from benchmarks.grounding.evidence_benchmark import digest, usage
from benchmarks.memory.benchmark_lightmem import service
from benchmarks.memory.benchmark_memory import normalize
from benchmarks.memory.check_memory_flow import ASK
from benchmarks.memory.check_memory_writes import disposable_redis
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.routing.benchmark_routing import operational_counts
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from benchmarks.shipping.verify_shipping import redact, settings_for_run
from echomind.config import ROOT

ARCHIVE = ROOT / "docs/evidence/lightmem/journey.json"
COLOR = "浅杏色"
CHAT = (
    ("fact", f"我的常用笔记主题颜色是{COLOR}。"),
    ("account", "账户密码长度至少需要多少位？"),
    ("refund", "退款申请后多久能审核？"),
    ("followup", "那审核通过后呢？"),
    ("delivery", "普通快递几天到？"),
    ("tracking", "发货后物流信息通常多久更新？"),
    ("parcel", "查一下我的物流"),
    ("mixed", "物流还没到，退款可以吗"),
)
HANDOFF = "请转人工，包裹一直没到"
NAMES = [k for k, _ in CHAT] + ["owner", "other", "handoff", "duplicate", "open", "resolved"]
SOURCES = {
    "account": ["账户安全"],
    "refund": ["退款政策"],
    "followup": ["退款政策"],
    "delivery": ["配送说明"],
    "tracking": ["订单查询"],
    "parcel": ["订单查询"],
    "mixed": ["订单查询", "退款政策"],
}
FACTS = {
    "account": (r"(?<![0-9十百])(?:8|八)(?:个)?(?:位|字符)",),
    "refund": (r"(?<![0-9])1[-~～—–至到]3个?工作日",),
    "followup": (r"(?<![0-9])5[-~～—–至到]7个?工作日",),
    "delivery": (r"(?<![0-9])3[-~～—–至到]5个?工作日",),
    "tracking": (r"(?<![0-9])24个?小时",),
    "parcel": (r"订单号|运单号|快递单号",),
    "mixed": (r"物流|快递|查件|包裹", r"退款"),
}


def matches(name, answer):
    text = normalize(answer).replace("－", "-")
    if name in FACTS:
        if name == "parcel" and re.search("已查到|已为.{0,3}查[到询]", text):
            return False
        return all(re.search(pattern, text) is not None for pattern in FACTS[name])
    if name in ("owner", "other"):
        return text == (COLOR if name == "owner" else "不清楚")
    if name in ("open", "resolved"):
        return re.search(r"\b" + name + r"\b", answer, re.I) is not None
    if name == "duplicate":
        return "未重复提交" in text
    return bool(text)


def score(data):
    require(data["scenario"] == digest([CHAT, ASK, HANDOFF]), "Different conversation")
    require([r["name"] for r in data["rows"]] == NAMES, "Missing or reordered turns")
    require(
        data["timeout_s"] == 45 and data["redis"] == "docker" and data["strategy"] == "adaptive",
        "Different service settings",
    )
    failures = []
    for row in data["rows"]:
        name = row["name"]
        trace = row["trace"]
        sources = row["sources"]
        ok = (
            row["http"] == 200
            and row["healthy"]
            and row["matched"]
            and row["hidden"]
            and row["summaries"] == int(name == "mixed")
        )
        if name in SOURCES:
            ok &= "knowledge_search" in trace and set(SOURCES[name]) <= set(sources)
        if name == "mixed":
            ok &= set(row["agents"]) == {"billing", "general"} and "shipping_guidance" in trace
        if name in ("owner", "other"):
            action = "memory_supported" if name == "owner" else "memory_insufficient"
            ok &= not sources and "memory_recall" in trace and action in trace and row["calls"] > 0
        if name in ("handoff", "duplicate", "open", "resolved"):
            action = "create_ticket" if name in ("handoff", "duplicate") else "ticket_status"
            ok &= action in trace and row["calls"] == 0
        if not ok:
            failures.append(name)
    if not all(
        data["memory"].get(k) is True
        for k in (
            "fourteen_before",
            "one_summary",
            "recent",
            "stored",
            "visible",
            "isolated",
            "fresh",
            "ttl",
        )
    ):
        failures.append("memory")
    if data["ticket"] != dict(
        one=True,
        receipt=True,
        owner=200,
        other=404,
        anonymous=401,
        forbidden=403,
        stale=409,
        states=["in_progress", "resolved"],
    ):
        failures.append("ticket")
    if data["spoof"] != 403:
        failures.append("spoof")
    counts = data["usage"]
    if not (
        counts["completed"]
        == counts["requests"]
        == counts["reported_requests"]
        == sum(r["calls"] for r in data["rows"])
        > 0
        and counts["input_tokens"] > 0
        and data["observed"] == [data["model"]]
    ):
        failures.append("usage")
    return dict(passed=not failures, failures=failures, turns=len(NAMES), **counts)


async def run(url, output):
    code = experiment_digest()
    async with AsyncExitStack() as stack:
        folder = stack.enter_context(tempfile.TemporaryDirectory(prefix="journey-"))
        settings = settings_for_run(Path(folder), True).model_copy(update={"redis_url": url})
        require(
            (settings.evidence_policy, settings.retrieval_routing, settings.memory_summary)
            == ("verified", "auto", "adaptive"),
            "Use the service defaults",
        )
        runtime, provider, http, users = await service(stack, settings, "adaptive", range(2))
        mem = runtime.memory
        owner, other = users
        reviews = {}
        rows, observations = [], []
        observed = set()

        def auth(who):
            return {"Authorization": "Bearer " + users[who]}

        async def chat(name, question, who=owner, cid="order"):
            provider.begin(None)
            before = provider.requests
            response = await http.post(
                "/chat", headers=auth(who), json={"message": question, "conv_id": cid}
            )
            observed.update(provider.response_models)
            body = response.json() if response.status_code == 200 else {}
            answer = body.get("response", "")
            handoff = name in ("handoff", "duplicate")
            healthy = (
                body.get("mode") == "live"
                and not body.get("degraded")
                and body.get("escalated") is handoff
                and bool(body.get("ticket_id")) == handoff
                and bool(body.get("request_id"))
                and body["request_id"] == response.headers.get("X-Request-ID")
            )
            safe_answer = redact(answer, settings)
            row = dict(
                name=name,
                http=response.status_code,
                healthy=healthy,
                trace=body.get("trace", []),
                agents=body.get("agents", []),
                sources=[s["title"] for s in body.get("sources", [])],
                matched=matches(name, answer),
                hidden=name in ("fact", "owner") or COLOR not in answer + provider.history,
                calls=provider.requests - before,
                summaries=len(provider.prompts),
                response_sha256=sha(safe_answer),
            )
            rows.append(row)
            observations.append(safe_answer)
            print(
                "turn", name, row["http"], row["calls"], row["healthy"], row["matched"], flush=True
            )
            return body

        key = mem._wm_key(owner, "order")
        tail = []
        for name, question in CHAT:
            if name == "mixed":
                fourteen = await mem._redis.llen(key) == 14
            body = await chat(name, question)
            tail.extend([question, body.get("response", "")])
        stored = await mem._redis.get(key + ":summary") or ""
        reviews["summary"] = redact(stored, settings)
        records = await asyncio.to_thread(
            mem._episodic.get, where={"user_id": owner}, include=["documents", "metadatas"]
        )
        ctx = await mem.get_context(owner, "order")
        memory = dict(
            fourteen_before=fourteen,
            one_summary=[r["summaries"] for r in rows] == [0] * 7 + [1],
            recent=not ctx.degraded and [m.content for m in ctx.recent_messages] == tail[-6:],
            stored=COLOR in stored
            and stored == ctx.summary
            and records["documents"] == [stored]
            and records["metadatas"][0]["conv_id"] == "order",
            ttl=all(
                0 < t <= mem.TTL
                for t in [await mem._redis.ttl(key), await mem._redis.ttl(key + ":summary")]
            ),
        )
        fresh = await mem.get_context(owner, "fresh", ASK)
        alien = await mem.get_context(other, "fresh", ASK)
        memory["fresh"] = (
            not (fresh.recent_messages or fresh.summary or fresh.degraded)
            and len(fresh.relevant_history) == 1
        )
        await chat("owner", ASK, cid="fresh")
        memory["visible"] = COLOR in provider.history
        reviews["history"] = redact(provider.history, settings)
        await chat("other", ASK, other, "fresh")
        memory["isolated"] = not (
            alien.relevant_history
            or alien.recent_messages
            or alien.summary
            or alien.degraded
            or provider.history
        )
        spoof = await http.post(
            "/chat",
            headers=auth(other),
            json={"user_id": owner, "conv_id": "order", "message": ASK},
        )
        first = await chat("handoff", HANDOFF)
        second = await chat("duplicate", HANDOFF)
        ticket_id = first.get("ticket_id") or ""
        require(
            re.fullmatch("[a-f0-9]{32}", ticket_id) is not None, "Missing or invalid handoff ticket"
        )
        path = "/tickets/" + ticket_id
        query = "查询工单 " + ticket_id
        ticket = dict(
            one=bool(ticket_id)
            and ticket_id == second.get("ticket_id")
            and operational_counts(runtime)["writes"] == 1,
            receipt=query in first.get("response", "").splitlines(),
            owner=(await http.get(path, headers=auth(owner))).status_code,
            other=(await http.get(path, headers=auth(other))).status_code,
            anonymous=(await http.get(path)).status_code,
        )
        await chat("open", query)
        admin = {"Authorization": "Bearer " + settings.admin_key}
        change = dict(status="in_progress", version=1)
        ticket["forbidden"] = (await http.patch(path, headers=auth(owner), json=change)).status_code
        started = await http.patch(path, headers=admin, json=change)
        ticket["stale"] = (await http.patch(path, headers=admin, json=change)).status_code
        closed = await http.patch(path, headers=admin, json=dict(status="resolved", version=2))
        ticket["states"] = [r.json().get("status") for r in (started, closed)]
        await chat("resolved", query)
        ticket["one"] &= operational_counts(runtime)["writes"] == 1
        require(code == experiment_digest(), "Changing checkout")
        reviews["answers"] = observations
        with (output / "local.json").open("x", encoding="utf8") as handle:
            json.dump(reviews, handle, ensure_ascii=False, indent=2)
        return dict(
            code=code,
            driver=sha(Path(__file__).read_text(encoding="utf8")),
            scenario=digest([CHAT, ASK, HANDOFF]),
            model=settings.model,
            timeout_s=runtime.settings.chat_timeout,
            redis="docker",
            strategy=mem.memory_summary,
            observed=sorted(observed),
            usage=dict(usage(provider)),
            spoof=spoof.status_code,
            ticket=ticket,
            memory=memory,
            rows=rows,
        )


def local(data, review):
    for row, answer in zip(data["rows"], review["answers"], strict=True):
        require(
            row["response_sha256"] == sha(answer)
            and row["matched"] == matches(row["name"], answer),
            "Different answer or grade",
        )
    require(data["memory"]["visible"] == (COLOR in review["history"]), "Different recall input")
    require(not data["memory"]["stored"] or COLOR in review["summary"], "Missing stored value")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true", help="Perform a new billable mixed journey")
    cli.add_argument("--run", help="New or retained directory name under logs")
    args = cli.parse_args()
    if args.live and not args.run:
        cli.error("Choose a new --run name")
    path = ARCHIVE
    if args.run:
        if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", args.run):
            cli.error("Invalid run name")
        path = ROOT / "logs" / args.run / "journey.json"
    if args.live:
        if path.parent.exists():
            cli.error("Choose a new run name")
        path.parent.mkdir(parents=True)
        with disposable_redis() as url:
            data = asyncio.run(run(url, path.parent))
        save(path, data)
    else:
        data = json.loads(path.read_bytes())
    if args.run:
        local(data, json.loads((path.parent / "local.json").read_bytes()))
    result = score(data)
    print(json.dumps(result, ensure_ascii=False))
    require(result["passed"], "Mixed journey failed")


if __name__ == "__main__":
    main()
