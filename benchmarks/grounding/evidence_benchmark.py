"""Pair independent Live answers on identical inputs. No local model fallback.

The public arm fixes the passage. The two Chinese arms call /chat via ASGI and share
only byte-identical non-answer requests within each pair. Temporary raw replies stay
in ignored logs for manual review. The published report never includes reply text.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import secrets
import string
import tempfile
import time
from collections import Counter
from contextlib import AsyncExitStack
from hashlib import sha256
from pathlib import Path

import httpx

from api.factory import create_app
from benchmarks.grounding.abstention_reference import LOCAL, REVISION, reference
from benchmarks.shipping.tau_shipping_benchmark import (
    MeasuredClient,
    experiment_digest,
    isolated_chroma,
    settings_for_trial,
)
from echomind.agents.models import Request
from echomind.agents.specialists import GeneralAgent
from echomind.config import ROOT
from echomind.intent.models import IntentCategory

ARMS = ("legacy", "verified")
FILES = {
    "faq": ROOT / "fixtures/evidence_faq.json",
    "boundary": ROOT / "fixtures/retrieval_boundary.json",
    "public": LOCAL,
}
DIGESTS = {
    "faq": "39dd035e742d0265e884dcb82db565cd8eabde2326e841f9f232c59ce839f0f3",
    "boundary": "ef6b0876223158cbd31aa68737385f1abf6e6e6ec9087b7f1af00db8b2ab07b1",
    "public": "f1ccda934bc70caeb364f7fae890d7f8c822a6be7dc381834ed8347fddc7ec74",
}
# Text-only proxy, separate from whether a source was attached. Read ambiguous cases manually.
DECLINE = re.compile(
    r"(?:资料|规则|规定|说明|信息|政策|知识库|依据|文档|内容|数据|条款).{0,15}"
    r"(?:不足|缺少|不够|没有|并未|未|没|无从|无法|不能|不含|不包含|不明确)"
    r"|(?:没有|未|没|不曾|缺乏|缺少|找不到|并无).{0,9}"
    r"(?:明确|说明|提到|提供|写明|规定|涉及|查到|找到|列出|具体|标明|依据|相关|公布|包含|涵盖|记载|显示|提及|覆盖|标注)"
    r"|(?:不|无法|难以|没法|无从|不能|无法为您|无法直接|无法准确).{0,5}"
    r"(?:确认|确定|核实|判断|知道|清楚|回答|给出|查到|得出|推断|保证)"
)


def digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_cases(suite):
    data = FILES[suite].read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != DIGESTS[suite]:
        raise ValueError("The frozen dataset changed")
    raw = json.loads(data)
    if suite == "public":
        return raw
    if suite == "boundary":
        raw = [
            (f"boundary-{i:02d}", r["query"], r.get("expected_title", ""), "")
            for i, r in enumerate(raw["answerable"] + raw["out_of_scope"])
        ]
    return [
        {"id": k, "question": q, "title": title, "pattern": pattern, "abstain": not title}
        for k, q, title, pattern in raw
    ]


def tokens(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def token_f1(prediction, target):
    a, b = tokens(prediction), tokens(target)
    if not a or not b:
        return float(a == b)
    return 2 * (Counter(a) & Counter(b)).total() / (len(a) + len(b))


def evaluate_answer(case, answer, sources, check):
    if check:
        abstained, correct = check(answer, case["abstain"])
        labels = case["answers"]
        f1 = max((token_f1(answer, ref) for ref in labels), default=0.0)
        exact = any(tokens(answer) == tokens(x) for x in labels)
        return {
            "abstained": abstained,
            "decision_correct": correct,
            "token_f1": 0.0 if abstained else f1,
            "exact": exact and not abstained,
        }
    normalized = re.sub(r"[\s_*]+", "", answer).lower()
    target = case["title"]
    return {
        "abstained": bool(DECLINE.search(normalized)),
        "fact": bool(case["pattern"] and re.search(case["pattern"], normalized)),
        "expected_source": bool(target and target in sources),
    }


def usage(client):
    return Counter(requests=client.requests, completed=client.completed, **client.usage)


class PairClient:
    """Memoize classifier, rewrite and ranking only. Every answer goes to the provider."""

    def __init__(self, client):
        self.client = client
        self.prefix = {}
        self.messages = self
        self.start_arm()

    def start_arm(self):
        self.before = usage(self.client)
        self.reused = Counter()
        self.prompts = []
        self.answer_ms = []

    async def create(self, **kwargs):
        if kwargs.get("system"):
            # Both answers see the same conversation and passages. Do not log their text.
            self.prompts.append(digest(kwargs["messages"]))
            start = time.perf_counter()
            try:
                return await self.client.messages.create(**kwargs)
            finally:
                self.answer_ms.append(round(1000 * (time.perf_counter() - start), 1))
        key = digest(kwargs)
        if key in self.prefix:
            reply, cost = self.prefix[key]
            self.reused.update(cost)
            return reply
        before = usage(self.client)
        reply = await self.client.messages.create(**kwargs)
        self.prefix[key] = (reply, usage(self.client) - before)
        return reply

    def stats(self):
        return {
            "real": dict(usage(self.client) - self.before),
            "reused": dict(self.reused),
            "prompt_sha": digest(sorted(self.prompts)),
            "answer_ms": self.answer_ms,
        }


async def public_answer(case, arm, provider, model):
    # Both arms get the same instruction and document. Labels never enter the request.
    query = (
        "Respond to the question using only information given in the context. "
        "Give the shortest exact answer span in English. If unanswerable, say I don't know.\n"
        + case["question"]
    )
    req = Request(
        query,
        "reader",
        "qa",
        intent=IntentCategory.QUERY,
        knowledge=[{"title": "Passage", "content": case["context"]}],
        verify_evidence=arm == "verified",
    )
    response = await GeneralAgent(provider, model).handle(req)
    return {
        "response": response.content,
        "sources": req.visible_sources,
        "trace": req.trace,
        "degraded": not response.success or req.provider_failed,
        "escalated": response.escalate,
        "intent": "query",
        "agents": ["general"],
    }


async def endpoints(stack, settings, cases, client):
    db = stack.enter_context(isolated_chroma())
    routes = {}
    for arm in ARMS:
        users = {f"{arm}-{i}": secrets.token_hex(24) for i in range(len(cases))}
        config = settings.model_copy(
            update={
                "data_dir": settings.data_dir / arm,
                "evidence_policy": arm,
                # Isolate the original evidence experiment from later routing changes.
                "retrieval_routing": "full",
                "users": users,
                "monitor_interval": 3600,
            }
        )
        app = create_app(config, client=client, chroma_client=db)
        await stack.enter_async_context(app.router.lifespan_context(app))
        http = await stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
            )
        )
        routes[arm] = http, users
    return routes


async def chat_answer(routes, arm, i, case):
    http, users = routes[arm]
    response = await http.post(
        "/chat",
        headers={"Authorization": "Bearer " + users[f"{arm}-{i}"]},
        json={"message": case["question"], "conv_id": "question"},
    )
    if response.status_code != 200:
        return {
            "response": "",
            "sources": [],
            "trace": [f"http_{response.status_code}"],
            "degraded": True,
            "escalated": False,
            "intent": "",
            "agents": [],
        }
    return response.json()


async def run(suite, folder):
    cases = load_cases(suite)
    folder.mkdir(exist_ok=True, parents=True)
    journal = folder / f"{suite}.jsonl"
    async with AsyncExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="evidence-live-"))
        settings = settings_for_trial(Path(tmp), live=True)
        real = MeasuredClient(api_key=settings.api_key, base_url=settings.base_url)
        stack.push_async_callback(real.close)
        client = PairClient(real)
        check = None
        if suite == "public":
            _, check = stack.enter_context(reference())
        else:
            routes = await endpoints(stack, settings, cases, client)
        header = {
            "suite": suite,
            "dataset": DIGESTS[suite],
            "model": settings.model,
            "code": experiment_digest(),
            "driver": sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "reference": REVISION if check else None,
        }
        signature = digest([header, settings.base_url])
        saved = {}
        if journal.exists():
            for line in journal.read_text(encoding="utf8").splitlines():
                row = json.loads(line)
                if row["signature"] != signature or row["id"] in saved:
                    raise ValueError("Journal version or duplicate mismatch")
                saved[row["id"]] = row
        for i, case in enumerate(cases):
            if case["id"] in saved:
                continue
            client.prefix.clear()
            item = {"signature": signature, "id": case["id"], "abstain": case["abstain"]}
            for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                client.start_arm()
                if check:
                    reply = await public_answer(case, arm, client, settings.model)
                else:
                    reply = await chat_answer(routes, arm, i, case)
                sources = [s["title"] for s in reply["sources"]]
                answer = re.sub(r"[0-9a-f]{32}", "<ticket>", reply["response"])
                marks = evaluate_answer(case, answer, sources, check)
                item[arm] = {
                    **marks,
                    **client.stats(),
                    **{k: reply[k] for k in ("trace", "degraded", "escalated", "intent", "agents")},
                    "sources": sources,
                    "local_review": answer,
                }
            saved[case["id"]] = item
            with journal.open("a", encoding="utf8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(suite, i + 1, "/", len(cases), real.completed, "/", real.requests, flush=True)
        if set(saved) != {r["id"] for r in cases}:
            raise ValueError("Mismatched journal")
        rows = []
        for case in cases:
            row = saved[case["id"]]
            row.pop("signature")
            for arm in ARMS:
                row[arm].pop("local_review")
            rows.append(row)
        report = header | {"rows": rows}
        payload = json.dumps(report, ensure_ascii=False, separators=(",", ":"))
        (folder / f"{suite}.json").write_text(payload + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=FILES)
    parser.add_argument("--run", required=True, help="New run name, or reuse it to resume")
    parser.add_argument(
        "--live", action="store_true", required=True, help="Billable provider calls"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.run):
        parser.error("Invalid run name")
    asyncio.run(run(args.suite, ROOT / "logs/abstention" / args.run))


if __name__ == "__main__":
    main()
