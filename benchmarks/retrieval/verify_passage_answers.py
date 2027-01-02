"""Check whether the real verified reader cites a relevant FiQA document.

The preparation phase saves only chunk identifiers, scores and input digests.
The billable phase rebuilds article text from the pinned public corpus. No relevance
labels are sent to the reader. Offline verification needs neither models nor data.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.live_intent_benchmark import COUNTERS, now, save, snapshot
from benchmarks.retrieval import retrieval_quality as quality
from benchmarks.retrieval.retrieval_corpus import read_corpus
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.agents.models import Request
from echomind.agents.specialists import GeneralAgent
from echomind.intent.models import IntentCategory
from echomind.providers.openai_responses import OpenAIResponsesClient
from echomind.retrieval.encoders.e5 import E5Encoder
from echomind.retrieval.encoders.reranker import BgeReranker
from echomind.retrieval.knowledge_base import KnowledgeBase
from echomind.retrieval.passages.layout import split_passage
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager

ARCHIVE = quality.ARCHIVE / "passage_live.json"
ARMS = ("before", "after")
EVENTS = ("evidence_supported", "evidence_insufficient", "evidence_invalid", "request_failed")
SIZE = 100
K = 3
SAMPLE_HASH = "5f7ac0615355dd6f8108157d074c1f58fc32f88e972f154c86ae35d9885f42d6"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sample():
    """Select solely by question ID, independently of relevance, ranking and answer."""
    rows = quality.reference("fiqa")["rows"]
    keys = sorted(
        rows, key=lambda r: hashlib.sha256(("fiqa-grounding-v1:" + r[0]).encode()).digest()
    )
    selected = [(qid, gold) for qid, gold, _ in keys[:SIZE]]
    require(digest(selected) == SAMPLE_HASH, "Changed FiQA holdout")
    return selected


def revision():
    return {
        "service": experiment_digest(),
        "runner": file_hash(Path(__file__)),
        "search": quality.sources("fiqa"),
    }


def questions():
    cases = quality.base.questions("fiqa")
    require(
        quality.base.digest(cases) == quality.reference("fiqa")["digest"], "Changed public split"
    )
    return {qid: question for qid, question, _ in cases}


def validate_inputs(data, check_code=False):
    require(data["sample"] == digest(sample()) and len(data["pairs"]) == SIZE, "Incorrect sample")
    if check_code:
        require(data["code"] == revision(), "Changed reader or retrieval code")
    for i, ((qid, _), pair) in enumerate(zip(sample(), data["pairs"], strict=True)):
        require(pair["id"] == qid and pair["first"] == ARMS[i % 2], "Invalid pair order")
        require(set(pair["hits"]) == set(ARMS), "Missing retrieval arm")
        for hits in pair["hits"].values():
            require(
                len(hits) == K and len({key for key, _ in hits}) == K, "Missing or duplicate hit"
            )
            for key, score in hits:
                require(
                    re.fullmatch(r"[0-9]+:[0-9]+", key)
                    and type(score) in (int, float)
                    and math.isfinite(score)
                    and 0 <= score <= 1,
                    "Invalid public chunk",
                )
        require(re.fullmatch("[0-9a-f]{64}", pair["digest"]), "Invalid prompt input hash")
    require(digest(data["pairs"]) == data["inputs"], "Changed retrieval inputs")


def rebuild(data):
    """Never accept text from a checkpoint for a provider request."""
    queries = questions()
    needed = {
        k.split(":")[0] for p in data["pairs"] for hits in p["hits"].values() for k, _ in hits
    }
    docs = {str(r["_id"]): r for r in read_corpus("fiqa") if str(r["_id"]) in needed}
    require(docs.keys() == needed, "Unknown FiQA source")
    inputs = []
    for pair in data["pairs"]:
        question = queries[pair["id"]]
        both = {}
        for arm, split in zip(ARMS, (KnowledgeBase._chunk_text, split_passage), strict=True):
            items = []
            for key, score in pair["hits"][arm]:
                source, n = key.split(":")
                doc = docs[source]
                parts = split(doc["text"].strip())
                require(int(n) < len(parts), "Unknown chunk index")
                items.append(
                    dict(
                        id=key,
                        title=doc["title"].strip(),
                        content=parts[int(n)],
                        chunk=int(n),
                        score=score,
                    )
                )
            both[arm] = items
        require(pair["digest"] == digest([question, both]), "Reader input changed")
        inputs.append((question, both))
    return inputs


async def prepare(path, device):
    require(not path.exists(), "Prepare in a new local file")
    queries = questions()
    models = quality.MODELS
    encoder = E5Encoder(models / "multilingual-e5-large-instruct", device=device)
    model = BgeReranker(models / "bge-reranker-v2-m3", device=device)
    data = dict(code=revision(), sample=digest(sample()), pairs=[], device=device, prepared=now())
    with (
        quality.v2.open_index("fiqa", "passage", encoder) as original,
        quality.candidate(
            original, {"fusion": "passage", "layout": "window"}, encoder, model
        ) as candidate,
    ):
        original.reranker = model
        managers = {}
        for key, kb in zip(ARMS, (original, candidate), strict=True):
            await asyncio.to_thread(kb.search, "bank account fees", K)
            manager = ToolManager("")
            manager.register(knowledge_tool(kb))
            managers[key] = manager
        for i, (qid, _) in enumerate(sample()):
            question = queries[qid]
            both = {}
            for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                res = await managers[arm].search_with_rewrite(
                    "knowledge_search", question, K, allow_generation=False
                )
                require(
                    res.success and not res.error and res.reranked, "Unexpected retrieval fallback"
                )
                both[arm] = res.data
            hits = {arm: [[d["id"], d["score"]] for d in docs] for arm, docs in both.items()}
            data["pairs"].append(
                dict(id=qid, first=ARMS[i % 2], hits=hits, digest=digest([question, both]))
            )
            if (i + 1) % 20 == 0:
                print("retrieved", i + 1, flush=True)
    data["inputs"] = digest(data["pairs"])
    validate_inputs(data, True)
    rebuild(data)
    save(path, data)


async def read_pair(model, clients, index, item):
    question, docs = item
    answers = {}
    for arm in ARMS if index % 2 == 0 else ARMS[::-1]:
        request = Request(
            message=question,
            user_id="benchmark",
            conv_id=f"fiqa-{index}-{arm}",
            intent=IntentCategory.QUERY,
            knowledge=docs[arm],
            verify_evidence=True,
        )
        answer = await GeneralAgent(clients[arm], model).handle(request)
        event = request.trace[-1] if answer.success else "request_failed"
        answers[arm] = dict(event=event, citations=[doc["id"] for doc in request.visible_sources])
    return {"inputs": digest([question, docs]), "arms": answers}


def summarize(data, partial=False):
    """Credit a traceable citation to any judged relevant document, not answer correctness."""
    answers = data["answers"]
    n = len(answers)
    require(n <= SIZE and (partial or n == SIZE), "Incomplete answer pairs")
    require(set(data["usage"]) == set(ARMS), "Missing request counts")
    require(set(data["models"]) <= {data["model"]}, "Different reader model")
    scores = {arm: Counter(dict.fromkeys(EVENTS, 0)) for arm in ARMS}
    changes = Counter(corrected=0, regressed=0, both=0, neither=0)
    for (_, gold), pair, reply in zip(sample()[:n], data["pairs"][:n], answers, strict=True):
        require(pair["digest"] == reply["inputs"], "Answer for different input")
        obs = reply["arms"]
        require(set(obs) == set(ARMS), "Missing answer")
        outcome = []
        for arm in ARMS:
            hits = [k for k, _ in pair["hits"][arm]]
            seen = obs[arm]["citations"]
            event = obs[arm]["event"]
            require(
                event in EVENTS
                and isinstance(seen, list)
                and len(set(seen)) == len(seen)
                and set(seen).issubset(hits)
                and bool(seen) == (event == "evidence_supported"),
                "Invalid citation provenance",
            )
            labels = set(gold)
            retrieved = {k.split(":")[0] for k in hits}
            cited = {k.split(":")[0] for k in seen}
            relevant = bool(labels & cited)
            outcome.append(relevant)
            stats = scores[arm]
            stats[event] += 1
            stats["relevant_in_three"] += bool(labels & retrieved)
            stats["cites_relevant"] += relevant
            stats["cites_unjudged_only"] += bool(cited) and not relevant
        if outcome[0] == outcome[1]:
            changes["both" if outcome[0] else "neither"] += 1
        else:
            changes["corrected" if outcome[1] else "regressed"] += 1
    for arm in ARMS:
        u = data["usage"][arm]
        require(
            set(u) == set(COUNTERS)
            and all(type(v) is int and v >= 0 for v in u.values())
            and u["requests"] == n
            and n - scores[arm]["request_failed"] <= u["completed"] <= n
            and u["reported_requests"] <= u["completed"],
            "Inconsistent usage",
        )
    return dict(
        pairs=n,
        **{a: dict(s) for a, s in scores.items()},
        changes=dict(changes),
        p=quality.v2.exact_mcnemar(changes["corrected"], changes["regressed"]),
    )


async def live(data, path, batch):
    config = settings_for_run(quality.ROOT / "logs", True)
    endpoint = hashlib.sha256(config.base_url.rstrip("/").encode()).hexdigest()
    if "answers" not in data:
        data.update(
            started=now(),
            answers=[],
            models=[],
            model=config.model,
            endpoint=endpoint,
            usage={arm: dict.fromkeys(COUNTERS, 0) for arm in ARMS},
        )
    require(data["model"] == config.model and data["endpoint"] == endpoint, "Changed provider")
    summarize(data, partial=True)
    inputs = rebuild(data)
    clients = {
        arm: OpenAIResponsesClient(api_key=config.api_key, base_url=config.base_url) for arm in ARMS
    }
    try:
        for start in range(len(data["answers"]), SIZE, batch):
            require(data["code"] == revision(), "Reader changed during measurement")
            previous = {a: snapshot(c) for a, c in clients.items()}
            rows = await asyncio.gather(
                *(
                    read_pair(config.model, clients, i, inputs[i])
                    for i in range(start, min(start + batch, SIZE))
                )
            )
            data["answers"].extend(rows)
            for arm, c in clients.items():
                current = snapshot(c)
                for k in COUNTERS:
                    data["usage"][arm][k] += current[k] - previous[arm][k]
                data["models"] = sorted(set(data["models"]) | c.response_models)
            data["updated"] = now()
            save(path, data)
            result = summarize(data, partial=True)
            print(
                "pairs",
                result["pairs"],
                {k: v["completed"] for k, v in data["usage"].items()},
                flush=True,
            )
            if all(r["arms"][a]["event"] == "request_failed" for r in rows for a in ARMS):
                raise RuntimeError("Provider unavailable. Failed observations retained.")
    finally:
        for client in clients.values():
            await client.close()
    data["summary"] = summarize(data)
    save(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group()
    run.add_argument("--prepare", action="store_true", help="Search both indexes, no generation")
    run.add_argument(
        "--live", action="store_true", help="Up to 200 billable public reading requests"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--check-code", action="store_true")
    parser.add_argument("--check-splits", action="store_true")
    parser.add_argument("--report", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.prepare or args.live:
        require(
            (quality.ROOT / "docs").resolve() not in args.report.resolve().parents,
            "Use a local run file",
        )
    if args.prepare:
        asyncio.run(prepare(args.report, args.device))
        return
    data = json.loads(args.report.read_bytes())
    validate_inputs(data, args.check_code or args.live)
    if args.live:
        asyncio.run(live(data, args.report, args.batch))
    elif args.check_splits:
        rebuild(data)
    summary = summarize(data)
    require(summary == data["summary"], "Changed reader metrics")
    print(summary, data["usage"])


if __name__ == "__main__":
    main()
