"""Run the actual top-three knowledge tool and verified reader on the frozen FiQA sample."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.live_intent_benchmark import COUNTERS, now, save, snapshot
from benchmarks.ranking import answer_quality as study
from benchmarks.retrieval import passage_index
from benchmarks.retrieval import verify_passage_answers as reader
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.providers.openai_responses import OpenAIResponsesClient
from echomind.retrieval.passages.ranking import EXCERPT, payload
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager

REPORT = study.ARCHIVE / "citations.json"
ARMS = reader.ARMS
K = reader.K


def revision():
    return dict(
        service=experiment_digest(),
        runner=file_hash(Path(__file__)),
        reader=file_hash(Path(reader.__file__)),
        sources=study.sources("fiqa"),
    )


def validate(data, *, check_code=False, partial=False):
    if check_code:
        require(data["code"] == revision(), "Changed reader or knowledge tool")
    count = len(data["pairs"])
    require(
        count == len(data["answers"]) == len(data["ranking"])
        and count <= reader.SIZE
        and (partial or count == reader.SIZE)
        and data["sample"] == reader.SAMPLE_HASH
        and data["inputs"] == reader.digest(data["pairs"]),
        "Incomplete tool/reader results",
    )
    if count == reader.SIZE:
        reader.validate_inputs(data)
    for i, ((qid, _), pair, mode) in enumerate(
        zip(reader.sample()[:count], data["pairs"], data["ranking"], strict=True)
    ):
        require(
            pair["id"] == qid
            and pair["first"] == ARMS[i % 2]
            and mode in {"ineligible", "live", "fallback"},
            "Unexpected sample or retrieval status",
        )
    usage = data["list_usage"]
    require(
        set(usage) == set(COUNTERS)
        and all(type(v) is int and v >= 0 for v in usage.values())
        and usage["requests"] == count - data["ranking"].count("ineligible")
        and data["ranking"].count("live") <= usage["completed"] <= usage["requests"]
        and usage["reported_requests"] <= usage["completed"],
        "Invalid listwise usage",
    )
    return reader.summarize(data, partial=partial)


def public_inputs():
    questions = reader.questions()
    require(passage_index.identity()["sha256"] == study.legacy.WINDOW_SHA, "Changed public corpus")
    chunks = {key: (body, meta["title"]) for key, body, meta in passage_index.rows()}
    return questions, chunks


def validate_vote(kwargs, question, model, public):
    body = json.loads(kwargs["messages"][0]["content"])
    texts = list(body["candidates"].values())
    require(all(text in public for text in texts), "Nonpublic ranking input")
    system, content = payload(question.strip(), [{"content": text} for text in texts], K)
    require(
        kwargs
        == dict(
            model=model,
            system=system,
            max_tokens=220,
            messages=[{"role": "user", "content": content}],
        ),
        "Unexpected ranking payload",
    )


def verify_documents(question, docs, chunks):
    for hits in docs.values():
        require(
            len(hits) == K
            and len({h["id"] for h in hits}) == K
            and all(
                chunks.get(h["id"]) == (h["content"], h["title"])
                and h["id"].endswith(f":{h['chunk']}")
                and set(h) == {"id", "title", "content", "chunk", "score"}
                for h in hits
            ),
            "Unexpected reader input",
        )
    return reader.digest([question, docs])


def check_inputs(data, questions, chunks):
    for pair in data["pairs"]:
        docs = {}
        for arm, hits in pair["hits"].items():
            docs[arm] = [
                dict(
                    id=key,
                    title=chunks[key][1],
                    content=chunks[key][0],
                    chunk=int(key.split(":")[1]),
                    score=score,
                )
                for key, score in hits
            ]
        require(
            verify_documents(questions[pair["id"]], docs, chunks) == pair["digest"],
            "Different reader context",
        )


async def one(index, engines, queries, chunks, model, clients, gate, public):
    qid, _ = reader.sample()[index]
    question = queries[qid]
    docs = {}
    mode = "ineligible"
    for arm in ARMS if index % 2 == 0 else ARMS[::-1]:
        kb = engines[arm]
        active = arm == "after" and kb.answer_mode(question) == "live"
        await gate.acquire()
        sent = False

        async def create(**kwargs):
            nonlocal sent
            require(active and not sent, "Unexpected ranking request")
            validate_vote(kwargs, question, model, public)
            sent = True
            gate.release()
            return await clients["list"].messages.create(**kwargs)

        try:
            tools = ToolManager(
                "", model=model, client=SimpleNamespace(messages=SimpleNamespace(create=create))
            )
            tools.register(knowledge_tool(kb))
            result = await tools.search_with_rewrite(
                "knowledge_search", question, K, allow_generation=active
            )
        finally:
            if not sent:
                gate.release()
        require(
            result.success and not result.error and result.reranked and sent == active,
            "Local retrieval failure",
        )
        docs[arm] = result.data
        if active:
            mode = result.answer_ranking
    pair = dict(
        id=qid,
        first=ARMS[index % 2],
        hits={a: [[h["id"], h["score"]] for h in items] for a, items in docs.items()},
        digest=verify_documents(question, docs, chunks),
    )
    answer = await reader.read_pair(model, clients, index, (question, docs))
    return pair, answer, mode


async def measure(path, models, device, parallel):
    require((study.ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch path")
    settings = settings_for_run(path.parent, True)
    queries, chunks = public_inputs()
    public = {body[:EXCERPT] for body, _ in chunks.values()}
    meta = dict(
        code=revision(),
        sample=reader.digest(reader.sample()),
        device=device,
        model=settings.model,
        endpoint=hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest(),
        parallel=parallel,
    )
    data = meta | dict(
        pairs=[],
        answers=[],
        ranking=[],
        models=[],
        started=now(),
        inputs=reader.digest([]),
        usage={a: dict.fromkeys(COUNTERS, 0) for a in ARMS},
        list_usage=dict.fromkeys(COUNTERS, 0),
    )
    if path.exists():
        data = json.loads(path.read_bytes())
        require(
            all(data[key] == value for key, value in meta.items()), "Reader configuration changed"
        )
        validate(data, partial=True)
        check_inputs(data, queries, chunks)
    if len(data["answers"]) < reader.SIZE:
        clients = {
            a: OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
            for a in (*ARMS, "list")
        }
        try:
            with study.engines("fiqa", device, models) as (old, new, _):
                new.answer_ranking = "live"
                engines = {"before": old, "after": new}
                gate = asyncio.Lock()
                for offset in range(len(data["answers"]), reader.SIZE, parallel):
                    previous = {a: snapshot(c) for a, c in clients.items()}
                    results = await asyncio.gather(
                        *(
                            one(i, engines, queries, chunks, settings.model, clients, gate, public)
                            for i in range(offset, min(offset + parallel, reader.SIZE))
                        ),
                        return_exceptions=True,
                    )
                    for row in results:
                        if isinstance(row, BaseException):
                            raise row
                        pair, answer, mode = row
                        data["pairs"].append(pair)
                        data["answers"].append(answer)
                        data["ranking"].append(mode)
                    for a, c in clients.items():
                        usage = data["list_usage"] if a == "list" else data["usage"][a]
                        for k, v in snapshot(c).items():
                            usage[k] += v - previous[a][k]
                        data["models"] = sorted(set(data["models"]) | c.response_models)
                    data["updated"] = now()
                    data["inputs"] = reader.digest(data["pairs"])
                    stats = validate(data, check_code=True, partial=True)
                    save(path, data)
                    print(
                        "pairs",
                        stats["pairs"],
                        {a: stats[a].get("cites_relevant", 0) for a in ARMS},
                        flush=True,
                    )
                    require(
                        any(
                            r[1]["arms"][a]["event"] != "request_failed"
                            for r in results
                            for a in ARMS
                        ),
                        "Reader unavailable, failed pairs retained",
                    )
        finally:
            for c in clients.values():
                await c.close()
    data["summary"] = validate(data, check_code=True)
    save(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Up to 300 billable public requests")
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--models", type=Path, default=study.MODELS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--parallel", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--check-code", action="store_true")
    parser.add_argument("--check-splits", action="store_true")
    args = parser.parse_args()
    if args.live:
        asyncio.run(measure(args.report, args.models, args.device, args.parallel))
    data = json.loads(args.report.read_bytes())
    stats = validate(data, check_code=args.check_code or args.live)
    if args.check_splits:
        check_inputs(data, *public_inputs())
    require(stats == data["summary"], "Changed reader metrics")
    print(stats, data["list_usage"], data["usage"])


if __name__ == "__main__":
    main()
