"""Paired /chat checks with the demo Agent pipeline and a shared read-only knowledge index."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import tempfile
from pathlib import Path

import chromadb
import httpx

from benchmarks.retrieval.hybrid_benchmark import INTERNAL, digest, questions, score, serialize
from echomind.config import Settings

ARMS = ("rrf", Settings().knowledge_fusion)


async def exercise(folder, client, fusion):
    from api.factory import create_app

    settings = Settings(
        mode="demo", data_dir=folder, knowledge_fusion=fusion, monitor_interval=3600
    )
    app = create_app(settings, chroma_client=client)
    rows = {}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
        ) as http,
    ):
        if app.state.runtime.kb.doc_count != 6 or app.state.runtime.kb.fusion != fusion:
            raise ValueError("unexpected knowledge configuration")
        for name in INTERNAL:
            for qid, query, _ in questions(name):
                # Anonymous with no conv_id creates a new, isolated guest every turn.
                reply = (
                    (await http.post("/chat", json={"message": query})).raise_for_status().json()
                )
                if reply["mode"] != "demo" or reply["degraded"]:
                    raise ValueError(f"degraded or unexpected runtime for {name}/{qid}")
                rows[(name, qid)] = {
                    "sources": [source["title"] for source in reply["sources"]],
                    "citations": list(
                        dict.fromkeys(re.findall(r"根据《([^》]+)》", reply["response"]))
                    ),
                    "retrieved": "knowledge_search" in reply["trace"],
                    "intent": reply["intent"],
                }
            print("Completed", fusion, name, flush=True)
    return rows


def summarize(rows):
    for _, _, predictions in rows:
        if set(predictions) != set(ARMS):
            raise ValueError("incomplete chat arms")
        for item in predictions.values():
            if not set(item["citations"]).issubset(item["sources"]):
                raise ValueError("chat cited an unavailable source")
            if not item["retrieved"] and item["sources"]:
                raise ValueError("source without retrieval")
    result = {}
    for arm in ARMS:
        sources = [(qid, gold, {arm: pred[arm]["sources"]}) for qid, gold, pred in rows]
        counters = score(sources, arm, 3)
        counters["cited_expected"] = sum(
            bool(set(gold) & set(pred[arm]["citations"])) for _, gold, pred in rows if gold
        )
        counters["out_of_scope_with_citation"] = sum(
            bool(pred[arm]["citations"]) for _, gold, pred in rows if not gold
        )
        counters["retrieved"] = sum(pred[arm]["retrieved"] for _, _, pred in rows)
        result[arm] = counters
    if any(pred[ARMS[0]]["intent"] != pred[ARMS[1]]["intent"] for _, _, pred in rows):
        raise ValueError("different intent decisions confound the retrieval comparison")
    return result


async def compare():
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    with tempfile.TemporaryDirectory(prefix="echomind-chat-eval-") as temp:
        paired = {arm: await exercise(Path(temp) / arm, db, arm) for arm in ARMS}
    reports = {}
    for name in INTERNAL:
        cases = questions(name)
        rows = [
            [qid, gold, {arm: paired[arm][(name, qid)] for arm in ARMS}] for qid, _, gold in cases
        ]
        reports[name] = {"queries_sha256": digest(cases), "metrics": summarize(rows), "rows": rows}
    return reports


def verify(reports):
    if set(reports) != set(INTERNAL):
        raise ValueError("incomplete chat datasets")
    for name, report in reports.items():
        cases, rows = questions(name), report["rows"]
        if digest(cases) != report["queries_sha256"] or [(k, g) for k, _, g in cases] != [
            (k, g) for k, g, _ in rows
        ]:
            raise ValueError("wrong chat split")
        if report["metrics"] != summarize(rows):
            raise ValueError("inconsistent chat metrics")


def format_reports(reports):
    sections = [json.dumps(name) + ": " + serialize(report) for name, report in reports.items()]
    return "{\n" + ",\n".join(sections) + "\n}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("logs/rag_m4/chat.json"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        reports = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        reports = asyncio.run(compare())
    verify(reports)
    for name, report in reports.items():
        print(name, report["metrics"])
    if not args.verify:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(format_reports(reports), encoding="utf-8")


if __name__ == "__main__":
    main()
