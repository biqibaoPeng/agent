"""Finish independent Live /eval/run batches from an interrupted shipping smoke.

Only read public fixture questions from the installed dataset. Never send a prompt,
request body or conversation history from the user's checkpoint to the provider.
Resumed batches do not certify the lost process's isolation or token totals.
"""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

import chromadb
import httpx

from benchmarks.archives import baseline
from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.live_intent_benchmark import save, snapshot
from benchmarks.shipping import verify_shipping as journey
from benchmarks.shipping import verify_shipping_snapshot as saved
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from echomind.retrieval.storage import chroma_settings


def inputs(data):
    cases = data["intent_cases"]
    return [
        {"intent_cases": cases[i : i + 3], "dialog_cases": []} for i in range(0, len(cases), 3)
    ] + [{"intent_cases": [], "dialog_cases": [d]} for d in data["dialog_cases"]]


def compact_rows(batch, rows):
    if batch["intent_cases"]:
        require(len(rows) == 1 and rows[0]["test_id"] == "intent_recognition", "Wrong intent batch")
        cases = rows[0]["metadata"]["cases"]
        require(
            [(r["message"], r["expected"]) for r in cases]
            == [(r["message"], r["expected_intent"]) for r in batch["intent_cases"]],
            "Changed intent cases",
        )
        return [saved.pick(c, saved.CLASSIFICATION) for c in cases]
    (dialog,) = batch["dialog_cases"]
    require(
        [r["metadata"]["question"] for r in rows] == (dialog.get("turns") or [dialog["question"]]),
        "Missing or reordered dialogue turns",
    )
    return [
        saved.pick(r, ("scores", "passed")) | saved.pick(r["metadata"], saved.DIALOG) for r in rows
    ]


def import_prefix(path, data, batches):
    events = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    require(events[-1]["stage"] == "evaluation", "Expected an interrupted evaluation request")
    plans = [e for e in events if e["stage"] == "evaluation"]
    done = [e for e in events if e["stage"] == "evaluated"]
    n = len(done)
    require(
        n < len(batches)
        and [e["batch"] for e in plans] == list(range(1, n + 2))
        and [e["batch"] for e in done] == list(range(1, n + 1))
        and all(e["batches"] == len(batches) for e in plans),
        "Missing batch or invalid order",
    )
    chat = [e["data"] for e in events if e["stage"] == "chat"]
    require(
        [r["question"] for r in chat]
        == [q for d in data["dialog_cases"] for q in (d.get("turns") or [d["question"]])],
        "Wrong chat fixture",
    )
    return dict(
        dataset=file_hash(journey.DATASET),
        started=events[0]["time"],
        interrupted=events[-1]["time"],
        chat=[saved.pick(r, saved.CHAT) for r in chat],
        ticket_reads=[saved.pick(e, saved.READ) for e in events if e["stage"] == "ticket"],
        prefix=[compact_rows(batches[i], e["rows"]) for i, e in enumerate(done)],
    )


async def resume(path, progress):
    from api.factory import create_app
    from echomind.providers.openai_responses import OpenAIResponsesClient

    data = json.loads(journey.DATASET.read_bytes())
    batches = inputs(data)
    header = import_prefix(path, data, batches)
    with tempfile.TemporaryDirectory(prefix="shipping-resume-") as tmp:
        settings = journey.settings_for_run(Path(tmp), True)
        header.update(
            resume_code=experiment_digest(), model=settings.model, driver=file_hash(Path(__file__))
        )
        state = json.loads(progress.read_bytes()) if progress.exists() else header | {"resumed": []}
        require(all(state[k] == v for k, v in header.items()), "Changed prefix or service")
        count = len(header["prefix"]) + len(state["resumed"])
        require(count <= len(batches), "Too many batches")
        if count == len(batches):
            return
        provider = OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
        try:
            admin = {"Authorization": "Bearer " + settings.admin_key}
            db = chromadb.EphemeralClient(settings=chroma_settings())
            app = create_app(settings, client=provider, chroma_client=db)
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://test",
                    trust_env=False,
                ) as http,
            ):
                for index in range(count, len(batches)):
                    batch = batches[index]
                    previous = snapshot(provider)
                    res = (
                        (await http.post("/eval/run", headers=admin, json=batch))
                        .raise_for_status()
                        .json()
                    )
                    require(res["judge"] == "llm", "Expected Live judge")
                    delta = {k: v - previous[k] for k, v in snapshot(provider).items()}
                    require(experiment_digest() == header["resume_code"], "Changed service")
                    state["resumed"].append(
                        dict(batch=index + 1, usage=delta, rows=compact_rows(batch, res["results"]))
                    )
                    save(progress, state)
                    print(
                        "Resumed",
                        index + 1,
                        "/",
                        len(batches),
                        delta["requests"],
                        delta["completed"],
                        flush=True,
                    )
        finally:
            await provider.close()


def summarize(state):
    data = json.loads(journey.DATASET.read_bytes())
    batches = inputs(data)
    require(
        state["dataset"] == file_hash(journey.DATASET)
        and (state["resume_code"], state["driver"])
        in {
            (experiment_digest(), file_hash(Path(__file__))),
            (baseline.SERVICE, baseline.SOURCES["scripts/resume_shipping_eval.py"]),
        },
        "Unrecognized continuation",
    )
    n = len(state["prefix"])
    require(
        n < len(batches)
        and [s["batch"] for s in state["resumed"]] == list(range(n + 1, len(batches) + 1)),
        "Incomplete resume",
    )
    grouped = state["prefix"] + [s["rows"] for s in state["resumed"]]
    intents, turns = [], []
    for batch, rows in zip(batches, grouped, strict=True):
        if batch["intent_cases"]:
            require(
                [r["expected"] for r in rows]
                == [q["expected_intent"] for q in batch["intent_cases"]]
                and all(set(r) == set(saved.CLASSIFICATION) for r in rows),
                "Wrong intents",
            )
            intents.extend(rows)
        else:
            (dialog,) = batch["dialog_cases"]
            require(
                len(rows) == len(dialog.get("turns") or [dialog["question"]])
                and all(set(r) == {"scores", "passed", *saved.DIALOG} for r in rows),
                "Wrong turns",
            )
            turns.extend(rows)
    chat = state["chat"]
    require(
        len(chat) == len(turns) and all(set(r) == set(saved.CHAT) for r in chat), "Missing chats"
    )
    usage = [s["usage"] for s in state["resumed"]]
    require(all(0 <= u["completed"] <= u["requests"] for u in usage), "Wrong request counts")
    return dict(
        prefix=n,
        resumed=len(usage),
        matched=sum(c["matched"] for c in chat),
        turns=len(chat),
        degraded=sum(c["degraded"] for c in chat),
        passed=sum(t["passed"] for t in turns),
        correct=sum(r["expected"] == r["predicted"] for r in intents),
        intents=len(intents),
        completed=sum(u["completed"] for u in usage),
        requests=sum(u["requests"] for u in usage),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--live-from", type=Path, help="Interrupted local shipping JSONL, uses billable requests"
    )
    args = parser.parse_args()
    if args.live_from:
        require(
            (journey.ROOT / "docs").resolve() not in args.report.resolve().parents,
            "Use a scratch path",
        )
        asyncio.run(resume(args.live_from, args.report))
    print(summarize(json.loads(args.report.read_bytes())))
