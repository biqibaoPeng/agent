"""Replay every newly detected human-contact case through authenticated /chat."""

import argparse
import asyncio
import hashlib
import json
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path

import httpx

from api.factory import create_app
from benchmarks.intent import intent_focus as study
from benchmarks.intent.intent_boundary_benchmark import require
from benchmarks.intent.live_intent_benchmark import save, snapshot
from benchmarks.intent.recheck_intent_failures import fingerprint
from benchmarks.routing.audit_route_transfer import configure_encoder
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.config import Settings

REPORT = study.ARCHIVE.with_name("intent_contact_flow.json")


def selected(source):
    return [(key, i) for key, group in source["splits"].items() for i in group["confirm"]]


def audit(source, data):
    expected = selected(source)
    require(expected and data["original"] == fingerprint(source), "Different classification run")
    require(data["model"] == source["model"], "Unexpected model")
    require(len(data["rows"]) == len(expected), "Missing handoff cases")
    count = len(expected)
    totals = dict(confirmations=0, guidance=0, new_tickets=0, events=0, reused=0)
    for key, row in zip(expected, data["rows"], strict=True):
        require(tuple(row["case"]) == key, "Unexpected case")
        require(row["first"] in ("confirmation", "guidance"), "Missing read-only guidance")
        require(row["before_consent"] == [0, 0], "Ticket before consent")
        require(
            row["after_consent"] == [1, 1] and row["repeat"] == [1, 1], "Missing or duplicate write"
        )
        require(row["reused"] is True and row["healthy"] is True, "Invalid reply or ticket")
        totals["confirmations" if row["first"] == "confirmation" else "guidance"] += 1
        totals["new_tickets"] += row["after_consent"][0]
        totals["events"] += row["after_consent"][1]
        totals["reused"] += row["reused"]
    require(data["store"] == [count, count], "Unexpected persisted ticket or event")
    require(data["usage"]["completed"] == data["usage"]["requests"], "Provider failure")
    return dict(cases=count, chat_turns=3 * count, **totals)


def counts(store, conv):
    with store.connection() as db:
        item = db.execute(
            "SELECT count(DISTINCT t.id),count(e.ticket_id) FROM ticket t "
            "LEFT JOIN ticket_event e ON e.ticket_id=t.id WHERE t.conv_id=?",
            (conv,),
        ).fetchone()
    return list(item)


async def follow(http, tickets, conv, message):
    async def chat(text):
        response = await http.post("/chat", json={"message": text, "conv_id": conv})
        data = response.raise_for_status().json()
        require(data["mode"] == "live" and not data["degraded"], "Unhealthy response")
        return data

    first = await chat(message)
    require(
        not first["ticket_id"] and not first["escalated"] and "create_ticket" not in first["trace"],
        "Unexpected ticket",
    )
    if "handoff_guidance" in first["trace"] and first["intent"] == "query":
        stage = "guidance"
    else:
        require(
            "handoff_confirmation" in first["trace"] and first["intent"] == "escalation",
            "Missing confirmation",
        )
        stage = "confirmation"
    before = counts(tickets, conv)
    require(before == [0, 0], "Premature ticket")
    confirmed = await chat("human agent")
    ticket = confirmed["ticket_id"]
    require(
        ticket and confirmed["escalated"] and "create_ticket" in confirmed["trace"], "No ticket"
    )
    committed = counts(tickets, conv)
    repeated = await chat("human agent")
    saved = tickets.get(ticket, "owner")
    require(
        saved["conv_id"] == conv and saved["status"] == "open" and len(saved["events"]) == 1,
        "Ticket not readable by its owner",
    )
    return dict(
        first=stage,
        healthy=True,
        before_consent=before,
        after_consent=committed,
        repeat=counts(tickets, conv),
        reused=repeated["escalated"] and repeated["ticket_id"] == ticket,
    )


async def measure(source, *, cases=None):
    if cases is None:
        cases = study.cases_for(source)
    code = experiment_digest()
    bank = study.v4.v3.BANK
    require(
        hashlib.sha256(bank.read_bytes()).hexdigest() == source["bank"], "Different support bank"
    )
    async with AsyncExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        settings = settings_for_run(tmp, True)
        endpoint = hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest()
        require(
            settings.model == source["model"] and endpoint == source["endpoint"], "Changed provider"
        )
        options = settings.model_dump()
        options.update(
            intent_support_path=bank,
            intent_contrast=True,
            monitor_interval=3600,
            intent_service_recovery=study.is_recovery(source),
        )
        app = create_app(Settings(**options), chroma_client=stack.enter_context(isolated_chroma()))
        await stack.enter_async_context(app.router.lifespan_context(app))
        runtime = app.state.runtime
        for collection in (runtime.kb._collection, runtime.memory._episodic):
            configure_encoder(collection)
        http = await stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                trust_env=False,
                headers={"Authorization": "Bearer " + settings.users["owner"]},
            )
        )
        rows = []
        for name, index in selected(source):
            case = cases[name][index]
            require(not (case.context or {}).get("history"), "Cannot omit historical context")
            obs = await follow(http, runtime.tickets, f"verify-{name}-{index}", case.message)
            rows.append(dict(case=[name, index], **obs))
            if len(rows) % 20 == 0:
                print("verified", len(rows), flush=True)
        with runtime.tickets.connection() as db:
            store = [
                db.execute("SELECT count(*) FROM ticket").fetchone()[0],
                db.execute("SELECT count(*) FROM ticket_event").fetchone()[0],
            ]
        require(code == experiment_digest(), "Changed service code")
        return dict(
            rows=rows,
            store=store,
            code=code,
            model=settings.model,
            usage=snapshot(runtime.config["client"]),
            original=fingerprint(source),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="May incur charges on non-rule inputs")
    parser.add_argument("--first", type=Path, default=study.ARCHIVE)
    parser.add_argument(
        "--extension",
        type=Path,
        help="Include the separate contact spelling holdout and priority decisions",
    )
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--check-code", action="store_true")
    args = parser.parse_args()
    source = json.loads(args.first.read_bytes())
    cases = None
    if args.extension:
        from benchmarks.intent import contact_generalization as extra

        new = json.loads(args.extension.read_bytes())
        result, source = extra.verify(
            source, new, check_code=args.live or args.check_code, check_splits=args.live
        )
        require(result == new["results"], "Unverified contact decisions")
        if args.live:
            cases = study.cases_for(source) | {extra.EXTRA: extra.additional()}
    else:
        study.validate(source, check_code=args.live, check_splits=args.live)
    if args.live:
        require(not args.report.exists(), "Use a new output file")
        result = asyncio.run(measure(source, cases=cases))
        save(args.report, result)
    data = json.loads(args.report.read_bytes())
    if args.check_code:
        require(data["code"] == experiment_digest(), "Changed service code")
    print(audit(source, data), data["usage"])


if __name__ == "__main__":
    main()
