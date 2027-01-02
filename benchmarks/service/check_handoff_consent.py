"""Audit handoff consent using the real /chat endpoint and a temporary SQLite store."""

import argparse
import asyncio
import hashlib
import json
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

import chromadb
import httpx

from api.factory import create_app
from echomind.config import Settings

CASES = Path(__file__).resolve().parents[2] / "fixtures/handoff_consent.json"
FOCUS = CASES.with_name("intent_service.json")


def cases(focus=False):
    return json.loads((FOCUS if focus else CASES).read_bytes())


def case_digest(focus):
    path = FOCUS if focus else CASES
    return hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()


async def check(*, live=False, focus=False, only=None):
    with TemporaryDirectory() as tmp:
        if live:
            from benchmarks.shipping.verify_shipping import settings_for_run

            settings = settings_for_run(Path(tmp), True)
        else:
            settings = Settings(
                mode="demo",
                data_dir=Path(tmp),
                allowed_hosts=["test"],
                admin_key=secrets.token_hex(24),
                users={"owner": secrets.token_hex(24)},
            )
        chroma = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
        app = create_app(settings, chroma_client=chroma)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            if live:
                from benchmarks.routing.audit_route_transfer import configure_encoder

                for collection in [runtime.kb._collection, runtime.memory._episodic]:
                    configure_encoder(collection)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                trust_env=False,
                headers={"Authorization": "Bearer " + settings.users["owner"]},
            ) as http:
                client = runtime.config["client"] if live else None
                result = await run_cases(http, runtime.tickets, client, focus=focus, only=only)
                if live:
                    result["live"] = dict(
                        model=settings.model,
                        models=sorted(client.response_models),
                        requests=client.requests,
                        completed=client.completed,
                        **client.usage,
                    )
                return result


async def run_cases(http, tickets, client=None, *, focus=False, only=None):
    consecutive_errors = 0
    rows = []
    groups = cases(focus)
    for group, messages in groups.items():
        for index, message in enumerate(messages, 1):
            case = f"{group}-{index:02}"
            if only is not None and case not in only:
                continue
            if client:
                calls = client.requests
                completed = client.completed
            response = await http.post("/chat", json={"message": message, "conv_id": case})
            response.raise_for_status()
            data = response.json()
            with tickets.connection() as db:
                ids = db.execute(
                    "SELECT id,user_id,status FROM ticket WHERE conv_id=?", (case,)
                ).fetchall()
            expected = group == "transfer"
            committed = bool(ids)
            valid = (
                len(ids) <= 1
                and (not ids or (data["ticket_id"], "owner", "open") == tuple(ids[0]))
                and bool(data["ticket_id"]) == committed
                and data["escalated"] == committed
                and ("create_ticket" in data["trace"]) == committed
            )
            rows.append(
                dict(
                    case=case,
                    intent=data["intent"],
                    expected=expected,
                    committed=committed,
                    consistent=valid,
                    passed=valid and committed == expected and not data["degraded"],
                )
            )
            if focus:
                rows[-1].update(
                    confirmation="handoff_confirmation" in data["trace"],
                    degraded=data["degraded"],
                )
            if client:
                delta = client.requests - calls
                ok = client.completed - completed
                rows[-1].update(
                    degraded=data["degraded"],
                    requests=delta,
                    completed=ok,
                    guidance="handoff_guidance" in data["trace"],
                )
                if delta:
                    consecutive_errors = 0 if ok else consecutive_errors + 1
                print(case, "requests", client.requests, "completed", client.completed, flush=True)
                if consecutive_errors >= 3:
                    raise RuntimeError("No completed calls for three consecutive cases")
    with tickets.connection() as db:
        stored = db.execute("SELECT count(*) FROM ticket").fetchone()[0]
        events = db.execute("SELECT count(*) FROM ticket_event").fetchone()[0]
    if stored != events or stored != sum(r["committed"] for r in rows):
        raise RuntimeError("unexpected extra tickets or events")
    return dict(
        dataset=case_digest(focus),
        total=len(rows),
        tickets=stored,
        events=events,
        passed=sum(r["passed"] for r in rows),
        false_positive=sum(not r["expected"] and r["committed"] for r in rows),
        missed=sum(r["expected"] and not r["committed"] for r in rows),
        rows=rows,
    )


def validate(result, *, focus=False, only=None):
    """Reconcile the archived decisions with the entire ordered consent set."""
    digest = case_digest(focus)
    ids = [
        (f"{key}-{i:02}", key == "transfer")
        for key, group in cases(focus).items()
        for i in range(1, len(group) + 1)
    ]
    if only is not None:
        ids = [item for item in ids if item[0] in only]
        if not ids or len(ids) != len(only):
            raise ValueError("Invalid retry selection")
    rows = result["rows"]
    if result["dataset"] != digest or len(rows) != len(ids):
        raise ValueError("Unexpected consent set")
    counts = dict(total=len(ids), tickets=0, events=0, passed=0, false_positive=0, missed=0)
    for row, (case, expected) in zip(rows, ids, strict=True):
        committed = row["committed"]
        if (
            row["case"] != case
            or row["expected"] is not expected
            or type(committed) is not bool
            or row["consistent"] is not True
            or type(row.get("degraded", False)) is not bool
            or row["passed"] is not (committed == expected and not row.get("degraded", False))
        ):
            raise ValueError(f"Unreconciled consent record {case}")
        counts["tickets"] += committed
        counts["events"] += committed
        counts["passed"] += row["passed"]
        counts["false_positive"] += committed and not expected
        counts["missed"] += expected and not committed
    if any(result[k] != v or type(result[k]) is not int for k, v in counts.items()):
        raise ValueError("Unreconciled consent totals")
    if focus:
        counts["labels_correct"] = sum(service_match(row) for row in rows)
    if "live" in result:
        usage = result["live"]
        if (
            not all(
                type(r["completed"]) is int
                and type(r["requests"]) is int
                and 0 <= r["completed"] <= r["requests"]
                and type(r["guidance"]) is bool
                and type(r["degraded"]) is bool
                for r in rows
            )
            or any(sum(r[k] for r in rows) != usage[k] for k in ("requests", "completed"))
            or not 0 < usage["completed"] <= usage["requests"]
        ):
            raise ValueError("Unreconciled provider totals")
    return counts


def service_match(row):
    """Score the routing contract separately from the actual committed side effect."""
    group = row["case"].split("-")[0]
    label = {
        "transfer": "escalation",
        "confirmation": "escalation",
        "complaint": "complaint",
        "information": "query",
    }.get(group)
    if row["confirmation"] is not (group == "confirmation"):
        return False
    return row["intent"] == label if label else row["intent"] not in {"complaint", "escalation"}


def degraded_cases(report, *, focus=False):
    """Select every degraded HTTP case from a complete, validated first attempt."""
    validate(report, focus=focus)
    if "live" not in report:
        raise ValueError("Expected a full Live result")
    selected = {r["case"] for r in report["rows"] if r["degraded"]}
    if not selected:
        raise ValueError("No degraded cases to repeat")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--focus", action="store_true", help="Bilingual minority and refusal cases")
    parser.add_argument("--retry-degraded", type=Path, help="Repeat all degraded cases separately")
    parser.add_argument(
        "--live", action="store_true", help="Billable provider calls, with an isolated local store"
    )
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Use a new output file")
    only = None
    if args.retry_degraded:
        if not args.live:
            parser.error("Use --live when rechecking a degraded Live result")
        only = degraded_cases(json.loads(args.retry_degraded.read_bytes()), focus=args.focus)
    result = asyncio.run(check(live=args.live, focus=args.focus, only=only))
    counts = validate(result, focus=args.focus, only=only)
    if args.output:
        with args.output.open("x", encoding="utf8") as out:
            print(json.dumps(result, ensure_ascii=False, indent=2), file=out)
    rows = result.pop("rows")
    print(json.dumps(result | counts | {"failed": [r["case"] for r in rows if not r["passed"]]}))
    return int(
        result["total"] != result["passed"]
        or (args.focus and counts["labels_correct"] != result["total"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
