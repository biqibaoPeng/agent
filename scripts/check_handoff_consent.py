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

from api.main import create_app
from core.settings import Settings

CASES = Path(__file__).resolve().parents[1] / "evaluation/datasets/handoff_consent.json"


def cases():
    return json.loads(CASES.read_bytes())


async def check():
    with TemporaryDirectory() as tmp:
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
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                trust_env=False,
                headers={"Authorization": "Bearer " + settings.users["owner"]},
            ) as http:
                return await run_cases(http, app.state.runtime.tickets)


async def run_cases(http, tickets):
    rows = []
    groups = cases()
    for group, messages in groups.items():
        for index, message in enumerate(messages, 1):
            case = f"{group}-{index:02}"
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
    with tickets.connection() as db:
        stored = db.execute("SELECT count(*) FROM ticket").fetchone()[0]
        events = db.execute("SELECT count(*) FROM ticket_event").fetchone()[0]
    if stored != events or stored != sum(r["committed"] for r in rows):
        raise RuntimeError("unexpected extra tickets or events")
    return dict(
        dataset=hashlib.sha256(CASES.read_text(encoding="utf8").encode()).hexdigest(),
        total=len(rows),
        tickets=stored,
        events=events,
        passed=sum(r["passed"] for r in rows),
        false_positive=sum(not r["expected"] and r["committed"] for r in rows),
        missed=sum(r["expected"] and not r["committed"] for r in rows),
        rows=rows,
    )


def validate(result):
    """Reconcile the archived decisions with the entire ordered consent set."""
    digest = hashlib.sha256(CASES.read_text(encoding="utf8").encode()).hexdigest()
    ids = [
        (f"{key}-{i:02}", key == "transfer")
        for key, group in cases().items()
        for i in range(1, len(group) + 1)
    ]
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
            or row["passed"] is not (committed == expected)
        ):
            raise ValueError(f"Unreconciled consent record {case}")
        counts["tickets"] += committed
        counts["events"] += committed
        counts["passed"] += committed == expected
        counts["false_positive"] += committed and not expected
        counts["missed"] += expected and not committed
    if any(result[k] != v or type(result[k]) is not int for k, v in counts.items()):
        raise ValueError("Unreconciled consent totals")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = asyncio.run(check())
    if args.output:
        with args.output.open("x", encoding="utf8") as out:
            print(json.dumps(result, ensure_ascii=False, indent=2), file=out)
    rows = result.pop("rows")
    print(json.dumps(result | {"failed": [r["case"] for r in rows if not r["passed"]]}))
    return int(result["total"] != result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
