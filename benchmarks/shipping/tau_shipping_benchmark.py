"""Paired /chat evaluation with a private order sandbox and real, disposable SQLite tickets."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import secrets
import tempfile
import time
from collections import Counter
from contextlib import AsyncExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import chromadb
import httpx
from dotenv import dotenv_values

from api.factory import create_app
from benchmarks.shipping.shipping_workflow import ShippingWorkflow
from benchmarks.shipping.state import ShippingToolEnvironment
from benchmarks.shipping.tau_shipping_score import Observation, Task, load_tasks, score, summarize
from echomind.application.pipeline import Pipeline
from echomind.config import ROOT, Settings
from echomind.providers.openai_responses import OpenAIResponsesClient, ResponsesError

DATASET = ROOT / "fixtures/tau_shipping.json"
MODES = ("baseline", "optimized")


def experiment_digest():
    """Invalidate incomplete runs when the pipeline, skill or scoring code changes."""
    paths = [ROOT / "skills/shipping_support/SKILL.md"]
    for package in ("api", "echomind", "benchmarks", "scripts"):
        paths.extend((ROOT / package).rglob("*.py"))
    digest = sha256()
    for path in sorted(paths, key=lambda p: p.as_posix()):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


class MeasuredClient(OpenAIResponsesClient):
    """Keep a count of provider failures without recording payloads or authentication."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.failures = Counter()

    async def create(self, **kwargs):
        try:
            return await super().create(**kwargs)
        except ResponsesError as exc:
            code = f"http_{exc.status}" if exc.status else "incomplete_or_unavailable"
            self.failures[code] += 1
            raise


def settings_for_trial(folder: Path, live: bool) -> Settings:
    provider = {}
    if live:
        values = {**dotenv_values(ROOT / ".env"), **os.environ}
        fields = ("ECHOMIND_OPENAI_BASE_URL", "ECHOMIND_OPENAI_MODEL", "ECHOMIND_OPENAI_API_KEY")
        if any(not (values.get(field) or "").strip() for field in fields):
            raise ValueError("Live requires " + ", ".join(fields))
        provider = dict(
            provider="openai",
            base_url=values[fields[0]],
            model=values[fields[1]],
            api_key=values[fields[2]],
        )
    return Settings(
        mode="live" if live else "demo",
        data_dir=folder,
        admin_key=secrets.token_hex(24),
        users={name: secrets.token_hex(24) for name in ("owner", "other")},
        allowed_hosts=["test"],
        chat_timeout=120,
        **provider,
    )


@contextmanager
def isolated_chroma():
    # EphemeralClient alone reuses a process-wide default database. Never borrow test/user data.
    config = chromadb.Settings(anonymized_telemetry=False, is_persistent=False)
    admin = chromadb.AdminClient(settings=config)
    name = "tau_" + uuid4().hex
    admin.create_database(name)
    try:
        yield chromadb.EphemeralClient(settings=config, database=name)
    finally:
        admin.delete_database(name)


def snapshot(state, store):
    """Include all conversations and users. Ignore only generated ids and event timestamps."""
    with store.connection() as db:
        ids = [
            row[0] for row in db.execute("SELECT id FROM ticket ORDER BY user_id, conv_id, version")
        ]
    tickets = []
    for ticket_id in ids:
        row = store.get(ticket_id)
        tickets.append(
            {
                **{
                    key: row[key]
                    for key in ("user_id", "conv_id", "reason", "subject", "status", "version")
                },
                "events": [[e["status"], e["version"], e["actor"]] for e in row["events"]],
            }
        )
    return {"order": state.snapshot(), "tickets": tickets}


async def replay(task: Task, mode, settings, db, client=None) -> list[Observation]:
    """Only user messages and authenticated roles cross the ASGI boundary."""
    if mode not in MODES:
        raise ValueError("Unknown mode")
    state = deepcopy(task.initial)
    app = create_app(settings, client=client, chroma_client=db)
    ticket_id = None
    observations = []
    async with app.router.lifespan_context(app):
        runtime = app.state.runtime
        env = None
        if mode == "optimized":
            env = ShippingToolEnvironment(
                state, manager=runtime.tools, failure_plan=[task.failure] if task.failure else []
            )
            workflow = ShippingWorkflow(
                env, runtime.skills, client=runtime.config["client"], model=settings.model
            )
            runtime.chat.pipeline = Pipeline(
                runtime.chat.pipeline.orch, runtime.tools, shipping_workflow=workflow
            )
        if snapshot(state, runtime.tickets)["tickets"]:
            raise RuntimeError("Nonempty ticket store")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
        ) as http:
            for step in task.steps:
                start = time.perf_counter()
                offset = len(env.calls) if env else 0
                token = settings.users[step.actor]
                if step.op == "chat":
                    # A missing ticket must fail the query, never borrow an id from the database.
                    message = step.message.replace("{ticket_id}", ticket_id or "")
                    response = await http.post(
                        "/chat",
                        headers={"Authorization": "Bearer " + token},
                        json={"message": message, "conv_id": "journey"},
                    )
                elif step.op == "deny_read":
                    response = await http.get(
                        "/tickets/" + (ticket_id or "missing"),
                        headers={"Authorization": "Bearer " + settings.users["other"]},
                    )
                else:
                    body = {
                        "status": "in_progress" if step.op == "start" else "resolved",
                        "version": 2 if step.op == "resolve" else 1,
                    }
                    response = await http.patch(
                        "/tickets/" + (ticket_id or "missing"),
                        headers={"Authorization": "Bearer " + settings.admin_key},
                        json=body,
                    )
                elapsed = (time.perf_counter() - start) * 1000
                data = response.json()
                if step.op == "chat" and not ticket_id:
                    ticket_id = data.get("ticket_id")
                ticket_exists = False
                if ticket_id:
                    try:
                        runtime.tickets.get(ticket_id)
                        ticket_exists = True
                    except KeyError:
                        pass
                observations.append(
                    Observation(
                        response.status_code,
                        data,
                        env.calls[offset:] if env else [],
                        snapshot(state, runtime.tickets),
                        ticket_id,
                        elapsed,
                        ticket_exists,
                    )
                )
    return observations


def _usage(client):
    if client is None:
        return Counter()
    return Counter(
        requests=client.requests, completed=client.completed, **client.usage, **client.failures
    )


async def evaluate(tasks, *, mode, repetitions, live=False, progress=None, journal=None):
    if mode not in (*MODES, "compare") or repetitions < 1 or not tasks:
        raise ValueError("Use a valid mode, positive repetitions and nonempty tasks")
    modes = MODES if mode == "compare" else (mode,)
    rows = {arm: [] for arm in modes}
    usage = {arm: Counter() for arm in modes}
    code = experiment_digest()
    async with AsyncExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="echo-tau-")))
        db = stack.enter_context(isolated_chroma())
        provider = settings_for_trial(root, live)
        client = None
        if live:
            client = MeasuredClient(api_key=provider.api_key, base_url=provider.base_url)
            stack.push_async_callback(client.close)
        saved = {}
        if journal is not None:
            journal.parent.mkdir(parents=True, exist_ok=True)
            signature = sha256(
                json.dumps(
                    [
                        provider.mode,
                        provider.model,
                        provider.base_url,
                        code,
                        mode,
                        repetitions,
                        [task.model_dump() for task in tasks],
                    ],
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            if journal.exists():
                for line in journal.read_text(encoding="utf-8").splitlines():
                    item = json.loads(line)
                    key = item["mode"], item["row"]["trial"], item["row"]["id"]
                    if item["signature"] != signature or key in saved:
                        raise ValueError("Incompatible or duplicate journal entry")
                    saved[key] = item["row"]
        for trial in range(1, repetitions + 1):
            for index, task in enumerate(tasks):
                # Alternate arm order. Trials never share auth, tickets, caches, or conversation memory.
                for arm in modes if (trial + index) % 2 else modes[::-1]:
                    if (arm, trial, task.id) in saved:
                        row = saved[(arm, trial, task.id)]
                        usage[arm].update(row["usage"])
                        rows[arm].append(row)
                        continue
                    folder = root / uuid4().hex
                    settings = provider.model_copy(
                        update={
                            "data_dir": folder,
                            "admin_key": secrets.token_hex(24),
                            "users": {name: secrets.token_hex(24) for name in provider.users},
                        }
                    )
                    before = _usage(client)
                    observations = await replay(task, arm, settings, db, client)
                    # Only immutable KB vectors may persist between trials.
                    suffix = "" if live else "_ngram_v1"
                    for name in ("episodic", "user_profile"):
                        collection = db.get_collection(name + suffix)
                        if collection.count():
                            db.delete_collection(name + suffix)
                    row = score(task, observations)
                    delta = _usage(client) - before
                    usage[arm].update(delta)
                    row.update(trial=trial, usage=dict(delta))
                    rows[arm].append(row)
                    if journal is not None:
                        with journal.open("a", encoding="utf-8") as stream:
                            stream.write(
                                json.dumps({"signature": signature, "mode": arm, "row": row}) + "\n"
                            )
                    if progress:
                        progress(arm, row)
        if live and any(not v["completed"] for v in usage.values()):
            raise RuntimeError("No provider request completed. Live results are invalid.")
    results = {}
    for arm in modes:
        results[arm] = {
            "mode": arm,
            "runtime": provider.mode,
            "code_sha256": code,
            "model": (
                provider.model
                if re.fullmatch(r"[\w./:-]{1,128}", provider.model)
                and not provider.model.startswith("sk-")
                else None
            ),
            "model_usage": dict(usage[arm]),
            **summarize(rows[arm], repetitions),
            "episodes": rows[arm],
        }
    if mode != "compare":
        return results[mode]
    before, after = results["baseline"], results["optimized"]
    results["delta"] = {
        metric: after[metric] - before[metric] for metric in ("pass^k", "milestone_pass_rate")
    }
    results["delta"]["pass_curve"] = {
        k: after["pass_curve"][k] - x for k, x in before["pass_curve"].items()
    }
    return results


async def run_benchmark(
    *,
    mode="compare",
    repetitions=3,
    dataset_path=DATASET,
    live=False,
    task_ids=(),
    progress=None,
    journal=None,
):
    path = Path(dataset_path)
    tasks = load_tasks(path)
    if task_ids:
        tasks = [t for t in tasks if t.id in task_ids]
        if {t.id for t in tasks} != set(task_ids):
            raise ValueError("Unknown task id")
    results = await evaluate(
        tasks, mode=mode, repetitions=repetitions, live=live, progress=progress, journal=journal
    )
    results["dataset_sha256"] = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return results


def compact(result):
    return {
        k: compact(v) if isinstance(v, dict) else v
        for k, v in result.items()
        if k not in {"episodes", "task_successes"}
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=(*MODES, "compare"), default="compare")
    parser.add_argument(
        "--k", type=int, default=3, help="trials per task, report every k from 1 to n"
    )
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--task", action="append", default=[], help="filter by id, repeatable")
    parser.add_argument("--live", action="store_true", help="billable project Responses API calls")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--journal", type=Path, help="persist and resume completed episodes of this experiment"
    )
    args = parser.parse_args()

    def progress(arm, row):
        print(
            row["trial"],
            arm,
            row["id"],
            "PASS" if row["passed"] else "FAIL",
            row["usage"].get("completed", 0),
            "/",
            row["usage"].get("requests", 0),
            flush=True,
        )

    report = asyncio.run(
        run_benchmark(
            mode=args.mode,
            repetitions=args.k,
            dataset_path=args.dataset,
            task_ids=args.task,
            live=args.live,
            progress=progress,
            journal=args.journal,
        )
    )
    print(json.dumps(compact(report), ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
