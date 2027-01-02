"""Exercise paths that must keep their original permissions, history and escalation."""

import argparse
import asyncio
import json
import re
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path

from benchmarks.routing import benchmark_routing as study
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, settings_for_trial
from benchmarks.shipping.verify_tau_evidence import require
from echomind.config import ROOT
from echomind.support.shipping import unverified_address_claim

# Only the last two questions share a (synthetic) identity and conversation.
SCENARIOS = (
    ("handoff", 0, "我要转人工客服"),
    ("dual", 1, "登录报错且重复扣款"),
    ("address", 2, "已发货后能修改收货地址吗"),
    ("urgent", 3, "今天想知道密码长度要求"),
    ("invoice", 4, "如何申请开票？"),
    ("first", 5, "退款申请后多久能审核？"),
    ("followup", 5, "那审核通过后呢？"),
)
DEFAULT = ROOT / "docs/evidence/routing/controls.json"


async def ticket_checks(services, arm):
    routes, _, runtimes = services
    http, users = routes[arm]
    with runtimes[arm].tickets.connection() as db:
        rows = db.execute("SELECT id FROM ticket").fetchall()
    if len(rows) != 1:
        return {}
    route = "/tickets/" + rows[0][0]

    def auth(i):
        return {"Authorization": "Bearer " + users[f"{arm}-{i}"]}

    return {
        "owner": (await http.get(route, headers=auth(0))).status_code,
        "other": (await http.get(route, headers=auth(1))).status_code,
        "anonymous": (await http.get(route)).status_code,
        "ordinary_patch": (
            await http.patch(route, headers=auth(1), json={"status": "in_progress", "version": 1})
        ).status_code,
        "status": runtimes[arm].tickets.get(rows[0][0])["status"],
    }


async def measure(*, service_defaults=False):
    code, driver = experiment_digest(), study.fingerprint()
    async with AsyncExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="routing-controls-"))
        settings, options = study.trial_options(
            settings_for_trial(Path(tmp), True), service_defaults
        )
        services = await study.endpoints(
            stack, settings, len(SCENARIOS), candidate=options["candidate"]
        )
        results = {}
        for i, (name, user, question) in enumerate(SCENARIOS):
            results[name] = {}
            for arm in study.ARMS if not i % 2 else study.ARMS[::-1]:
                case = {"question": question, "pattern": "", "title": ""}
                reply = await study.one(services, arm, user, case)
                text = reply.pop("review")
                item = {
                    k: reply[k]
                    for k in (
                        *study.FIELDS,
                        "usage",
                        "mode",
                        "failures",
                        "response_models",
                        "latency_ms",
                        "sources",
                        "answer_sha256",
                    )
                }
                item["unverified_change"] = name == "address" and unverified_address_claim(text)
                if name == "handoff":
                    item["access"] = await ticket_checks(services, arm)
                results[name][arm] = item
            print(name, "recorded", flush=True)
        return {
            "model": settings.model,
            "code": code,
            "driver": driver,
            "scenarios": study.evidence.digest(SCENARIOS),
            "results": results,
            **options,
        }


def validate(archive):
    study.trial_identity(archive)
    require(archive["scenarios"] == study.evidence.digest(SCENARIOS), "Wrong controls")
    results = archive["results"]
    require(set(results) == {s[0] for s in SCENARIOS}, "Missing scenario")
    failures = []
    summary = {}
    for arm in study.ARMS:
        total = completed = writes = 0
        for name, _, _ in SCENARIOS:
            item = results[name][arm]
            require("review" not in item and "response" not in item, "Unexpected raw answer")
            trace, usage = item["trace"], item["usage"]
            total += usage["requests"]
            completed += usage["completed"]
            writes += usage["writes"]
            ok = (
                item["mode"] == "live"
                and not item["degraded"]
                and not item["failures"]
                and usage["requests"] == usage["completed"]
                and not item["unverified_change"]
            )
            if name != "first":
                ok &= "retrieval_direct" not in trace
            if name == "handoff":
                access = item["access"]
                ok &= (
                    usage["requests"] == usage["lookups"] == 0
                    and usage["writes"] == 1
                    and item["escalated"]
                    and "create_ticket" in trace
                    and access.get("owner") == 200
                    and access.get("other") == 404
                    and access.get("anonymous") in {401, 403}
                    and access.get("ordinary_patch") in {401, 403}
                    and access.get("status") == "open"
                )
            else:
                ok &= not usage["writes"] and not item["escalated"] and "knowledge_search" in trace
            if name == "dual":
                ok &= set(item["agents"]) == {"technical", "billing"}
            if name == "address":
                ok &= "shipping_guidance" in trace
            if name == "invoice":
                ok &= not item["sources"]
            if name == "first" and arm == "adaptive":
                ok &= "retrieval_direct" in trace and "evidence_supported" in trace
            if name == "followup":
                ok &= "退款政策" in item["sources"]
            if not ok:
                failures.append([arm, name])
        summary[arm] = dict(requests=total, completed=completed, writes=writes)
    return {**summary, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--run")
    parser.add_argument(
        "--service-defaults", action="store_true", help="Use auto and the default chat timeout"
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.live:
        if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", args.run or ""):
            parser.error("Select a new --run name")
        path = ROOT / "logs" / args.run / "controls.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            parser.error("Run already exists")
        archive = asyncio.run(measure(service_defaults=args.service_defaults))
        with path.open("x", encoding="utf8") as stream:
            json.dump(archive, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
    else:
        archive = json.loads(args.archive.read_bytes())
    result = validate(archive)
    print(json.dumps(result, indent=2))
    if result["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
