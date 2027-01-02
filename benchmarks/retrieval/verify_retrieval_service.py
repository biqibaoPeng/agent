"""Authenticated smoke tests with synthetic documents, an isolated database and a Live client.

Use --live to make provider requests. Offline mode verifies only a saved result.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path

import httpx

from api.factory import create_app
from benchmarks.intent.intent_boundary_benchmark import require
from benchmarks.intent.intent_consensus import BANK
from benchmarks.intent.live_intent_benchmark import snapshot
from benchmarks.retrieval.rag_revision import ARCHIVE, MODELS
from benchmarks.routing.audit_route_transfer import configure_encoder
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.config import Settings
from echomind.providers.openai_responses import OpenAIResponsesClient

# Paired distractors share the product class but not the attribute value.
CASES = {
    "catalog": [
        (
            "松露户外保温杯",
            "松露户外保温杯的额定容量为 730 毫升，配有防滑杯底。",
            "请问松露户外保温杯的容量是多少毫升？",
            "730",
            "420",
        ),
        (
            "青云随行保温杯",
            "青云随行保温杯的容量是 420 毫升，带有便携提手。",
            "青云随行保温杯有多少毫升容量？",
            "420",
            "730",
        ),
        (
            "月岩蓝牙音箱",
            "月岩蓝牙音箱的标准续航时间为 17 小时，充电接口为 USB-C。",
            "月岩蓝牙音箱的标准续航时间是多少小时？",
            "17",
            "26",
        ),
        (
            "星尘蓝牙音箱",
            "星尘蓝牙音箱的标准续航为 26 小时，支持双声道播放。",
            "星尘蓝牙音箱的标准续航是几个小时？",
            "26",
            "17",
        ),
    ],
    "passage": [
        (
            "Maple workshop",
            "The Maple workshop has a seating capacity of 47 people per session. Visitors must register at the front desk.",
            "How many people can attend one Maple workshop session?",
            "47",
            "83",
        ),
        (
            "Birch workshop",
            "The Birch workshop can accommodate 83 participants in a session. Registration opens each Monday.",
            "What is the seating capacity of the Birch workshop?",
            "83",
            "47",
        ),
        (
            "River visitor guide",
            "Locker access at the River visitor center ends at 19:35 every evening. The reading room closes earlier.",
            "When does locker access end at the River visitor center?",
            "19:35",
            "16:25",
        ),
        (
            "Lake visitor guide",
            "Locker access at the Lake visitor center ends at 16:25 every afternoon. Keys go back to reception.",
            "When does locker access end at the Lake visitor center?",
            "16:25",
            "19:35",
        ),
    ],
}


def distractors():
    """Exercise the actual large-library gate with synthetic, non-sensitive near matches."""
    return [
        {
            "title": f"Event guide {i}",
            "content": (
                f"Visitor center {i} keeps workshop materials in lockers. "
                "Please ask staff about session times and seating capacity."
            ),
        }
        for i in range(512 - len(CASES["passage"]))
    ]


def suite_hash(name, listwise=False):
    inputs = CASES[name]
    if listwise:
        require(name == "passage", "Listwise probes require a passage index")
        inputs = [inputs, distractors()]
    return hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode()).hexdigest()


def contains(text, token):
    return bool(re.search(r"(?<!\d)" + re.escape(token) + r"(?!\d)", text.replace("：", ":")))


def inspect_case(profile, index, result, response):
    """A 504 has no response evidence. Keep the search observation and fail the turn."""
    title, _, _, positive, negative = CASES[profile][index]
    row = dict(
        case=index,
        top1=bool(result["results"] and result["results"][0]["title"] == title),
        reranked=result["reranked"],
    )
    if response.status_code == 504:
        return row | dict(fact=False, citation=False, no_ticket=False, healthy=False)
    chat = response.raise_for_status().json()
    reply = chat["response"]
    return row | dict(
        fact=contains(reply, positive) and not contains(reply, negative),
        citation=chat["knowledge_used"] and any(s["title"] == title for s in chat["sources"]),
        no_ticket=not chat["escalated"] and not chat["ticket_id"],
        healthy=chat["mode"] == "live" and not chat["degraded"],
    )


def describe(data):
    name = data["profile"]
    listwise = data.get("listwise", False)
    require(data["suite"] == suite_hash(name, listwise), "Changed smoke inputs")
    rows = data["rows"]
    require(len(rows) == len(CASES[name]), "Missing smoke rows")
    checks = ("top1", "reranked", "fact", "citation", "no_ticket", "healthy")
    if listwise:
        checks += ("search_live", "chat_live")
    for i, row in enumerate(rows):
        require(
            row.keys() == {"case", *checks}
            and row["case"] == i
            and all(type(row[k]) is bool for k in checks),
            "Unexpected smoke evidence",
        )
    timeouts = data.get("chat_timeouts", [])
    require(
        all(type(i) is int and 0 <= i < len(rows) for i in timeouts)
        and timeouts == sorted(set(timeouts))
        and all(not any(rows[i][k] for k in checks[2:] if k != "search_live") for i in timeouts),
        "Invalid timeout evidence",
    )
    require(data["usage"]["requests"] >= data["usage"]["completed"] > 0, "No Live calls")
    return dict(
        total=len(rows),
        passed=sum(all(r[k] for k in checks) for r in rows),
        **{k: sum(r[k] for r in rows) for k in checks},
    )


async def measure(profile, device, folder, *, e5_dir=None, listwise=False):
    folder.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=folder.resolve())))
        options = settings_for_run(tmp, True).model_dump()
        options.update(
            knowledge_fusion=profile,
            knowledge_encoder_device=device,
            knowledge_reranker_device=device,
            intent_support_path=BANK,
            intent_contrast=True,
            monitor_interval=3600,
        )
        if profile == "catalog":
            options["knowledge_catalog_dir"] = MODELS
        else:
            options.update(
                knowledge_e5_dir=e5_dir or MODELS / "multilingual-e5-large-instruct",
                knowledge_reranker_dir=MODELS / "bge-reranker-v2-m3",
                knowledge_answer_ranking="live" if listwise else "local",
            )
        config = Settings(**options)
        provider = OpenAIResponsesClient(api_key=config.api_key, base_url=config.base_url)
        stack.push_async_callback(provider.close)
        db = stack.enter_context(isolated_chroma())
        app = create_app(config, client=provider, chroma_client=db)
        await stack.enter_async_context(app.router.lifespan_context(app))
        runtime = app.state.runtime
        configure_encoder(runtime.memory._episodic)
        require(
            runtime.kb.ranking_enabled() and runtime.intent_support.contrasts is not None,
            "Unexpected service configuration",
        )
        http = await stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
            )
        )
        admin = {"Authorization": "Bearer " + config.admin_key}
        owner = {"Authorization": "Bearer " + config.users["owner"]}
        cases = CASES[profile]
        documents = [{"title": t, "content": d} for t, d, *_ in cases]
        if listwise:
            documents.extend(distractors())
        for start in range(0, len(documents), 100):
            batch = {"documents": documents[start : start + 100]}
            added = (
                await http.post("/knowledge/add", headers=admin, json=batch)
            ).raise_for_status()
            require(added.json()["added_chunks"] == len(batch["documents"]), "Ingestion failed")
        rows, timeouts = [], []
        for i, (_, _, q, _, _) in enumerate(cases):
            result = (
                (await http.post("/search", headers=owner, params={"query": q, "top_k": 3}))
                .raise_for_status()
                .json()
            )
            response = await http.post(
                "/chat", headers=owner, json={"message": q, "conv_id": f"probe-{i}"}
            )
            if response.status_code == 504:
                timeouts.append(i)
            row = inspect_case(profile, i, result, response)
            if listwise:
                row["search_live"] = result.get("answer_ranking") == "live"
                row["chat_live"] = (
                    response.status_code == 200
                    and "answer_ranking_live" in response.json()["trace"]
                )
            rows.append(row)
            print(profile, row, flush=True)
        require(
            not (await http.get("/tickets", headers=admin)).raise_for_status().json(),
            "Unexpected ticket",
        )
        data = dict(
            profile=profile,
            code=experiment_digest(),
            suite=suite_hash(profile, listwise),
            model=config.model,
            device=device,
            usage=snapshot(provider),
            chat_timeouts=timeouts,
            rows=rows,
        )
        if listwise:
            data["listwise"] = True
        data["summary"] = describe(data)
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Billable real /search and /chat probes"
    )
    parser.add_argument("--profile", choices=CASES)
    parser.add_argument(
        "--listwise",
        action="store_true",
        help="Probe both passage endpoints on a 512-document library",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--e5-dir", type=Path, help="Alternate local path to the pinned E5 files")
    parser.add_argument(
        "--check-code", action="store_true", help="Also compare the entire service revision"
    )
    args = parser.parse_args()
    if args.listwise:
        if args.profile == "catalog":
            parser.error("--listwise requires passage")
        args.profile = "passage"
    if args.e5_dir and (not args.live or args.profile == "catalog"):
        parser.error("--e5-dir requires a Live passage run")
    if args.live and (not args.folder or args.folder.resolve() == ARCHIVE.resolve()):
        parser.error("Use a new local --folder")
    passed = True
    for profile in [args.profile] if args.profile else CASES:
        name = "listwise" if args.listwise else profile
        path = (args.folder or ARCHIVE) / f"service_{name}.json"
        if args.live:
            require(not path.exists(), "Use a new result path")
            data = asyncio.run(
                measure(
                    profile, args.device, args.folder, e5_dir=args.e5_dir, listwise=args.listwise
                )
            )
            with path.open("x", encoding="utf8") as out:
                print(json.dumps(data, ensure_ascii=False, indent=2), file=out)
        data = json.loads(path.read_bytes())
        require(
            data["profile"] == profile
            and data.get("listwise", False) is args.listwise
            and data["summary"] == describe(data),
            "Inconsistent result",
        )
        if args.check_code:
            require(data["code"] == experiment_digest(), "Different service revision")
        print(profile, data["summary"], data["usage"])
        passed &= data["summary"]["passed"] == len(CASES[profile])
        passed &= data["usage"]["completed"] == data["usage"]["requests"]
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
