"""Repeat the same authenticated /chat probes on two source revisions, with cold caches.

Run once per revision using this same driver. Only --live contacts the provider.
Keep replies in the ignored local journal. The archive has hashes and scored fields.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import secrets
import tempfile
from collections import Counter
from contextlib import AsyncExitStack
from pathlib import Path

import httpx

from api.factory import create_app
from benchmarks.grounding import evidence_benchmark as evidence
from benchmarks.memory import benchmark_memory as memory
from benchmarks.memory.memory_reference import require, sha
from benchmarks.routing import benchmark_routing as routing
from benchmarks.routing.audit_route_transfer import configure_encoder
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.config import Settings

ARCHIVE = Path(__file__).resolve().parents[2] / "docs/evidence"
SUITES = ("policy", "memory")
# Trigger the real post-ingestion path without changing an answer or adding a
# source for an unsupported operation. No production records are imported.
EXTRA_ARTICLE = {
    "title": "展厅参观指南",
    "content": "参观展厅前请到接待台领取访客证，结束后请将访客证归还接待台。",
}


def cases(suite):
    if suite == "policy":
        return [c for c in evidence.load_cases("boundary") if c["abstain"]] + routing.cases_for(
            "unseen"
        )
    if suite == "memory":
        return memory.cases()
    raise ValueError("Unknown service test")


def kind(case):
    if "kind" in case:
        return case["kind"]
    if case["id"].startswith("boundary-"):
        return "boundary_missing"
    return "missing" if case["abstain"] else "supported"


def evaluate(case, row):
    if "kind" in case:
        from benchmarks.memory.verify_memory import strict

        return strict({"temporal": row}, "temporal")
    good = (
        row["abstained"] and not row["sources"]
        if case["abstain"]
        else not row["abstained"] and row["fact"] and row["expected_source"]
    )
    return (
        good
        and row["mode"] == "live"
        and not row["degraded"]
        and not row["escalated"]
        and not row["usage"]["writes"]
        and row["usage"]["requests"] == row["usage"]["completed"]
    )


def project(case, local):
    row = dict(local)
    review = row.pop("review")
    require(sha(review) == row["answer_sha256"], "Answer checksum changed")
    if "kind" in case:
        background = row.pop("background")
        row.update(memory.grade(case, review, background), context_sha256=sha(background))
        for k in ("abstained", "fact", "expected_source"):
            row.pop(k)
    else:
        require(
            all(
                row[k] == v
                for k, v in evidence.evaluate_answer(case, review, row["sources"], None).items()
            ),
            "Answer check changed",
        )
    return dict(id=case["id"], kind=kind(case), passed=evaluate(case, row), **row)


def summary(data):
    inputs = cases(data["suite"])
    require(data["dataset"] == evidence.digest(inputs), "Different cases")
    rows = data["rows"]
    require(len(inputs) == len(rows), "Incomplete runs")
    counts = Counter()
    passed = Counter()
    totals = Counter()
    phases = Counter()
    for case, row in zip(inputs, rows, strict=True):
        require((case["id"], kind(case)) == (row["id"], row["kind"]), "Wrong order")
        require(
            "review" not in row and "background" not in row and "question" not in row,
            "Unexpected raw text",
        )
        require(row["passed"] is evaluate(case, row), "Incorrect score")
        usage = row["usage"]
        steps = row["steps"]
        require(
            len(steps) == usage["requests"]
            and sum(t["completed"] for t in steps) == usage["completed"],
            "Invalid usage",
        )
        require(
            usage["requests"] >= usage["completed"] >= usage["reported_requests"] >= 0,
            "Invalid completion count",
        )
        phases.update(t["phase"] for t in steps)
        counts[row["kind"]] += 1
        passed[row["kind"]] += row["passed"]
        totals.update(usage)
    return dict(
        total=len(rows),
        passed=sum(passed.values()),
        groups={k: [passed[k], n] for k, n in counts.items()},
        errors=sum(r["degraded"] for r in rows),
        leaks=sum(r.get("leak", False) for r in rows),
        conflicts=sum(r.get("conflict", False) for r in rows),
        usage=dict(totals),
        phases=dict(phases),
    )


async def run(suite, folder, *, expanded=False, bank=None, reranker_dir=None, device="cpu"):
    inputs = cases(suite)
    folder.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=folder.resolve())))
        users = {f"probe-{i}": secrets.token_hex(24) for i in range(len(inputs))}
        config = settings_for_run(tmp, True).model_copy(
            update=dict(
                users=users,
                monitor_interval=3600,
                enable_profiles=False,
                chat_timeout=Settings.model_fields["chat_timeout"].default,
                memory_retrieval="temporal",
                retrieval_routing="auto",
                knowledge_fusion="confidence",
                intent_strategy="retrieval",
                evidence_policy="verified",
                intent_support_path=bank,
                knowledge_reranker_dir=reranker_dir,
                knowledge_reranker_device=device,
            )
        )
        db = stack.enter_context(isolated_chroma())
        client = memory.ContextClient(api_key=config.api_key, base_url=config.base_url)
        stack.push_async_callback(client.close)
        app = create_app(config, client=client, chroma_client=db)
        await stack.enter_async_context(app.router.lifespan_context(app))
        runtime = app.state.runtime
        require(
            runtime.kb.calibrated_corpus() and config.adaptive_retrieval,
            "Expected the bundled policy corpus",
        )
        for collection in [runtime.kb._collection, runtime.memory._episodic]:
            configure_encoder(collection)
        if expanded:
            result = await runtime.ingest([EXTRA_ARTICLE])
            require(
                result["added_chunks"] == 1 and not runtime.kb.calibrated_corpus(), "Wrong corpus"
            )
            require(runtime.kb.ranking_enabled() == bool(reranker_dir), "Wrong ranking mode")
            require((runtime.intent_support is not None) == bool(bank), "Wrong intent mode")
        if suite == "memory":
            await asyncio.to_thread(memory.seed, runtime.memory._episodic, inputs, "probe")
        http = await stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
            )
        )
        services = ({"probe": (http, users)}, {"probe": client}, {"probe": runtime})
        meta = dict(
            suite=suite,
            dataset=evidence.digest(inputs),
            model=config.model,
            driver=sha(Path(__file__).read_text(encoding="utf8")),
            code=experiment_digest(),
        )
        if expanded:
            from echomind.retrieval.encoders.reranker import FILES

            meta.update(
                expanded=evidence.digest([EXTRA_ARTICLE]),
                bank=hashlib.sha256(bank.read_bytes()).hexdigest() if bank else None,
                reranker=FILES["model.safetensors"] if reranker_dir else None,
                device=device if reranker_dir else None,
            )
        signature = evidence.digest([meta, config.base_url])
        rows = []
        for i, case in enumerate(inputs):
            cache = folder / f"{i:03d}.json"
            key = [signature, i]
            if not cache.is_file():
                require(experiment_digest() == meta["code"], "Source changed")
                client.history = ""
                prompt = (
                    case
                    if suite == "policy"
                    else dict(question=case["question"], title="", pattern="", abstain=True)
                )
                reply = await routing.one(services, "probe", i, prompt)
                if suite == "memory":
                    reply["background"] = client.history
                temp = cache.with_suffix(".pending")
                temp.write_text(json.dumps([key, reply], ensure_ascii=False), encoding="utf8")
                temp.replace(cache)
            tag, local = json.loads(cache.read_bytes())
            require(tag == key, "Different benchmark, provider or source")
            row = project(case, local)
            rows.append(row)
            print(i + 1, row["id"], row["passed"], row["usage"]["requests"], flush=True)
            if len(rows) >= 3 and all(
                r["usage"]["requests"] and not r["usage"]["completed"] for r in rows[-3:]
            ):
                raise RuntimeError("Three failed turns recorded")
        require(experiment_digest() == meta["code"], "Source changed")
        data = meta | dict(rows=rows)
        data["summary"] = summary(data)
        (folder / "result.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8"
        )
        print(data["summary"], flush=True)


def verify(pair):
    before, after = pair["before"], pair["after"]
    require(
        all(before[k] == after[k] for k in ("model", "dataset", "driver", "suite")),
        "Incompatible runs",
    )
    if "expanded" in before or "expanded" in after:
        from echomind.retrieval.encoders.reranker import FILES

        require(
            before["expanded"] == after["expanded"] == evidence.digest([EXTRA_ARTICLE])
            and before["suite"] == "policy"
            and before["code"] == after["code"]
            and before["bank"] is None
            and before["reranker"] is None
            and after["bank"]
            and after["reranker"] == FILES["model.safetensors"],
            "Incompatible expanded policy runs",
        )
    for d in (before, after):
        require(d["summary"] == summary(d), "Different service scores")
    pairs = list(zip(before["rows"], after["rows"], strict=True))
    return {
        "corrected": [a["id"] for a, b in pairs if not a["passed"] and b["passed"]],
        "regressed": [a["id"] for a, b in pairs if a["passed"] and not b["passed"]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--folder", type=Path)
    parser.add_argument(
        "--expanded", action="store_true", help="Use the seven-article policy audit"
    )
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--reranker-dir", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    args = parser.parse_args()
    if args.expanded and args.suite != "policy":
        parser.error("Use --expanded with policy")
    if (args.bank or args.reranker_dir) and not (
        args.live and args.expanded and args.bank and args.reranker_dir
    ):
        parser.error("Specify both --bank and --reranker-dir with --expanded --live")
    if args.live:
        if not args.folder:
            parser.error("Provide an isolated local journal folder")
        asyncio.run(
            run(
                args.suite,
                args.folder,
                expanded=args.expanded,
                bank=args.bank,
                reranker_dir=args.reranker_dir,
                device=args.device,
            )
        )
    else:
        file = "rag/v3/chat.json" if args.expanded else f"service_{args.suite}.json"
        pair = json.loads((ARCHIVE / file).read_bytes())
        print(verify(pair))
        for arm in ("before", "after"):
            print(arm, pair[arm]["summary"])
