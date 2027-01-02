"""Check retrieval shortcut selection on held-out retrieval labels, without generation.

Use existing benchmark indexes, never the application's production collections.
Report selected and deferred populations separately. This is not a test of answer quality.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from benchmarks.retrieval.hybrid_benchmark import INTERNAL, digest, questions, serialize
from benchmarks.retrieval.retrieval_corpus import index_path
from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
from benchmarks.shipping.verify_tau_evidence import require
from echomind.config import ROOT
from echomind.retrieval.knowledge_base import KnowledgeBase
from echomind.retrieval.routing import DIRECT_MARGIN, cheapest_within, original_support
from echomind.retrieval.storage import connect_chroma

ARCHIVE = ROOT / "docs/evidence/routing"
REFERENCE = ROOT / "docs/evidence/rag"
SIZES = {"boundary": 48, "ecom": 1000, "fiqa": 648}


def reference(name):
    record = json.loads((REFERENCE / (name + "_minilm.json")).read_bytes())
    require(record["dataset"] == name and len(record["rows"]) == SIZES[name], "Wrong dataset")
    return record


def split_metrics(items):
    positive = [x for x in items if x[1]]
    negative = [x for x in items if not x[1]]
    return {
        "n": len(items),
        "positive": len(positive),
        "negative": len(negative),
        "hit_1": sum(bool(set(gold) & set(ordered[:1])) for _, gold, ordered in positive),
        # Keep the actual three chunk slots used by /chat, including same-source repeats.
        "hit_3": sum(bool(set(gold) & set(ordered)) for _, gold, ordered in positive),
        "negative_nonempty": sum(bool(ordered) for _, gold, ordered in negative),
    }


def summarize(rows, expected):
    groups = {"selected": [], "deferred": []}
    for (key, hits, support), (qid, gold, _) in zip(rows, expected["rows"], strict=True):
        require(key == qid, "Mismatched public example")
        require(type(support) in {int, float} and 0 <= support <= 1, "Invalid support")
        require(
            isinstance(hits, list) and len(hits) <= 3 and all(isinstance(h, str) for h in hits),
            "Invalid candidate IDs",
        )
        require(bool(hits) or support == 0, "Scored an empty list")
        direct = cheapest_within((support, 1.0), DIRECT_MARGIN) == 0
        groups["selected" if direct else "deferred"].append((key, gold, hits))
    return {k: split_metrics(v) for k, v in groups.items()}


def validate(report, name):
    expected = reference(name)
    require(
        report["dataset"] == name and report["queries_sha256"] == expected["queries_sha256"],
        "Wrong split",
    )
    require(report["margin"] == DIRECT_MARGIN and report["recall_k"] == 5, "Unexpected selector")
    stats = summarize(report["rows"], expected)
    require(report["metrics"] == stats, "Transfer evaluation does not reconcile")
    return stats


def limit_embedding_threads(kb):
    configure_encoder(kb._collection)


def configure_encoder(collection):
    # Use the usual Chroma embedding function with a small CPU thread pool.
    import onnxruntime as ort
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    encoder = collection._embedding_function
    if isinstance(encoder, ONNXMiniLM_L6_V2):
        model = encoder.DOWNLOAD_PATH / encoder.EXTRACTED_FOLDER_NAME / "model.onnx"
        if model.is_file():
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            encoder.model = ort.InferenceSession(
                str(model), sess_options=options, providers=["CPUExecutionProvider"]
            )


def prepare(name):
    from contextlib import ExitStack

    expected = reference(name)
    cases = questions(name)
    require(digest(cases) == expected["queries_sha256"], "New query set")
    rows = []
    with ExitStack() as stack:
        if name == "boundary":
            db = stack.enter_context(isolated_chroma())
        else:
            path = index_path(name, False)
            require(
                json.loads((path / "complete.json").read_bytes()) == expected["index"],
                "Index changed",
            )
            require(
                (path / "chroma.sqlite3").is_file() and any(path.glob("*/header.bin")), "No HNSW"
            )
            db = connect_chroma("", 0, path)
            require(
                db.get_collection("knowledge_base").count() == expected["index"]["chunks"],
                "Wrong size",
            )
        kb = KnowledgeBase(client=db, local=False)
        stack.callback(kb.close)
        limit_embedding_threads(kb)
        for key, text, _ in cases:
            docs = kb.search(text, 5)
            score = original_support(text, docs)
            ids = [
                x["title"] if name == "boundary" else x["id"].rsplit(":", 1)[0] for x in docs[:3]
            ]
            rows.append([key, ids, score])
            if len(rows) % 100 == 0:
                print(name, len(rows), "/", len(cases), flush=True)
    return {
        "dataset": name,
        "queries_sha256": expected["queries_sha256"],
        "recall_k": 5,
        "margin": DIRECT_MARGIN,
        "metrics": summarize(rows, expected),
        "rows": rows,
    }


async def compare_tools(kb, cases):
    """Exhaust the optional budget before rewrite. No provider is configured or invoked."""
    from echomind.tools.knowledge import knowledge_tool
    from echomind.tools.manager import ToolManager

    baseline = ToolManager("")
    # The registry only probes with a client. An expired deadline must prevent
    # any attempt to use it, including on an empty or an ambiguous recall.
    candidate = ToolManager("", client=object())
    for manager in (baseline, candidate):
        manager.register(knowledge_tool(kb, require_calibration=True))
    require(kb.calibrated_corpus(), "Unknown seed corpus")
    direct = top3 = rejected = correct = 0
    tool = "knowledge_search"
    for key, query, gold in cases:
        baseline.invalidate()
        candidate.invalidate()
        reference_reply = await baseline.search_with_rewrite(tool, query, 3)
        paths = []
        for _ in range(2):
            result = await candidate.search_with_rewrite(
                tool,
                query,
                3,
                probe_original=True,
                optional_until=asyncio.get_running_loop().time() - 1,
            )
            require(
                reference_reply.success and result.success and reference_reply.data == result.data,
                f"Candidate drift {key}",
            )
            require(result.direct == (result.budget_stage is None), f"Unexpected fallback {key}")
            paths.append(result.direct)
        require(paths[0] == paths[1], "Cache changed the route")
        direct += result.direct
        titles = [r["title"] for r in result.data]
        top3 += bool(set(gold) & set(titles))
        rejected += not gold and not titles
        correct += result.direct and titles[0] in gold
    stats = candidate.get_stats()[tool]
    require(stats["total"] == stats["cache_hits"] == len(cases), "Repeated original lookup")
    return dict(
        n=len(cases),
        top3=top3,
        rejected=rejected,
        direct=direct,
        correct_direct=correct,
        cache_hits=stats["cache_hits"],
    )


async def check_tools():
    with isolated_chroma() as db:
        kb = KnowledgeBase(client=db, local=False)
        try:
            limit_embedding_threads(kb)
            for name in INTERNAL:
                measured = await compare_tools(kb, questions(name))
                print(name, measured, flush=True)
                if name == "regression":
                    require(
                        measured["top3"] == 300 and measured["rejected"] == 40,
                        "Retrieval regression",
                    )
                    require(measured["direct"] == measured["correct_direct"], "Unreliable shortcut")
        finally:
            kb.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check-tools",
        action="store_true",
        help="Compare cold and cached results on 425 local cases with the rewrite deadline expired",
    )
    group.add_argument(
        "--build", type=Path, help="New or existing scratch directory for measurements"
    )
    parser.add_argument("--folder", type=Path, default=ARCHIVE)
    parser.add_argument("--suite", action="append", choices=SIZES)
    args = parser.parse_args()
    if args.check_tools:
        if args.suite:
            parser.error("--check-tools checks all local suites")
        asyncio.run(check_tools())
        return
    for name in args.suite or SIZES:
        path = (args.build or args.folder) / f"transfer_{name}.json"
        if args.build:
            path.parent.mkdir(exist_ok=True, parents=True)
            if path.exists():
                parser.error(f"Output already exists: {path}")
            report = prepare(name)
            validate(report, name)
            path.write_text(serialize(report) + "\n", encoding="utf8")
        print(name, validate(json.loads(path.read_bytes()), name), flush=True)


if __name__ == "__main__":
    main()
