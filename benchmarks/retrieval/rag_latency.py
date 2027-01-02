"""Alternating V4/V5 searches. Default mode re-scores the paired public archives offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.live_intent_benchmark import now, save
from benchmarks.retrieval import rag_revision as v4
from benchmarks.retrieval.rag_revision import ARMS, MODELS, PROFILES, ROOT, K, base, catalog, v2, v3
from echomind.retrieval.encoders.e5 import E5Encoder
from echomind.retrieval.encoders.reranker import BgeReranker, cross_rank, select_sources
from echomind.retrieval.knowledge_base import RANKERS

ARCHIVE = v4.ARCHIVE.parent / "v5"
SEED = 20261231
HOST = "optimized_recall"
STAGES = ("before", HOST, "after")
# Balance every position. Even-indexed pairs run the old path before the full
# optimization, odd-indexed pairs run it second relative to the optimization.
ORDERS = (
    ("before", HOST, "after"),
    ("after", HOST, "before"),
    (HOST, "before", "after"),
    (HOST, "after", "before"),
    ("before", "after", HOST),
    ("after", "before", HOST),
)


def sources():
    return v4.fingerprint() | {
        path: file_hash(ROOT / path)
        for path in (
            "benchmarks/retrieval/rag_latency.py",
            "echomind/retrieval/keyword_postings.py",
        )
    }


def reference(name):
    require(name in PROFILES, "Unknown corpus")
    return json.loads((v4.ARCHIVE / f"{name}.json").read_bytes())


def metadata(ref):
    return dict(
        dataset=ref["dataset"],
        digest=ref["digest"],
        k=K,
        fusion=ref["fusion"][1],
        encoder=ref["encoder"][1],
        reranker=ref["reranker"][1],
        orders=[list(order) for order in ORDERS],
    )


def stage_timings(times, n):
    require(set(times) == set(STAGES), "Missing latency arm")
    summary = v2.timing({arm: times[arm] for arm in ARMS}, n)
    mid = times[HOST]
    require(len(mid) == n and all(type(t) is int and t > 0 for t in mid), "Invalid recall times")
    summary[HOST] = {f"p{p}_ms": round(float(np.percentile(mid, p)) / 1000, 3) for p in (50, 95)}
    for arm in STAGES:
        summary[arm]["mean_ms"] = round(float(np.mean(times[arm])) / 1000, 3)
    return summary


def timing(times, n):
    summary = stage_timings(times, n)
    a, b = [np.asarray(times[k], np.float64) for k in ARMS]
    require(n > 0 and min(a.min(), b.min()) > 0, "Missing observation")
    rng = np.random.default_rng(SEED)
    # Resample before/after measurements together. Also report both order strata
    # so the second search cannot silently get all the benefit from warmed pages.
    ratio = []
    for _ in range(100):
        idx = rng.integers(0, n, size=(100, n))
        ratio.extend(100 * (1 - np.median(b[idx], axis=1) / np.median(a[idx], axis=1)))
    return summary | {
        "faster": int((b < a).sum()),
        "ties": int((b == a).sum()),
        "p50_reduction_ci95_pct": np.percentile(ratio, [2.5, 97.5]).round(3).tolist(),
        "by_first_arm": {
            arm: {
                "pairs": len(a[i::2]),
                "p50_reduction_pct": round(
                    100 * (1 - float(np.median(b[i::2]) / np.median(a[i::2]))), 3
                ),
            }
            for i, arm in enumerate(ARMS)
            if n > i
        },
    }


def validate(data, ref, *, partial=False):
    n = len(data["rows"])
    require(all(data.get(k) == v for k, v in metadata(ref).items()), "Wrong model or dataset")
    require(
        n <= len(ref["rows"]) and (partial or n == base.EXPECTED_ROWS[ref["dataset"]]),
        "Incomplete run",
    )
    require(data["device"] in {"cpu", "cuda"}, "Unknown device")
    require(
        set(data["proofs"]) == set(STAGES)
        and all(
            len(proofs) == n
            and all(
                isinstance(d, str) and len(d) == 64 and set(d) <= set("0123456789abcdef")
                for d in proofs
            )
            for proofs in data["proofs"].values()
        ),
        "Invalid inference digests",
    )
    require(
        data["proofs"]["before"] == data["proofs"][HOST] == data["proofs"]["after"],
        "Changed scores or candidates",
    )
    require(data["fallbacks"] == {arm: [] for arm in STAGES}, "Reranker fallback")
    for row, old in zip(data["rows"], ref["rows"][:n], strict=True):
        require(
            len(row) == 3 and row[:2] == old[:2] and set(row[2]) == set(STAGES), "Changed judgments"
        )
        before, after = (row[2][k] for k in ARMS)
        require(
            isinstance(before, list)
            and before == row[2][HOST] == after
            and len(before) <= K
            and all(isinstance(x, str) and x.isascii() and x.isdecimal() for x in before)
            and len(before) == len(set(before)),
            "Changed or invalid top ten",
        )
    if n:
        stage_timings(data["latency_us"], n)


def summary(data, *, check_splits=False, check_code=False):
    name = data["dataset"]
    ref = reference(name)
    validate(data, ref)
    if check_splits:
        require(base.digest(base.questions(name)) == ref["digest"], "Public split changed")
    if check_code:
        require(data["code"] == sources(), "Retrieval code changed")
    rows = data["rows"]

    def scores(items):
        return {arm: base.score(items, arm, K) for arm in STAGES}

    report = {
        "n": len(rows),
        "scores": scores(rows),
        "timing": timing(data["latency_us"], len(rows)),
        "same_top10": sum(r[2]["before"] == r[2]["after"] for r in rows),
        "same_as_archive": sum(
            r[2]["before"] == old[2]["after"] for r, old in zip(rows, ref["rows"], strict=True)
        ),
        "archived_scores": base.score(ref["rows"], "after", K),
    }
    if name == "ecom":
        pilot = v4.pilot_ids(rows)
        report["held_out"] = scores([r for r in rows if r[0] not in pilot])
    return report


def proof(kb, probe, query, hits):
    # Outside the timed window. Recompute the selection from the observed pool
    # and actual logits to detect even a silent fallback after successful scoring.
    pool = kb.pool
    inputs = pool.rank(kb.rank_depth(K), RANKERS[kb.fusion])
    if len(inputs) >= 2:
        require(not probe.failed and probe.logits is not None, "No neural ranking")
        ranked = cross_rank(
            inputs,
            probe.logits,
            prior=kb.rank_prior(),
            sources=pool.sources if kb.fusion == "passage" else None,
        )
        require(select_sources(query.strip(), ranked, pool.sources, K) == hits, "Ranking fell back")

    def pairs(docs):
        return [(x["id"], x["score"]) for x in docs]

    payload = [
        list(pool.lexical.items()),
        list(pool.dense.items()),
        pairs(inputs),
        probe.logits,
        pairs(hits),
    ]
    return hashlib.sha256(json.dumps(payload, allow_nan=False).encode()).hexdigest()


def compare(kb, model, query, index):
    results, times, proofs = {}, {}, {}
    for arm in ORDERS[index % len(ORDERS)]:
        kb.fast_search = arm != "before"
        model.fast_search = arm == "after"
        probe = v3.Observer(model)
        kb.reranker = probe
        start = time.perf_counter_ns()
        hits = kb.search(query, K)
        times[arm] = (time.perf_counter_ns() - start) // 1000
        results[arm] = base.document_ids(hits, True)
        proofs[arm] = proof(kb, probe, query, hits)
    require(
        results["before"] == results[HOST] == results["after"], f"Top ten changed on pair {index}"
    )
    require(
        proofs["before"] == proofs[HOST] == proofs["after"],
        f"Candidate scores changed on pair {index}",
    )
    return results, times, proofs


def measure(name, device, path, models):
    import chromadb
    import torch

    require((ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch checkpoint")
    ref = reference(name)
    cases = base.questions(name)
    require(base.digest(cases) == ref["digest"], "Changed queries")
    meta = metadata(ref) | {
        "code": sources(),
        "device": device,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "",
        "torch": str(torch.__version__),
        "chroma": chromadb.__version__,
        "numpy": np.__version__,
    }
    data = meta | {
        "started": now(),
        "rows": [],
        **{key: {arm: [] for arm in STAGES} for key in ("proofs", "latency_us", "fallbacks")},
    }
    if path.exists():
        data = json.loads(path.read_bytes())
        require(all(data[k] == v for k, v in meta.items()), "Changed benchmark settings")
        validate(data, ref, partial=True)
    rows = data["rows"]
    if len(rows) < len(cases):
        if name == "ecom":
            encoder = catalog.CatalogEncoder(models / catalog.ENCODER, device=device)
            model = catalog.CatalogReranker(models / catalog.RERANKER, device=device)
        else:
            encoder = E5Encoder(models / "multilingual-e5-large-instruct", device=device)
            model = BgeReranker(models / "bge-reranker-v2-m3", device=device)
        print("opening", name, meta["fusion"], flush=True)
        with v2.open_index(name, meta["fusion"], encoder) as kb:
            require(
                (kb._keywords._postings is not None) == (name == "fiqa"), "Unexpected BM25 backend"
            )
            for i in range(len(ORDERS)):
                compare(kb, model, "保温杯" if name == "ecom" else "savings bank", i)
            for i in range(len(rows), len(cases)):
                qid, query, gold = cases[i]
                result, times, proofs = compare(kb, model, query, i)
                rows.append([qid, gold, result])
                for arm in STAGES:
                    data["proofs"][arm].append(proofs[arm])
                    data["latency_us"][arm].append(times[arm])
                if len(rows) % 20 == 0 or len(rows) == len(cases):
                    require(sources() == meta["code"], "Changed code during benchmark")
                    data["updated"] = now()
                    save(path, data)
                    print(name, len(rows), stage_timings(data["latency_us"], len(rows)), flush=True)
    data["summary"] = summary(data)
    save(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", choices=PROFILES)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--check-splits", action="store_true")
    parser.add_argument("--check-code", action="store_true")
    args = parser.parse_args()
    if args.measure:
        if not args.report:
            parser.error("Use --report for a resumable output file")
        measure(args.measure, args.device, args.report, args.models)
    paths = [args.report] if args.report else [ARCHIVE / f"{name}.json" for name in PROFILES]
    for path in paths:
        data = json.loads(path.read_bytes())
        report = summary(data, check_splits=args.check_splits, check_code=args.check_code)
        require(data["summary"] == report, "Archived results disagree")
        print(data["dataset"], report)


if __name__ == "__main__":
    main()
