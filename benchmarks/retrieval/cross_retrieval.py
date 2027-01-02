"""Run the real KnowledgeBase twice per question or audit its per-document rank archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from benchmarks.retrieval import hybrid_benchmark as base
from benchmarks.retrieval import retrieval_profiles as v2
from echomind.retrieval.encoders.bge import BgeEncoder
from echomind.retrieval.encoders.reranker import FILES, BgeReranker, cross_rank, select_sources
from echomind.retrieval.knowledge_base import RANKERS

ARCHIVE = v2.ARCHIVE.parent / "v3"
ARMS = ("before", "distinct", "cross10", "cross30", "blended", "after")
K = 10


def stats(rows):
    changes = base.transitions(rows, "before", "after")
    changes["mcnemar_p"] = v2.exact_mcnemar(changes["corrected"], changes["regressed"])
    return {
        "metrics": {arm: base.score(rows, arm, K) for arm in ARMS},
        "changes": changes,
        "ndcg_paired": base.paired_ndcg(rows, K, "before", "after"),
        "full_lists": {a: sum(len(r[2][a]) == K for r in rows) for a in ARMS},
    }


def verify(data, check_splits=False):
    name = data["dataset"]
    if name not in v2.PROFILES or data["fusion"] != v2.PROFILES[name]:
        raise ValueError("Unexpected retrieval profile")
    reference = json.loads((v2.ARCHIVE / f"{name}_profiles.json").read_bytes())
    if data["digest"] != reference["digest"] or data["reranker"] != FILES["model.safetensors"]:
        raise ValueError("Unknown test split or model")
    if data["encoder"] != reference["model_sha256"] or data["k"] != K:
        raise ValueError("Wrong encoder or cutoff")
    rows = data["rows"]
    if len(rows) != base.EXPECTED_ROWS[name] or (
        check_splits and base.digest(base.questions(name)) != data["digest"]
    ):
        raise ValueError("Incomplete run or changed queries")
    for row, old in zip(rows, reference["rows"], strict=True):
        if row[:2] != old[:2] or set(row[2]) != set(ARMS):
            raise ValueError("Unexpected query order, judgments or ablation")
        if not all(isinstance(doc, str) and doc for hits in row[2].values() for doc in hits):
            raise ValueError("Invalid source")
    if data["timing"] != v2.timing(data["latency_us"], len(rows)):
        raise ValueError("Inconsistent timing")
    if data["summary"] != stats(rows):
        raise ValueError("Metrics disagree with ranks")
    if data["matching_v2"] != sum(
        a[2]["before"] == b[2]["after"] for a, b in zip(rows, reference["rows"], strict=True)
    ):
        raise ValueError("Wrong previous-rank comparison")
    if not set(data["fallbacks"]) <= {row[0] for row in rows}:
        raise ValueError("Unknown fallback ID")
    return data["summary"]


class Observer:
    """Record only this question's inputs and outputs to isolate the ranking stages."""

    def __init__(self, model):
        self.model = model
        self.logits = None
        self.failed = False

    def score(self, query, hits):
        self.failed = True
        self.logits = self.model.score(query, hits)
        self.failed = False
        return self.logits


def compare(kb, query, model, index):
    probe = Observer(model)
    results = {}
    timings = {}
    for arm in ("before", "after") if index % 2 == 0 else ("after", "before"):
        kb.reranker = probe if arm == "after" else None
        start = time.perf_counter_ns()
        hits = kb.search(query, K)
        timings[arm] = (time.perf_counter_ns() - start) // 1000
        results[arm] = base.document_ids(hits, True)
        if arm == "after":
            pool = kb.pool

    candidates = pool.rank(3 * K, RANKERS[kb.fusion])
    if base.document_ids(candidates[:K], True) != results["before"]:
        raise ValueError("The paired first-stage ranking changed")
    variants = {"distinct": select_sources(query, candidates, pool.sources, K)}
    if probe.logits is not None:
        variants["cross10"] = cross_rank(candidates[:K], probe.logits[:K], prior=0)
        variants["cross30"] = cross_rank(candidates, probe.logits, prior=0)
        variants["blended"] = cross_rank(candidates, probe.logits)
        chosen = select_sources(query, variants["blended"], pool.sources, K)
        if base.document_ids(chosen, True) != results["after"]:
            raise ValueError("Final ranking differs from serving")
    for arm in ("distinct", "cross10", "cross30", "blended"):
        results[arm] = base.document_ids(variants.get(arm, candidates)[:K], True)
    return results, timings, probe.failed


def measure(name, bge_dir, reranker_dir, device, output):
    if (name == "ecom") != bool(bge_dir):
        raise ValueError("Use --bge-dir on EcomRetrieval only")
    encoder = BgeEncoder(bge_dir) if bge_dir else None
    reference = json.loads((v2.ARCHIVE / f"{name}_profiles.json").read_bytes())
    cases = base.questions(name)
    if base.digest(cases) != reference["digest"]:
        raise ValueError("Changed queries")
    model = BgeReranker(reranker_dir, device=device)
    rows, failures = [], []
    latency = {"before": [], "after": []}
    profile = v2.PROFILES[name]
    print(name, "opening index", flush=True)
    with v2.open_index(name, profile, encoder) as kb:
        kb.reranker = model
        kb.search("配送时间" if encoder else "savings bank", K)
        for i, (qid, query, gold) in enumerate(cases):
            choices, times, failed = compare(kb, query, model, i)
            rows.append([qid, gold, choices])
            if failed:
                failures.append(qid)
            for arm in latency:
                latency[arm].append(times[arm])
            if (i + 1) % 50 == 0:
                print(name, i + 1, "fallbacks", len(failures), flush=True)
    data = dict(
        dataset=name,
        fusion=profile,
        k=K,
        device=device,
        digest=base.digest(cases),
        encoder=encoder.model_sha if encoder else None,
        reranker=FILES["model.safetensors"],
        driver=hashlib.sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest(),
        matching_v2=sum(
            a[2]["before"] == b[2]["after"] for a, b in zip(rows, reference["rows"], strict=True)
        ),
        fallbacks=failures,
        summary=stats(rows),
        timing=v2.timing(latency, len(rows)),
        latency_us=latency,
        rows=rows,
    )
    verify(data, check_splits=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as stream:
        stream.write(base.serialize(data) + "\n")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=v2.PROFILES)
    parser.add_argument("--bge-dir", type=Path)
    parser.add_argument("--reranker-dir", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-splits", action="store_true")
    args = parser.parse_args()
    if args.output:
        if not args.dataset or not args.reranker_dir or args.output.exists():
            parser.error("Supply a dataset, a reranker directory and a new output path")
        data = measure(args.dataset, args.bge_dir, args.reranker_dir, args.device, args.output)
        print(data["summary"], data["timing"], "fallbacks", len(data["fallbacks"]))
    else:
        for name in [args.dataset] if args.dataset else v2.PROFILES:
            data = json.loads((ARCHIVE / f"{name}.json").read_bytes())
            print(
                name,
                verify(data, args.check_splits),
                data["timing"],
                "fallbacks",
                len(data["fallbacks"]),
            )


if __name__ == "__main__":
    main()
