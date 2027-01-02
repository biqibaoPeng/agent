"""Pair real V3 and V4 KnowledgeBase searches and replay the public, text-free rankings."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from benchmarks.archives import baseline
from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.live_intent_benchmark import save
from benchmarks.retrieval import cross_retrieval as v3
from benchmarks.retrieval import hybrid_benchmark as base
from benchmarks.retrieval import retrieval_profiles as v2
from echomind.retrieval.catalog import models as catalog
from echomind.retrieval.encoders.bge import BgeEncoder
from echomind.retrieval.encoders.e5 import E5Encoder
from echomind.retrieval.encoders.reranker import FILES, BgeReranker, cross_rank, select_sources
from echomind.retrieval.knowledge_base import RANKERS

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = v3.ARCHIVE.parent / "v4"
MODELS = ROOT / "data/models"
K = 10
ARMS = ("before", "after")
STAGES = (*ARMS, "first_stage", "rerank_only", "shallow", "ungrouped")
PROFILES = {"ecom": "catalog", "fiqa": "passage"}
SEED = 20261230


def pilot_ids(rows):
    """Reserve exactly 200 product queries by ID, regardless of result or judgment."""
    return set(
        sorted((r[0] for r in rows), key=lambda s: hashlib.sha256(s.encode()).digest())[:200]
    )


def quality(order, gold):
    ranks = [i for i, key in enumerate(order, 1) if key in gold]
    return (float(1 in ranks), len(ranks) / len(gold), base.ndcg_at(ranks, len(gold), K))


def intervals(rows):
    """Resample paired queries, using the same 10,000 draws for all three metrics."""
    delta = np.asarray(
        [
            np.subtract(quality(pred["after"], gold), quality(pred["before"], gold))
            for _, gold, pred in rows
        ]
    )
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(100):
        indices = rng.integers(len(rows), size=(100, len(rows)))
        samples.append(delta[indices].mean(axis=1))
    bounds = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    output = {}
    for i, key in enumerate(("hit@1", "recall@10", "ndcg@10")):
        output[key] = dict(
            delta=round(float(delta[:, i].mean()), 8),
            ci95=[round(float(n), 8) for n in bounds[:, i]],
        )
    return output


def stats(rows):
    changes = base.transitions(rows, *ARMS)
    changes["mcnemar_p"] = v2.exact_mcnemar(changes["corrected"], changes["regressed"])
    return dict(
        n=len(rows),
        metrics={arm: base.score(rows, arm, K) for arm in STAGES},
        changes=changes,
        paired=intervals(rows),
        full_lists={a: sum(len(r[2][a]) == K for r in rows) for a in STAGES},
    )


def summary(name, rows):
    result = {"full": stats(rows)}
    if name == "ecom":
        pilot = pilot_ids(rows)
        result["held_out"] = stats([r for r in rows if r[0] not in pilot])
    return result


def fingerprint():
    files = (
        "echomind/lexicon.py",
        "echomind/retrieval/fusion.py",
        "echomind/retrieval/knowledge_base.py",
        "echomind/retrieval/storage.py",
        "echomind/retrieval/keyword.py",
        "echomind/retrieval/keyword_postings.py",
        "echomind/retrieval/encoders/reranker.py",
        "echomind/retrieval/encoders/e5.py",
        "echomind/retrieval/catalog/models.py",
        "echomind/retrieval/encoders/bge.py",
        "echomind/retrieval/encoders/compact_minilm.py",
        "benchmarks/retrieval/retrieval_corpus.py",
        "benchmarks/retrieval/hybrid_benchmark.py",
        "benchmarks/retrieval/retrieval_profiles.py",
        "benchmarks/retrieval/cross_retrieval.py",
        "benchmarks/retrieval/rag_revision.py",
    )
    return {file: file_hash(ROOT / file) for file in files}


def metadata(name, reference):
    encoder = catalog.CatalogEncoder.model_sha if name == "ecom" else E5Encoder.model_sha
    reranker = (
        catalog.FILES[catalog.RERANKER]["pytorch_model.bin"]
        if name == "ecom"
        else FILES["model.safetensors"]
    )
    return dict(
        dataset=name,
        k=K,
        digest=reference["digest"],
        fusion=[v2.PROFILES[name], PROFILES[name]],
        encoder=[reference["encoder"], encoder],
        reranker=[reference["reranker"], reranker],
    )


def read_reference(name):
    require(name in PROFILES, "Unknown dataset")
    return json.loads((v3.ARCHIVE / f"{name}.json").read_bytes())


def validate_partial(data, reference):
    n = len(data["rows"])
    require(n <= len(reference["rows"]), "Excess questions")
    for row, old in zip(data["rows"], reference["rows"][:n], strict=True):
        require(
            len(row) == 3 and row[:2] == old[:2] and set(row[2]) == set(STAGES),
            "Changed order, labels or stages",
        )
        for ids in row[2].values():
            require(
                isinstance(ids, list)
                and len(ids) <= K
                and all(isinstance(doc, str) and doc.isascii() and doc.isdecimal() for doc in ids)
                and len(ids) == len(set(ids)),
                "Invalid document ranks",
            )
    require(set(data["fallbacks"]) == set(ARMS), "Missing fallback counts")
    ids = {r[0] for r in data["rows"]}
    for failures in data["fallbacks"].values():
        require(
            isinstance(failures, list)
            and set(failures) <= ids
            and len(set(failures)) == len(failures),
            "Invalid fallback IDs",
        )
    if n:
        v2.timing(data["latency_us"], n)


def verify(data, *, check_splits=False, check_code=False):
    name = data["dataset"]
    reference = read_reference(name)
    expected = metadata(name, reference)
    require(all(data[k] == v for k, v in expected.items()), "Wrong index, model or dataset")
    require(data["device"] in {"cuda", "cpu"}, "Bad device")
    require(
        set(data["code"]) in (set(fingerprint()), set(baseline.group("v4/fiqa")))
        and all(
            isinstance(d, str) and len(d) == 64 and all(c in "0123456789abcdef" for c in d)
            for d in data["code"].values()
        ),
        "Missing code fingerprints",
    )
    if check_code:
        require(data["code"] == fingerprint(), "Changed retrieval code")
    if check_splits:
        require(base.digest(base.questions(name)) == data["digest"], "Changed public split")
    rows = data["rows"]
    require(len(rows) == base.EXPECTED_ROWS[name], "Incomplete paired run")
    validate_partial(data, reference)
    require(data["timing"] == v2.timing(data["latency_us"], len(rows)), "Inconsistent timing")
    require(data["matching_v3"] == matching(rows, reference), "Incorrect historical comparison")
    require(data["summary"] == summary(name, rows), "Metrics disagree with rankings")
    return data["summary"]


def matching(rows, reference):
    return sum(
        row[2]["before"] == old[2]["after"]
        for row, old in zip(rows, reference["rows"], strict=True)
    )


def ablate(kb, query, probe, answer):
    """Reuse actual first-stage hits and model outputs. No extra scoring or label access."""
    pool = kb.pool
    hits = pool.rank(kb.rank_depth(K), RANKERS[kb.fusion])

    def choose(items):
        return base.document_ids(select_sources(query, items, pool.sources, K), True)

    raw = base.document_ids(hits[:K], True)
    result = dict(first_stage=raw, rerank_only=raw, shallow=raw, ungrouped=raw)
    if probe.logits is None:
        require(answer == raw, "Unexpected fallback order")
        return result

    def ranked(depth, prior, sources=None):
        return choose(cross_rank(hits[:depth], probe.logits[:depth], prior=prior, sources=sources))

    result["rerank_only"] = ranked(len(hits), 0)
    sources = pool.sources if kb.fusion == "passage" else None
    result["shallow"] = ranked(30, kb.rank_prior(), sources)
    result["ungrouped"] = ranked(len(hits), kb.rank_prior())
    require(ranked(len(hits), kb.rank_prior(), sources) == answer, "Inconsistent serving result")
    return result


def compare(stores, models, query, index):
    order = ARMS if index % 2 == 0 else ARMS[::-1]
    result, times, failed = {}, {}, {}
    for arm in order:
        store = stores[arm]
        probe = v3.Observer(models[arm])
        store.reranker = probe
        start = time.perf_counter_ns()
        hits = store.search(query, K)
        times[arm] = (time.perf_counter_ns() - start) // 1000
        result[arm] = base.document_ids(hits, True)
        failed[arm] = probe.failed
        if arm == "after":
            result.update(ablate(store, query.strip(), probe, result[arm]))
    return result, times, failed


def measure(name, models_dir, bge_dir, device, output):
    require(
        output.resolve()
        not in [
            (path / f"{key}.json").resolve() for path in (ARCHIVE, v3.ARCHIVE) for key in PROFILES
        ],
        "Use a new checkpoint",
    )
    reference = read_reference(name)
    cases = base.questions(name)
    require(base.digest(cases) == reference["digest"], "Unexpected query split")
    meta = metadata(name, reference) | dict(device=device, code=fingerprint())
    data = meta | dict(latency_us={k: [] for k in ARMS}, fallbacks={k: [] for k in ARMS}, rows=[])
    if output.exists():
        data = json.loads(output.read_bytes())
        require(all(data[k] == v for k, v in meta.items()), "Changed run settings")
        validate_partial(data, reference)
    rows = data["rows"]
    if len(rows) < len(cases):
        prior = BgeEncoder(bge_dir) if name == "ecom" else None
        require(not prior or prior.model_sha == reference["encoder"], "Changed V3 graph")
        cross = BgeReranker(models_dir / "bge-reranker-v2-m3", device=device)
        if name == "ecom":
            encoder = catalog.CatalogEncoder(models_dir / catalog.ENCODER, device=device)
            reranker = catalog.CatalogReranker(models_dir / catalog.RERANKER, device=device)
        else:
            encoder = E5Encoder(models_dir / "multilingual-e5-large-instruct", device=device)
            reranker = cross
        models = {"before": cross, "after": reranker}
        with ExitStack() as stack:
            stores = {}
            for arm, enc, profile in zip(ARMS, (prior, encoder), meta["fusion"], strict=True):
                print("opening", name, arm, profile, flush=True)
                kb = stack.enter_context(v2.open_index(name, profile, enc))
                kb.reranker = models[arm]
                kb.search("保温杯" if name == "ecom" else "savings bank", K)
                stores[arm] = kb
            for i in range(len(rows), len(cases)):
                qid, query, gold = cases[i]
                result, times, failed = compare(stores, models, query, i)
                rows.append([qid, gold, result])
                for arm in ARMS:
                    data["latency_us"][arm].append(times[arm])
                    if failed[arm]:
                        data["fallbacks"][arm].append(qid)
                if len(rows) % 20 == 0 or len(rows) == len(cases):
                    require(fingerprint() == meta["code"], "Retrieval code changed while running")
                    save(output, data)
                    print(
                        name,
                        len(rows),
                        "fallbacks",
                        [len(x) for x in data["fallbacks"].values()],
                        flush=True,
                    )
    data["timing"] = v2.timing(data["latency_us"], len(rows))
    data["matching_v3"] = matching(rows, reference)
    data["summary"] = summary(name, rows)
    verify(data, check_splits=True, check_code=True)
    save(output, data)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=PROFILES)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--models-dir", type=Path, default=MODELS)
    p.add_argument("--bge-dir", type=Path, default=ROOT / "data/benchmarks/rank-v3/bge-zh")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--check-splits", action="store_true")
    p.add_argument("--check-code", action="store_true")
    args = p.parse_args()
    if args.measure and (not args.dataset or not args.output):
        p.error("Use --measure with --dataset and --output")
    if args.output and not args.dataset:
        p.error("Select a dataset for this checkpoint")
    for name in [args.dataset] if args.dataset else PROFILES:
        if args.measure:
            data = measure(name, args.models_dir, args.bge_dir, args.device, args.output)
        else:
            data = json.loads((args.output or ARCHIVE / f"{name}.json").read_bytes())
            require(data["dataset"] == name, "Wrong archive")
            verify(data, check_splits=args.check_splits, check_code=args.check_code)
        for subset, results in data["summary"].items():
            print(name, subset, results["changes"], results["paired"])
        print(data["timing"])


if __name__ == "__main__":
    main()
