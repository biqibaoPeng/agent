"""Paired V6/current public retrieval. Persist rankings and coverage, never raw text."""

from __future__ import annotations

import argparse
import json
import platform
import re
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.live_intent_benchmark import now, save
from benchmarks.retrieval import retrieval_quality as legacy
from benchmarks.retrieval.rag_latency import ARMS, MODELS, ROOT, K, base, catalog, v2, v4
from echomind.retrieval.catalog.identifiers import CatalogIdentifiers
from echomind.retrieval.catalog.products import ProductKnowledgeBase
from echomind.retrieval.encoders.e5 import E5Encoder
from echomind.retrieval.encoders.reranker import BgeReranker
from echomind.retrieval.passages.candidates import AnswerPassages
from echomind.retrieval.passages.factory import open_passages
from echomind.retrieval.passages.ranking import SLATE, shortlist

ARCHIVE = legacy.ARCHIVE.parent / "v7"
BASELINES = {
    "fiqa": "cc875d847b42c0752f7fd32ab388569405da1a35201b763726880dfb4e93bee7",
    "fiqa_dev": "cdb83a10789eeb07580fe0d1165e2cc8e821dd8695b05aff3427f7cff3ec8971",
    "ecom": "34719a2a8a6e5a404711c52d61daeedbcac0a7d08456f6df99f17431564d5ef6",
}
STAGES = ("union", "anchor", "eligible", "scored", "top10", "top1")


def sources(name):
    files = ["benchmarks/ranking/answer_quality.py"]
    if name == "fiqa":
        files.extend(
            ["echomind/retrieval/passages/ranking.py", "echomind/retrieval/passages/candidates.py"]
        )
    else:
        files.append("echomind/retrieval/catalog/identifiers.py")
    return legacy.sources(name) | {p: file_hash(ROOT / p) for p in files}


def reference(key):
    path = legacy.ARCHIVE / f"{key}.json"
    require(key in BASELINES and file_hash(path) == BASELINES[key], "Changed V6 reference")
    return json.loads(path.read_bytes())


def questions(key):
    return legacy.dev.development() if key == "fiqa_dev" else base.questions(key)


def stats(rows):
    """A hit means at least one. Macro recall is the mean fraction of all answers retrieved."""
    result = legacy.stats(rows)
    matrix = np.array(
        [[bool(set(p[a]).intersection(gold)) for a in ARMS] for _, gold, p in rows], dtype=int
    )
    for i, a in enumerate(ARMS):
        result["metrics"][a].update(
            {
                "hit@10": round(float(matrix[:, i].mean()), 8),
                "first": sum(p[a][:1] != [] and p[a][0] in gold for _, gold, p in rows),
                "any": int(matrix[:, i].sum()),
                "positives": sum(len(set(p[a]).intersection(g)) for _, g, p in rows),
            }
        )
    diff = matrix[:, 1] - matrix[:, 0]
    gained, lost = int(sum(diff == 1)), int(sum(diff == -1))
    rng = np.random.default_rng(v4.SEED)
    resampled = np.concatenate(
        [diff[rng.integers(len(rows), size=(100, len(rows)))].mean(axis=1) for _ in range(100)]
    )
    result["paired"]["hit@10"] = {
        "delta": round(float(diff.mean()), 8),
        "ci95": [round(float(q), 8) for q in np.quantile(resampled, [0.025, 0.975])],
        "corrected": gained,
        "regressed": lost,
        "mcnemar_p": v2.exact_mcnemar(gained, lost),
    }
    return result


def funnel(rows, stages):
    out = {}
    for arm in ARMS:
        out[arm] = {}
        for i, key in enumerate(STAGES):
            observations = [s[arm][i] for s in stages]
            out[arm][key] = {
                "questions": sum(c > 0 for c in observations),
                "positives": sum(observations),
                "macro_recall": round(
                    sum(c / len(r[1]) for c, r in zip(observations, rows, strict=True)) / len(rows),
                    8,
                ),
            }
    return out


def validate(data, ref, *, partial=False):
    rows = data["rows"]
    n = len(rows)
    require(
        data["reference"] == BASELINES[data["key"]]
        and data["dataset"] == ref["dataset"]
        and data["digest"] == ref["digest"]
        and data["k"] == K
        and data["device"] in {"cuda", "cpu"}
        and data["orders"] == [list(p) for p in legacy.ORDERS]
        and n <= len(ref["rows"])
        and (partial or n == len(ref["rows"]))
        and len(data["stages"]) == len(data["slates"]) == n
        and set(data["work"]) == set(ARMS)
        and all(len(v) == n for v in data["work"].values()),
        "Missing or inconsistent cases",
    )
    if n:
        v2.timing(data["latency_us"], n)
    for i, (qid, gold, pred) in enumerate(rows):
        require([qid, gold] == ref["rows"][i][:2] and set(pred) == set(ARMS), "Changed judgments")
        for a, ids in pred.items():
            require(
                isinstance(ids, list)
                and len(ids) == len(set(ids)) <= K
                and all(isinstance(x, str) and re.fullmatch("[0-9]+", x) for x in ids),
                "Invalid document IDs",
            )
            recalled, scored = data["work"][a][i]
            stage = data["stages"][i][a]
            require(
                type(recalled) is int
                and type(scored) is int
                and len(ids) <= recalled <= (20 if ref["dataset"] == "fiqa" else 100)
                and (scored == 0 if recalled < 2 else len(ids) <= scored <= recalled)
                and len(stage) == len(STAGES)
                and all(type(x) is int and 0 <= x <= len(gold) for x in stage)
                and stage[1] <= stage[2] <= stage[0]
                and stage[2] >= stage[3] >= stage[4] >= stage[5]
                and stage[3] <= max(1, scored)
                and stage[4] == len(set(ids).intersection(gold))
                and stage[5] == int(bool(set(ids[:1]).intersection(gold))),
                "Invalid stage counts",
            )
        slate = data["slates"][i]
        if slate:
            require(
                ref["dataset"] == "fiqa"
                and 2 <= len(slate) <= SLATE
                and all(isinstance(x, str) and re.fullmatch("[0-9]+:[0-9]+", x) for x in slate),
                "Invalid answer candidates",
            )
            parents = [x.split(":")[0] for x in slate]
            require(
                len(set(parents)) == len(parents)
                and parents[:K] == pred["after"]
                and len(set(parents).intersection(gold)) <= data["stages"][i]["after"][2],
                "Changed answer slate",
            )


def summary(data, *, check_code=False, check_splits=False):
    key = data["key"]
    ref = reference(key)
    validate(data, ref)
    if check_code:
        require(data["code"] == sources(ref["dataset"]), "Retrieval implementation changed")
    if check_splits:
        require(base.digest(questions(key)) == ref["digest"], "Different public queries")
        if ref["dataset"] == "fiqa":
            require(
                legacy.passage_index.identity()["sha256"] == legacy.WINDOW_SHA, "Layout changed"
            )
    rows = data["rows"]
    result = {
        "full": stats(rows),
        "stages": funnel(rows, data["stages"]),
        "timing": legacy.timing(data),
        "same_as_archive": sum(
            p["before"] == old[2]["after"] for (_, _, p), old in zip(rows, ref["rows"], strict=True)
        ),
        "same_top10": sum(p["before"] == p["after"] for _, _, p in rows),
        "slates": sum(bool(x) for x in data["slates"]),
    }
    if key == "ecom":
        pilot = v4.pilot_ids(rows)
        result["held_out"] = stats([r for r in rows if r[0] not in pilot])
    return result


class Observed(legacy.ObservedSearch):
    """Observe search without exposing qrels to recall, reranking or slate construction."""

    def __init__(self, kb, model):
        super().__init__(kb, model)
        join = kb._join_candidates

        def record(*args):
            self.pool = join(*args)
            self.anchors = tuple(self.pool.documents)
            return self.pool

        kb._join_candidates = record
        if isinstance(kb, AnswerPassages):
            generate = kb._answer_candidates

            def candidates(query, top_k):
                self.pool_order, parents = generate(query, top_k)
                return self.pool_order, parents

            kb._answer_candidates = candidates

    def recall(self, query, k):
        hits, sources = super().recall(query, k)
        self.first = hits
        return hits, sources

    def score(self, query, hits):
        self.prefix = hits
        return super().score(query, hits)

    def rank(self, *args):
        self.final = super().rank(*args)
        return self.final

    def run(self, query):
        self.pool, self.anchors, self.pool_order = None, (), []
        self.prefix = self.first = self.final = []
        return super().run(query)

    def details(self, gold, ids):
        pool = self.pool
        union = set(pool.lexical) | set(pool.dense) if pool else set()
        eligible = set(pool.documents) if pool else set()
        scored = {h["id"] for h in self.prefix or self.first}
        # A compact catalog lookup can supply a candidate after a primary miss.
        eligible.update(scored)
        union.update(eligible)
        counts = [
            len({key.rsplit(":", 1)[0] for key in batch}.intersection(gold))
            for batch in (union, self.anchors, eligible, scored)
        ]
        counts += [len(set(p).intersection(gold)) for p in (ids, ids[:1])]
        slate = shortlist(self.final, self.pool_order) if len(self.pool_order) >= 2 else []
        return counts, [h["id"] for h in slate]


@contextmanager
def engines(name, device, models):
    if name == "ecom":
        encoder = catalog.CatalogEncoder(models / catalog.ENCODER, device=device)
        model = catalog.CatalogReranker(models / catalog.RERANKER, device=device)
        with (
            v2.open_index(name, "catalog", encoder) as kb,
            closing(
                ProductKnowledgeBase(
                    client=kb.client, encoder=encoder, reranker=model, fusion="catalog"
                )
            ) as old,
            closing(
                CatalogIdentifiers(
                    client=kb.client, encoder=encoder, reranker=model, fusion="catalog"
                )
            ) as current,
        ):
            yield old, current, model
    else:
        encoder = E5Encoder(models / "multilingual-e5-large-instruct", device=device)
        model = BgeReranker(models / "bge-reranker-v2-m3", device=device)
        meta = {"layout": "window", "fusion": "passage", "dataset": "fiqa"}
        with (
            legacy.candidate(None, meta, encoder, model) as old,
            closing(
                open_passages(
                    client=old.client,
                    encoder=encoder,
                    reranker=model,
                    quality=True,
                    fusion="passage",
                    answer_ranking="local",
                )
            ) as current,
        ):
            require(isinstance(current, AnswerPassages), "Incorrect Q&A implementation")
            yield old, current, model


def measure(key, device, path, models):
    import chromadb
    import torch

    require((ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch path")
    ref = reference(key)
    name = ref["dataset"]
    cases = questions(key)
    require(base.digest(cases) == ref["digest"], "Changed public split")
    meta = dict(
        key=key,
        reference=BASELINES[key],
        dataset=name,
        digest=ref["digest"],
        k=K,
        code=sources(name),
        orders=[list(p) for p in legacy.ORDERS],
        device=device,
        python=platform.python_version(),
        gpu=torch.cuda.get_device_name() if device == "cuda" else "",
        torch=str(torch.__version__),
        numpy=np.__version__,
        chroma=chromadb.__version__,
    )
    data = meta | {
        "started": now(),
        "rows": [],
        "stages": [],
        "slates": [],
        **{k: {a: [] for a in ARMS} for k in ("latency_us", "work")},
    }
    if path.exists():
        data = json.loads(path.read_bytes())
        require(all(data[k] == v for k, v in meta.items()), "Changed run")
        validate(data, ref, partial=True)
    rows = data["rows"]
    if len(rows) < len(cases):
        with engines(name, device, models) as (before, after, model):
            require(before._collection.name == after._collection.name, "Different collections")
            searches = {"before": Observed(before, model), "after": Observed(after, model)}
            for order in legacy.ORDERS:
                for a in order:
                    searches[a].run(
                        "运动水壶" if name == "ecom" else "How do bank account fees work?"
                    )
            for i in range(len(rows), len(cases)):
                qid, query, gold = cases[i]
                pair, stages, slate = {}, {}, []
                for a in legacy.ORDERS[i % 2]:
                    ids, us, counters = searches[a].run(query)
                    pair[a] = ids
                    data["latency_us"][a].append(us)
                    data["work"][a].append(counters)
                    stages[a], answers = searches[a].details(gold, ids)
                    if a == "after":
                        slate = answers
                rows.append([qid, gold, pair])
                data["stages"].append(stages)
                data["slates"].append(slate)
                if len(rows) % 40 == 0 or len(rows) == len(cases):
                    require(sources(name) == meta["code"], "Source changed during measurement")
                    data["updated"] = now()
                    validate(data, ref, partial=True)
                    save(path, data)
                    print(key, len(rows), v2.timing(data["latency_us"], len(rows)), flush=True)
    data["summary"] = summary(data, check_code=True)
    save(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=BASELINES)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--check-code", action="store_true")
    parser.add_argument("--check-splits", action="store_true")
    args = parser.parse_args()
    path = args.report or ARCHIVE / f"{args.key}.json"
    if args.measure:
        measure(args.key, args.device, path, args.models)
    data = json.loads(path.read_bytes())
    result = summary(data, check_code=args.check_code, check_splits=args.check_splits)
    require(data["key"] == args.key and result == data["summary"], "Changed report")
    print(args.key, result["full"]["metrics"], result["stages"], result["timing"])


if __name__ == "__main__":
    main()
