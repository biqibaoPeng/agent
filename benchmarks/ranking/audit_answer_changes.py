"""Explain misses from stored IDs. The optional text audit reads the public catalog locally."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.archives import verify_v7_archive as archived
from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.ranking import answer_live as live
from benchmarks.ranking import answer_quality as local
from benchmarks.ranking import verify_answer_reader as citations


def ranks(ids, gold):
    return next((i for i, doc in enumerate(ids, 1) if doc in gold), 0)


def catalog_overlap(source, cases, corpus):
    """Describe lexical ambiguity after ranking. Never use these labels as a search feature."""
    require(
        source["key"] == "ecom" and local.base.digest(cases) == source["digest"], "Wrong catalog"
    )

    def normalize(s):
        return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).casefold())

    def bigrams(s):
        return {s[i : i + 2] for i in range(len(s) - 1)}

    texts = {str(r["_id"]): normalize(r["text"]) for r in corpus}
    groups = {}
    for (qid, query, gold), (key, labels, pred) in zip(cases, source["rows"], strict=True):
        require(qid == key and gold == labels and len(gold) == 1, "Changed catalog judgments")
        kind = ranks(pred["before"], gold)
        group = "first" if kind == 1 else "positions_2_10" if kind else "miss"
        counts = groups.setdefault(group, Counter())
        q, target = normalize(query), texts[gold[0]]
        terms = bigrams(q)
        common = len(terms & bigrams(target))
        counts["n"] += 1
        counts["verbatim"] += bool(q) and q in target
        counts["no_shared_bigram"] += common == 0
        if kind > 1:
            winner = texts[pred["before"][0]]
            counts["first_at_least_as_many_bigrams"] += len(terms & bigrams(winner)) >= common
    return {key: dict(counts) for key, counts in groups.items()}


def explain(source, run, qid):
    """Inspect one public comparison, without reading article text or making a model call."""
    require(source["key"] == "fiqa", "Expected full FiQA")
    rows, _, _ = live.paired(source, run)
    for i, (key, gold, rankings) in enumerate(rows):
        if key != qid:
            continue
        _, status, lookup, vote, _ = run["records"][i]
        slate = [chunk.split(":")[0] for chunk in source["slates"][i]]
        lists = {
            "v6": rankings["before"],
            "local": rankings["local"],
            "slate": slate,
            "raw": rankings["raw"],
            "final": rankings["after"],
        }
        return {
            "query_id": key,
            "judged": gold,
            "status": status,
            "first_relevant": {k: ranks(v, gold) or None for k, v in lists.items()},
            "final": rankings["after"],
            "lookup_ms": lookup / 1000 if slate else None,
            "vote_ms": vote / 1000 if slate else None,
        }
    raise ValueError("Unknown FiQA question ID")


def compare(rows, left, right):
    outcome = Counter()
    for _, gold, p in rows:
        old, new = ranks(p[left], gold), ranks(p[right], gold)
        if old != 1 and new == 1:
            outcome["promoted" if old else "new_first"] += 1
        if old == 1 and new != 1:
            outcome["demoted" if new else "lost_first"] += 1
        if not old and new:
            outcome["entered_top10"] += 1
        if old and not new:
            outcome["left_top10"] += 1
    return dict(sorted(outcome.items()))


def candidate_bounds(source):
    """Best possible coverage if an oracle moved known positives into ten result slots."""
    bounds = {}
    for n in (10, 16, 32, 48):
        covered = positives = 0
        recall = 0.0
        for (_, gold, local_results), slate in zip(source["rows"], source["slates"], strict=True):
            # No listwise call is possible for an ineligible query, even for the oracle.
            candidates = [key.split(":")[0] for key in slate[:n]] or local_results["after"]
            count = min(local.K, len(set(candidates).intersection(gold)))
            covered += bool(count)
            positives += count
            recall += count / len(gold)
        bounds[n] = {
            "questions": covered,
            "positives": positives,
            "macro_recall": round(recall / len(source["rows"]), 8),
        }
    return bounds


def replay_deadline(source, run, wait_ms):
    """Counterfactual waiting limit. No new calls and no assumption about refunds."""
    require(type(wait_ms) is int and wait_ms > 0, "Expected a positive wait in milliseconds")
    rows, _, _ = live.paired(source, run)
    timings, extra = [], 0
    for (_, status, lookup, vote, _), (_, _, ranks_by_arm) in zip(
        run["records"], rows, strict=True
    ):
        if status == "ineligible":
            continue
        timings.append((lookup + min(vote, wait_ms * 1000)) / 1000)
        if status == "live" and vote > wait_ms * 1000:
            ranks_by_arm["after"] = ranks_by_arm["local"]
            extra += 1
    require(bool(timings), "No eligible public requests")
    changes = live.comparison(rows, "before")
    return {
        "wait_ms": wait_ms,
        "additional_fallbacks": extra,
        "calls": len(timings),
        "p95_ms": round(float(np.percentile(timings, 95)), 3),
        "metrics": changes["metrics"]["after"],
    }


def misses(source, rows, arm):
    """Assign each failure once using the last point at which a positive was present."""
    stages = Counter()
    for i, (_, gold, p) in enumerate(rows):
        old = "before" if arm == "before" else "after"
        union, _, eligible, scored, _, _ = source["stages"][i][old]
        rank = ranks(p[arm], gold)
        slate = source["slates"][i]
        if rank:
            reason = "first" if rank == 1 else "positions_2_10"
        elif not union:
            reason = "not_retrieved"
        elif not eligible:
            reason = "filtered_out"
        elif arm == "after" and slate:
            in_slate = any(h.split(":")[0] in gold for h in slate)
            reason = "missed_in_slate" if in_slate else "outside_slate"
        elif not scored:
            reason = "outside_cross_encoder"
        else:
            reason = "missed_after_cross_encoder"
        stages[reason] += 1
    return dict(sorted(stages.items()))


def describe(source, run=None):
    if run is not None:
        require(source["key"] == "fiqa", "Expected full FiQA")
        rows, _, _ = live.paired(source, run)
        names = ["before", "local", "after"]
    else:
        rows = [(q, g, {"before": p["before"], "local": p["after"]}) for q, g, p in source["rows"]]
        names = ["before", "local"]
    result = {"judgments": sum(len(g) for _, g, _ in rows)}
    if source["dataset"] == "fiqa":
        result["candidate_bounds"] = candidate_bounds(source)
    for key, cases in (
        ("single", [r for r in rows if len(r[1]) == 1]),
        ("multiple", [r for r in rows if len(r[1]) > 1]),
    ):
        if cases:
            result[key] = {
                "questions": len(cases),
                "first": [sum(ranks(p[a], g) == 1 for _, g, p in cases) for a in names],
                "any": [sum(ranks(p[a], g) > 0 for _, g, p in cases) for a in names],
                "macro_recall": [local.base.score(cases, a, 10)["recall@10"] for a in names],
            }
    result["stages"] = {a: misses(source, rows, a) for a in names}
    result["changes"] = {a: compare(rows, "before", a) for a in names[1:]}
    for name in names[1:]:
        counts = result["stages"][name]
        before = result["stages"]["before"]
        c = Counter(result["changes"][name])
        require(
            sum(counts.values()) == len(rows)
            and counts.get("first", 0) - before.get("first", 0)
            == c["new_first"] + c["promoted"] - c["lost_first"] - c["demoted"]
            and sum(counts.get(k, 0) - before.get(k, 0) for k in ("first", "positions_2_10"))
            == c["entered_top10"] - c["left_top10"],
            "Incorrect transition counts",
        )
    return result


def reader_effect(data):
    """Separate a missing relevant passage from a reader that did not cite one."""
    stats = (
        archived.reader_summary(data)
        if data["code"].get("service") == archived.SERVICE
        else citations.validate(data, check_code=True)
    )
    require(data["summary"] == stats, "Different reader results")
    results = {key: Counter() for key in ("hit@1", "hit@3", "cited")}
    missed = {arm: Counter() for arm in local.ARMS}
    for (_, gold), pair, output in zip(
        citations.reader.sample(), data["pairs"], data["answers"], strict=True
    ):
        outcomes = []
        for arm in local.ARMS:
            hits = [key.split(":")[0] for key, _ in pair["hits"][arm]]
            answer = output["arms"][arm]
            cited = [key.split(":")[0] for key in answer["citations"]]
            position = ranks(hits, gold)
            relevant = bool(ranks(cited, gold))
            outcomes.append((position == 1, bool(position), relevant))
            if not relevant:
                reason = (
                    "not_retrieved"
                    if not position
                    else "unjudged_only"
                    if cited
                    else answer["event"]
                )
                missed[arm][reason] += 1
        for metric, (old, new) in zip(results, zip(*outcomes, strict=True), strict=True):
            results[metric][old, new] += 1
    result = {
        "misses": {k: dict(v) for k, v in missed.items()},
        "ranking": dict(Counter(data["ranking"])),
    }
    for metric, counts in results.items():
        gain, loss = counts[False, True], counts[True, False]
        result[metric] = {
            "before": counts[True, True] + loss,
            "after": counts[True, True] + gain,
            "corrected": gain,
            "regressed": loss,
            "mcnemar_p": local.v2.exact_mcnemar(gain, loss),
        }
    for arm in local.ARMS:
        require(
            result["hit@3"][arm] == stats[arm]["relevant_in_three"]
            and result["cited"][arm] == stats[arm]["cites_relevant"]
            and result["cited"][arm] + sum(missed[arm].values()) == stats["pairs"],
            "Inconsistent reader attribution",
        )
    return result


def rewrite_sensitivity(source, run, control, batch_ends):
    """Grant all affected batches to rewrites and discard every non-vote in V7."""
    rows, _, _ = live.paired(source, run)
    from benchmarks.ranking.check_answer_rewrite import validate

    validate(rows, control)
    width = control["parallel"]
    require(
        type(width) is int
        and 1 <= width <= 4
        and all(
            type(i) is int and 0 < i <= len(rows) and (i == len(rows) or i % width == 0)
            for i in batch_ends
        ),
        "Invalid rewrite batches",
    )
    affected = {i for end in batch_ends for i in range(((end - 1) // width) * width, end)}
    result = {"affected_questions": len(affected)}
    for k in (1, 10):
        old = new = 0
        for i, ((_, gold, ranks), rewrite, vote) in enumerate(
            zip(rows, control["records"], run["records"], strict=True)
        ):
            old += i in affected or rewrite[1] == 1 or bool(set(gold).intersection(rewrite[-1][:k]))
            new += vote[1] == "live" and bool(set(gold).intersection(ranks["after"][:k]))
        result[f"hit@{k}"] = {"rewrite_upper": old, "vote_lower": new, "net": new - old}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=local.ARCHIVE)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--question-id", help="Trace one public FiQA question from recall to top ten"
    )
    options.add_argument(
        "--wait-ms", type=int, help="Replay a shorter provider wait with local fallback"
    )
    options.add_argument(
        "--catalog-overlap", action="store_true", help="Requires local EcomRetrieval data"
    )
    options.add_argument(
        "--rewrite-batches",
        type=int,
        nargs="+",
        help="One-based batch end positions from the rewrite log for a worst-case comparison",
    )
    args = parser.parse_args()
    original = args.folder.resolve() == local.ARCHIVE.resolve()
    for key in ("ecom",) if args.catalog_overlap else ("fiqa", "ecom"):
        path = args.folder / f"{key}.json"
        source = json.loads(path.read_bytes())
        local_result = (
            archived.ranking_summary(local, source)
            if original
            else local.summary(source, check_code=True)
        )
        require(
            source["summary"] == local_result and source["key"] == key,
            "Different paired results",
        )
        if args.catalog_overlap:
            from benchmarks.retrieval.retrieval_corpus import read_corpus, read_queries

            result = catalog_overlap(source, read_queries(key), read_corpus(key))
            print(json.dumps(result, sort_keys=True))
            return
        run = None
        if key == "fiqa":
            run = json.loads((args.folder / "fiqa_live.json").read_bytes())
            result = (
                archived.vote_summary(source, run)
                if original
                else live.summary(source, run, check_code=True)
            )
            require(
                run["source"] == file_hash(path) and run["summary"] == result,
                "Different Live results",
            )
            if args.rewrite_batches:
                control = json.loads((args.folder / "rewrite.json").read_bytes())
                require(
                    control["source"] == file_hash(args.folder / "fiqa_live.json"),
                    "Different rewrite control",
                )
                bounds = rewrite_sensitivity(source, run, control, args.rewrite_batches)
                print(json.dumps(bounds, sort_keys=True))
                return
            if args.question_id is not None:
                print(json.dumps(explain(source, run, args.question_id), indent=2))
                return
            if args.wait_ms is not None:
                print(json.dumps(replay_deadline(source, run, args.wait_ms), indent=2))
                return
        print(key, json.dumps(describe(source, run), sort_keys=True))
    data = json.loads((args.folder / "citations.json").read_bytes())
    print("reader", json.dumps(reader_effect(data), sort_keys=True))


if __name__ == "__main__":
    main()
