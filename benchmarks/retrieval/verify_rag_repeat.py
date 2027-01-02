"""Lossless second-run evidence with shared metadata and explicit cross-run changes."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from benchmarks.archives import baseline
from benchmarks.archives.verify_v6_archive import quality_summary
from benchmarks.archives.verify_v7_archive import KNOWLEDGE, ranking_summary
from benchmarks.intent.intent_boundary_benchmark import require
from benchmarks.intent.live_intent_benchmark import save
from benchmarks.ranking import answer_quality as answers
from benchmarks.retrieval import rag_latency as benchmark
from benchmarks.retrieval import retrieval_quality as quality

REPORT = benchmark.ARCHIVE / "repeat.json"
REPEATED = ("started", "updated", "latency_us", "summary")
QUALITY_RUNS = ("ecom", "fiqa", "fiqa_existing")


def protocol(first):
    # V5 retains a per-query hash for all three equivalent arms. V6 uses
    # two distinct production profiles and records the actual inference work.
    if "slates" in first:
        return answers, "work", answers.ARMS
    if "work" in first:
        return quality, "work", quality.ARMS
    return benchmark, "proofs", benchmark.STAGES


def anchor(run):
    payload = json.dumps(run, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def checked_summary(study, run):
    if study is quality and run["code"] != quality.sources(run["dataset"]):
        return quality_summary(run)
    if study is not quality and run["code"].get("mcp/knowledge_base.py") == KNOWLEDGE:
        return ranking_summary(study, run)
    if study is answers and run["code"] == baseline.group("v7/" + run["dataset"]):
        return study.summary(run)
    return study.summary(run, check_code=True)


def compact(first, repeat):
    study, field, arms = protocol(first)
    for run in (first, repeat):
        require(run["summary"] == checked_summary(study, run), "Inconsistent run summary")
    record = {k: repeat[k] for k in REPEATED}
    record["anchor"] = anchor(first)
    record["repeat_hash"] = anchor(repeat)
    if study is answers and first["code"] != repeat["code"]:
        # The only allowed code change was the recorded V7 telemetry fix.
        path = "mcp/knowledge_base.py"
        require(
            path in first["code"] and path in repeat["code"],
            "Cannot mix archived and current measurements. Provide --reference-dir for new runs.",
        )
        record["knowledge_revision"] = repeat["code"][path]
    # Across independent processes the nearest-neighbour lists can vary.
    record["changes"] = [
        [i, b, {arm: repeat[field][arm][i] for arm in arms}]
        for i, (a, b) in enumerate(zip(first["rows"], repeat["rows"], strict=True))
        if a != b or any(first[field][arm][i] != repeat[field][arm][i] for arm in arms)
    ]
    if study is answers:
        record["candidates"] = [
            [i, stages, slate]
            for i, (stages, slate) in enumerate(
                zip(repeat["stages"], repeat["slates"], strict=True)
            )
            if stages != first["stages"][i] or slate != first["slates"][i]
        ]
    require(restore(first, record) == repeat, "Different settings or lossy reconstruction")
    return record


def restore(first, record):
    study, field, arms = protocol(first)
    expected = {*REPEATED, "anchor", "repeat_hash", "changes"}
    if study is answers:
        expected.add("candidates")
        if "knowledge_revision" in record:
            expected.add("knowledge_revision")
    require(set(record) == expected, "Incomplete repeated run")
    require(record["anchor"] == anchor(first), "Different reference run")
    require(
        datetime.fromisoformat(first["updated"])
        < datetime.fromisoformat(record["started"])
        < datetime.fromisoformat(record["updated"]),
        "Expected a separate run",
    )
    require(first["latency_us"] != record["latency_us"], "Copied timing observations")
    rows = first["rows"].copy()
    proofs = {arm: values.copy() for arm, values in first[field].items()}
    previous = -1
    for i, row, hashes in record["changes"]:
        require(type(i) is int and previous < i < len(rows), "Invalid changed index")
        require(set(hashes) == set(arms), "Missing changed proof")
        rows[i] = row
        for arm, values in proofs.items():
            values[i] = hashes[arm]
        previous = i
    run = first | {k: record[k] for k in REPEATED} | {"rows": rows, field: proofs}
    if study is answers:
        if "knowledge_revision" in record:
            path = "mcp/knowledge_base.py"
            current = baseline.group("v7/" + first["dataset"])
            require(
                first["code"] == current | {path: KNOWLEDGE}
                and record["knowledge_revision"] == current[path] != KNOWLEDGE,
                "Unexpected knowledge revision",
            )
            run["code"] = current
        run["stages"] = first["stages"].copy()
        run["slates"] = first["slates"].copy()
        previous = -1
        for i, stages, slate in record["candidates"]:
            require(type(i) is int and previous < i < len(rows), "Invalid candidate index")
            run["stages"][i], run["slates"][i] = stages, slate
            previous = i
    require(anchor(run) == record["repeat_hash"], "Changed repeated run")
    return run


def verify(first, record):
    run = restore(first, record)
    study, field, arms = protocol(first)
    result = checked_summary(study, run)
    require(result == record["summary"], "Changed repeated measurements")
    if field == "work":
        return dict(
            timing=result["timing"],
            metrics=result["full"]["metrics"],
            changed_top10={
                arm: sum(
                    a[2][arm] != b[2][arm] for a, b in zip(first["rows"], run["rows"], strict=True)
                )
                for arm in arms
            },
        )
    return result["timing"] | {
        "different_proofs": sum(
            a != b for a, b in zip(first["proofs"]["after"], run["proofs"]["after"], strict=True)
        ),
        "different_top10": sum(a != b for a, b in zip(first["rows"], run["rows"], strict=True)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reference-dir", type=Path, help="First full run of the current checkout")
    parser.add_argument("--pack", type=Path, help="Folder containing the new full reports")
    release = parser.add_mutually_exclusive_group()
    release.add_argument(
        "--quality", action="store_true", help="Check V6 retrieval quality and latency"
    )
    release.add_argument(
        "--answers", action="store_true", help="Check V7 retrieval quality and latency"
    )
    args = parser.parse_args()
    directory = quality.ARCHIVE if args.quality else benchmark.ARCHIVE
    names = QUALITY_RUNS if args.quality else benchmark.PROFILES
    if args.answers:
        directory, names = answers.ARCHIVE, ("fiqa", "ecom")
    if args.reference_dir is not None:
        if not args.report:
            parser.error("--reference-dir requires a separate --report")
        directory = args.reference_dir
    args.report = args.report or directory / REPORT.name
    reference = {name: json.loads((directory / f"{name}.json").read_bytes()) for name in names}
    if args.reference_dir is not None:
        for name, first in reference.items():
            study, _, _ = protocol(first)
            require(
                study is (answers if args.answers else quality if args.quality else benchmark),
                f"Unexpected protocol for {name}",
            )
            require(
                first["summary"] == study.summary(first, check_code=True),
                "Changed first-run summary",
            )
    if args.pack:
        require(not args.report.exists(), "Use a new path")
        packed = {
            name: compact(first, json.loads((args.pack / f"{name}.json").read_bytes()))
            for name, first in reference.items()
        }
        save(args.report, packed)
    data = json.loads(args.report.read_bytes())
    require(set(data) == set(reference), "Changed datasets")
    for name, first in reference.items():
        print(name, verify(first, data[name]))


if __name__ == "__main__":
    main()
