"""Post-hoc label audit. Nothing in retrieval or Live inference imports this module."""

import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

from benchmarks.memory.memory_reference import (
    BASE,
    MAB,
    REVISIONS,
    check_data,
    checked_repo,
    require,
    save,
    sha,
)
from benchmarks.memory.verify_memory import fingerprint
from benchmarks.multihop import benchmark_episode_paths as paths

ARCHIVE = paths.ARCHIVE.with_name("path_audit.json")
MQUAKE_REV = "fb43dadc2d8cd19d08ce81c63d957b59deb3f3cd"
MQUAKE = {
    "MQuAKE-CF-3k-v2.json": "f82091cbb668cef8f2537f79f1768af1840184450b347ff8c344336090ddc71e",
    "MQuAKE-CF.json": "fbf1ab9e5243e52da429f7636990096ae0b5f8fbf60f1d4d3a4bf0c9214cd6ea",
}
SCRIPT_SHA = "182f745130129613f1de5e34d18e3cf78267adbb6306bf770b4de8539d1afa43"
META = dict(source=REVISIONS[MAB], mquake=MQUAKE_REV, script=SCRIPT_SHA)


def audit(folder):
    """Run the authors' frozen audit separately, after the arms have been selected."""
    checked_repo(MAB)
    source = MAB / "utils/audit_factconsolidation.py"
    require(sha(source.read_text(encoding="utf8")) == SCRIPT_SHA, "Changed audit code")
    for name, expected in MQUAKE.items():
        with (folder / name).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == expected, "Changed MQuAKE file")
    spec = importlib.util.spec_from_file_location("mab_audit", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = {}
    for r in module.audit(check_data()[1], folder):
        kind, n = r["qa_pair_id"].rsplit("_no", 1)
        key = f"{kind}-{int(n):03}"
        require(key not in rows, "Duplicate question")
        rows[key] = dict(
            key=key,
            status=r["status"],
            indices=r["fact_ids"],
            latest_sha256=sha(r["latest"]) if r["latest"] is not None else None,
        )
    return dict(**META, rows=[rows[r["key"]] for r in paths.reference()[500:]])


def check(report, rows):
    require({k: v for k, v in report.items() if k != "rows"} == META, "Audit version")
    evidence = {}
    for r, case in zip(report["rows"], rows, strict=True):
        require(
            set(r) == {"key", "status", "indices", "latest_sha256"} and r["key"] == case["key"],
            "Audit key mismatch",
        )
        ids = r["indices"]
        require(
            len(ids) <= 4 and all(type(i) is int and 0 <= i < case["n"] for i in ids),
            "Invalid audited path",
        )
        if r["status"] == "missing_edge":
            require(r["latest_sha256"] is None, "Incomplete reference")
        else:
            fingerprint(r["latest_sha256"])
            require(bool(ids), "Empty reference")
        evidence[r["key"]] = r
    # The counts come from the authors' test for this exact public dataset.
    require(
        Counter(x["status"] for x in evidence.values())
        == {"match": 730, "different": 52, "missing_edge": 18},
        "Audit counts changed",
    )
    return evidence


def summarize(cases, evidence):
    consistent = [r for r in cases if evidence[r["key"]]["status"] == "match"]
    totals = Counter(evidence[r["key"]]["status"] for r in cases)
    by_length = {}
    for hops in (1, 2, 3, 4):
        group = [r for r in consistent if len(evidence[r["key"]]["indices"]) == hops]
        if group:
            by_length[hops] = dict(
                n=len(group),
                **{
                    a: sum(r[a][:hops] == evidence[r["key"]]["indices"] for r in group)
                    for a in paths.ARMS
                },
            )
    return dict(status=totals, complete_prefix=by_length)


def verify(report, selection):
    rows = paths.joined(selection)
    evidence = check(report, rows[500:])
    sample = paths.subjects.base.samples(rows)[:75]
    return {
        label + "_" + kind: summarize([r for r in group if "_" + kind + "_" in r["type"]], evidence)
        for label, group in (("all", rows[500:]), ("transfer", rows[700:]), ("sample", sample))
        for kind in ("mh", "sh")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=BASE / "mquake-audit")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selection", type=Path, default=paths.ARCHIVE)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose an unused output file")
    report = audit(args.folder) if args.output else json.loads(ARCHIVE.read_bytes())
    result = verify(report, json.loads(args.selection.read_bytes()))
    if args.output:
        save(args.output, report)
    print(json.dumps(result, indent=2))
