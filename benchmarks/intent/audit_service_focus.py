"""Audit minority errors, gateway failures and reversible confirmation without model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from benchmarks.intent import contact_generalization as extension
from benchmarks.intent import intent_focus as study
from benchmarks.intent.intent_boundary_benchmark import require
from benchmarks.service import check_handoff_consent as consent

DIRECT = study.ROOT / "docs/evidence/handoff_v5.json"
SERVICE = study.ROOT / "docs/evidence/intent_service_live.json"
RECOVERY = study.ROOT / "docs/evidence/intent_service_retry.json"


def validate_v5(data):
    """Compare historical inputs with the V5 source manifest frozen at b6e6dfd."""
    manifest = json.dumps(data["sources"], sort_keys=True, separators=(",", ":")).encode()
    require(
        hashlib.sha256(manifest).hexdigest()
        == "434fc5356d0419ffffa8531516044d4121ab0ce63ec3ed0cdd499d831a3ba25e",
        "Changed V5 classifier manifest",
    )
    study.validate(data)


def examine(groups, names):
    """Keep every row for primary reporting. Exclude failed pairs only as a sensitivity check."""
    pairs, stable = [], []
    misses = {label: Counter() for label in study.LABELS}
    overrides = Counter()
    confirmed_routes = Counter()
    failed = Counter()
    for name in names:
        part = groups[name]
        for i, (row, gold) in enumerate(zip(part["rows"], part["gold"], strict=True)):
            before, after, called_a, called_b, bad_a, bad_b, status = row
            pairs.append((row, gold))
            if bad_a or bad_b:
                failed[status] += 1
            else:
                stable.append((row, gold))
            if after != gold and gold in misses:
                misses[gold][name + " → " + after] += 1
            if before != after:
                overrides[f"{before} → {after}"] += 1
            if after == "escalation" and before != "escalation":
                require(i in part["confirm"], "Escalation without confirmation")
                if called_a and not called_b:
                    confirmed_routes["rule_bypass"] += 1
                elif called_b:
                    confirmed_routes["after_vote"] += 1
                else:
                    confirmed_routes["local"] += 1

    def measure(items):
        stats = study.results(*map(list, zip(*items, strict=True)))
        return dict(
            n=stats["size"],
            paired=stats["paired"],
            correct=[stats[arm]["correct"] for arm in ("before", "after")],
            **{label: stats[label] for label in study.LABELS if label in stats},
        )

    return {
        "all": measure(pairs),
        "failures": dict(failed),
        "without_provider_failures": measure(stable) if stable else None,
        "changed": dict(overrides),
        "require_confirmation": dict(confirmed_routes),
        "misses": {k: dict(v) for k, v in misses.items()},
    }


def audit_service(data, *, focus):
    counts = consent.validate(data, focus=focus)
    require("live" in data, "Expected real service results")
    groups = {}
    for group in consent.cases(focus):
        rows = [r for r in data["rows"] if r["case"].split("-")[0] == group]
        groups[group] = {
            "n": len(rows),
            "tickets": sum(r["committed"] for r in rows),
            "degraded": sum(r["degraded"] for r in rows),
            "calls": sum(r["requests"] for r in rows),
        }
        if focus:
            groups[group]["correct"] = sum(consent.service_match(r) for r in rows)
            if group == "confirmation":
                require(
                    all(
                        r["confirmation"] and not r["committed"] and not r["requests"] for r in rows
                    ),
                    "Unexpected side effect on unconfirmed requests",
                )
    require(counts["false_positive"] == counts["missed"] == 0, "Ticket authorization regression")
    return {"counts": counts, "groups": groups}


def audit_retry(data, retry):
    only = consent.degraded_cases(data, focus=True)
    counts = consent.validate(retry, focus=True, only=only)
    require(
        retry["live"]["model"] == data["live"]["model"]
        and counts["passed"] == counts["labels_correct"] == len(only)
        and retry["live"]["requests"] == retry["live"]["completed"],
        "Unhealthy retry",
    )
    return counts


def audit_extension(source, data):
    """Keep the local replay distinct from the independent, newly measured sample."""
    if data["sources"] == extension.sources():
        result, view = extension.verify(source, data, check_code=True)
    else:
        result, view = extension.verify_frozen(source, data)
    require(result == data["results"], "Changed Live holdout")
    splits = view["splits"]
    replay = examine(splits, (study.recovery.NEW,))["all"]
    rows = iter(splits[extension.EXTRA]["rows"])
    details = {}
    for label, n in extension.QUOTAS:
        target = extension.frozen.v3.MAPPING[label]
        counts = [Counter() for _ in range(2)]
        for _ in range(n):
            row = next(rows)
            for arm, count in enumerate(counts):
                count[row[arm]] += 1
        details[label] = {
            "total": n,
            "correct": [c[target] for c in counts],
            "remaining": {k: v for k, v in counts[1].items() if k != target},
        }
    for arm, key in enumerate(("before", "after")):
        require(
            sum(d["correct"][arm] for d in details.values()) == result[key]["correct"],
            "Incomplete breakdown by original label",
        )
    return {"priority_replay": replay, "live_by_original_label": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=study.ARCHIVE)
    parser.add_argument("--extension", type=Path, help="Separate changed rules from new Live data")
    parser.add_argument("--consent", type=Path, default=DIRECT)
    parser.add_argument("--service", type=Path, default=SERVICE)
    parser.add_argument("--retry", type=Path, default=RECOVERY)
    args = parser.parse_args()
    data = json.loads(args.report.read_bytes())
    if args.report.resolve() == study.ARCHIVE.resolve():
        validate_v5(data)
    require(study.summarize(data) == data["results"], "Changed intent metrics")
    groups = [
        ("primary", study.SPLITS),
        ("transfer", study.TRANSFER),
        (study.FOCUS, (study.FOCUS,)),
    ]
    if study.is_recovery(data):
        groups.append((study.recovery.NEW, (study.recovery.NEW,)))
    for key, names in groups:
        print(key, json.dumps(examine(data["splits"], names), ensure_ascii=False))
    if args.extension:
        print(json.dumps(audit_extension(data, json.loads(args.extension.read_bytes()))))
    for path, focus in ((args.consent, False), (args.service, True)):
        print(path.name, audit_service(json.loads(path.read_bytes()), focus=focus))
    data = json.loads(args.service.read_bytes())
    if any(r["degraded"] for r in data["rows"]):
        print("recovery", audit_retry(data, json.loads(args.retry.read_bytes())))


if __name__ == "__main__":
    main()
