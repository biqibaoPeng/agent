"""Extract redacted, serial model-call timings for a completed LightMem run."""

import argparse
import json
import re
from pathlib import Path

from benchmarks.grounding.evidence_benchmark import digest
from benchmarks.memory.lightmem_cases import ARMS
from benchmarks.memory.memory_reference import require, save


def schedule(live):
    for row in live["rows"]:
        for arm in sorted(ARMS, key=lambda a: a != row["first"]):
            yield row["key"], arm, row[arm]


def parse(log, live, *, include_failures=False):
    calls = []
    pairs = []
    for line in log.splitlines():
        if line.startswith("model "):
            m = re.fullmatch(r"model (other|intent|answer) (\d+) (ok|incomplete)", line)
            require(
                m is not None and (include_failures or m[3] == "ok"),
                "Unexpected or incomplete provider event",
            )
            calls.append((m[1], int(m[2]), m[3]))
        if line.startswith("pair "):
            pairs.append((line.split()[1], len(calls)))
    rows = []
    used = 0
    incomplete = []
    for key, arm, entry in schedule(live):
        n = entry["archive_usage"]["requests"]
        steps = calls[used : used + n + 2]
        require(
            [name for name, *_ in steps] == ["other"] * n + ["intent", "answer"],
            "Unexpected model sequence",
        )
        for phase, _, status in steps:
            if status == "incomplete":
                incomplete.append([key, arm, phase])
        used += n + 2
        if len(rows) % 2:
            require(pairs and pairs.pop(0) == (key, used), "Wrong pair boundary")
        rows.append(
            dict(
                key=key,
                arm=arm,
                summary_ms=steps[0][1] if n else None,
                intent_ms=steps[-2][1],
                answer_ms=steps[-1][1],
            )
        )
    require(used == len(calls) and not pairs, "Additional provider events")
    data = dict(live=digest(live), rows=rows)
    if incomplete:
        data["incomplete"] = incomplete
    verify(data, live)
    return data


def verify(data, live):
    require(data["live"] == digest(live), "Unrelated Live trial")
    rest = {a: [] for a in ARMS}
    failures = list(data.get("incomplete", []))
    for row, (key, arm, item) in zip(data["rows"], schedule(live), strict=True):
        require(
            (row["key"], row["arm"]) == (key, arm)
            and set(row) == {"key", "arm", "summary_ms", "intent_ms", "answer_ms"},
            "Unexpected timing row",
        )

        def valid(t):
            return type(t) is int and t >= 0

        failed = [event[2] for event in failures if event[:2] == [key, arm]]
        require(
            len(failed) == len(set(failed))
            and set(failed) <= {"other", "intent", "answer"}
            and failed.count("other")
            == item["archive_usage"]["requests"] - item["archive_usage"]["completed"]
            and len(failed) - failed.count("other")
            == item["recall_usage"]["requests"] - item["recall_usage"]["completed"],
            "Mismatched incomplete calls",
        )
        failures = [event for event in failures if event[:2] != [key, arm]]
        summary = row["summary_ms"]
        require(
            (summary is None and item["archive_usage"]["requests"] == 0)
            or (
                valid(summary)
                and item["archive_usage"]["requests"] == 1
                and summary <= item["archive_ms"] + 1
            ),
            "Invalid summary timing",
        )
        chat = item["chat_ms"]
        require(
            item["recall_usage"]["requests"] == 2
            and valid(row["intent_ms"])
            and valid(row["answer_ms"])
            and row["intent_ms"] + row["answer_ms"] <= chat + 1,
            "Invalid chat timing",
        )
        rest[arm].append(
            dict(**row, chat_ms=chat, other_ms=chat - row["intent_ms"] - row["answer_ms"])
        )
    require(not failures, "Unknown failed events")
    return {arm: sorted(rest[arm], key=lambda r: -r["chat_ms"])[:3] for arm in ARMS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--include-failures",
        action="store_true",
        help="Retain recorded incomplete calls as failures",
    )
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output path")
    data = json.loads(args.results.read_bytes())
    stage = parse(args.log.read_text(encoding="utf8"), data, include_failures=args.include_failures)
    if args.output:
        save(args.output, stage)
    print(json.dumps(verify(stage, data), indent=2))


if __name__ == "__main__":
    main()
