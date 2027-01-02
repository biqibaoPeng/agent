"""Compare readers on the original retrieved texts when two separate Chroma builds disagree.

Only the episodic read is replaced. The normal authenticated /chat handler, intent,
quote validation, provider calls and output grading are used for the mismatched rows.
"""

import argparse
import asyncio
import json
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path

from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.multihop import benchmark_linked_recall as chat

ARCHIVE = chat.ARCHIVE.parent
REPLAY = ARCHIVE / "calendar_replay.json"


def read(path):
    return json.loads(path.read_bytes())


def comparisons():
    return read(ARCHIVE / "calendar_base.json"), read(ARCHIVE / "calendar_extract.json")


def differences(before, after):
    chat.compare_readers(before, after)
    return [
        i
        for i, (a, b) in enumerate(zip(before["rows"], after["rows"], strict=True))
        if a["linked"]["context_sha256"] != b["linked"]["context_sha256"]
    ]


def metadata(before, after):
    return dict(baseline=chat.digest(before), candidate=chat.digest(after), pinned="baseline")


def verify(before, after, delta):
    indices = differences(before, after)
    require(
        {k: v for k, v in delta.items() if k != "rows"} == metadata(before, after),
        "Wrong experiment",
    )
    require([r["position"] for r in delta["rows"]] == indices, "Do not select outcomes")
    updated = list(after["rows"])
    for r in delta["rows"]:
        i = r["position"]
        require(
            set(r) == {"position", "linked"}
            and r["linked"]["context_sha256"] == before["rows"][i]["linked"]["context_sha256"],
            "Different history",
        )
        updated[i] = dict(updated[i], linked=r["linked"])
    return chat.compare_readers(before, dict(after, rows=updated))


def restore(case, history):
    possible = {f"[窗口截至 {e['on']}] {e['text']}" for e in case["episodes"]}
    records = []
    for i, line in enumerate(history.splitlines()):
        label = f"[{i}] "
        text = line.removeprefix(label)
        require(
            line.startswith(label) and text in possible and i < 3,
            "Only the synthetic owner's own dated records may be replayed",
        )
        records.append(text)
    return records


async def run(folder, output):
    before, after = comparisons()
    indices = differences(before, after)
    require(chat.experiment_digest() == after["code"], "Use the candidate checkout")
    cases = chat.cases(reader=True)
    frozen = {}
    for j, i in enumerate(indices):
        key, raw = read(folder / f"{i:02}-linked.json")
        require(
            key[1:] == [i, "linked"] and chat.project(cases[i], raw) == before["rows"][i]["linked"],
            "Unknown journal",
        )
        frozen[f"linked-{j}"] = (cases[i]["question"], restore(cases[i], raw["background"]))
    output.mkdir(exist_ok=True, parents=True)
    delta = dict(metadata(before, after), rows=[])
    async with AsyncExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="fixed-reader-"))
        settings = chat.settings_for_run(Path(tmp), True).model_copy(
            update=dict(
                evidence_policy="verified",
                intent_strategy="retrieval",
                retrieval_routing="auto",
                chat_timeout=45,
            )
        )
        require(settings.model == after["model"], "Different model")
        signature = chat.digest(
            [
                metadata(before, after),
                settings.base_url,
                sha(Path(__file__).read_text(encoding="utf8")),
            ]
        )
        services = await chat.memory.endpoints(
            stack, settings, [cases[i] for i in indices], arms=("linked",)
        )

        async def frozen_search(owner, query, *, links=False):
            question, records = frozen[owner]
            require(question == query, "Unexpected query")
            return list(records)

        services[2]["linked"].memory._search_episodic = frozen_search
        provider = services[1]["linked"]
        for j, i in enumerate(indices):
            case = cases[i]
            path = output / f"{i:02}.json"
            identity = [signature, i]
            if not path.is_file():
                require(chat.experiment_digest() == after["code"], "Application changed")
                provider.history = ""
                prompt = dict(question=case["question"], title="", pattern="", abstain=True)
                raw = await chat.routing.one(services, "linked", j, prompt)
                for k in ("abstained", "fact", "expected_source"):
                    del raw[k]
                history = provider.history
                raw.update(
                    background=history,
                    context_sha256=sha(history),
                    complete_evidence=chat.evidence_present(case, history),
                    **chat.memory.grade(case, raw["review"], history),
                )
                tmpfile = path.with_suffix(".pending")
                tmpfile.write_text(json.dumps([identity, raw], ensure_ascii=False), encoding="utf8")
                tmpfile.replace(path)
            key, raw = read(path)
            require(key == identity, "Different checkpoint")
            entry = chat.project(case, raw)
            require(
                entry["context_sha256"] == before["rows"][i]["linked"]["context_sha256"],
                "Input changed",
            )
            delta["rows"].append(dict(position=i, linked=entry))
            print(i + 1, entry["correct"], flush=True)
    require(chat.experiment_digest() == after["code"], "Application changed")
    verify(before, after, delta)
    save(output / "replay.json", delta)
    return delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--original", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.live:
        if not args.original or not args.output or (args.output / "replay.json").exists():
            parser.error("Use the original journal and an unfinished or new directory")
        data = asyncio.run(run(args.original, args.output))
    else:
        data = read(args.output / "replay.json" if args.output else REPLAY)
    print(json.dumps(verify(*comparisons(), data), indent=2))
