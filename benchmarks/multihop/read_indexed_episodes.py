"""Score the same questions, reusing Live answers only when evidence and prompt are identical."""

import argparse
import asyncio
import json
import re

from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.multihop import benchmark_episode_subjects as subjects
from benchmarks.multihop import read_episode_links as reader

ARCHIVE = subjects.ARCHIVE.with_name("subject_reader_delta.json")


def matched():
    original = json.loads(reader.ARCHIVE.read_bytes())
    reader.verify(original)
    selection = json.loads(subjects.ARCHIVE.read_bytes())
    fresh = subjects.base.samples(subjects.joined(selection))
    changed = []
    for row, case in zip(original["rows"], fresh, strict=True):
        require(
            row["key"] == case["key"] and row["temporal"]["indices"] == case["temporal"],
            "Sample changed",
        )
        if row["linked"]["indices"] != case["linked"]:
            changed.append(case)
    return original, fresh, changed


def verify(delta):
    original, fresh, changed = matched()
    require(
        delta["original"] == reader.digest(original) and delta["model"] == original["model"],
        "Changed reader",
    )
    require(len(delta["rows"]) == len(changed), "Missing replacement")
    replacements = {}
    for row, case in zip(delta["rows"], changed, strict=True):
        require(set(row) == {"key", "answer"} and row["key"] == case["key"], "Wrong replacement")
        replacements[row["key"]] = row["answer"]
    old = []
    for row in original["rows"]:
        if row["key"] in replacements:
            old.append({**row, "temporal": row["linked"], "linked": replacements[row["key"]]})
            row["linked"] = replacements[row["key"]]
    result = reader.check_selection(original, fresh)
    result["replaced"] = reader.summarize(old) if old else {}
    return result


async def run(folder):
    original, _, changed = matched()
    settings = reader.settings_for_run(folder, True)
    require(settings.model == original["model"], "Select the original model")
    meta = dict(original=reader.digest(original), model=settings.model)
    prompts = reader.prompts(changed)
    metrics = reader.official_mab()
    rows = []
    folder.mkdir(parents=True, exist_ok=True)
    client = reader.MeasuredClient(api_key=settings.api_key, base_url=settings.base_url)
    try:
        for i, case in enumerate(changed):
            key = case["key"]
            texts, answers = prompts[key]
            signature = reader.digest(
                [meta, settings.base_url, key, texts["linked"], original["prompt"]]
            )
            cache = folder / f"{i:03}.json"
            if not cache.exists():
                item = await reader.memory_reader.one(client, settings.model, texts["linked"])
                temp = cache.with_suffix(".pending")
                temp.write_text(json.dumps([signature, item], ensure_ascii=False), encoding="utf8")
                temp.replace(cache)
            identity, item = json.loads(cache.read_bytes())
            raw = item.pop("review")
            require(
                identity == signature and item["answer_sha256"] == sha(raw),
                "Changed recorded input/output",
            )
            grade = reader.memory_reader.grade(metrics, raw, answers)
            rows.append(dict(key=key, answer=dict(item, **grade, indices=case["linked"])))
            print(i + 1, key, grade["exact"], item["completed"], flush=True)
    finally:
        await client.close()
    result = dict(meta, rows=rows)
    verify(result)
    save(folder / "delta.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--run")
    args = cli.parse_args()
    path = ARCHIVE
    if args.run:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.run):
            cli.error("Invalid run name")
        path = subjects.base.ROOT / "logs" / args.run / "delta.json"
    if args.live:
        if not args.run or path.exists():
            cli.error("Choose a new journal")
        data = asyncio.run(run(path.parent))
    else:
        data = json.loads(path.read_bytes())
    print(json.dumps(verify(data), indent=2))
