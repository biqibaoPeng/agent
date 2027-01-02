"""Measure how permuting only equal Chroma scores affects the fallback /chat ranking."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from benchmarks.retrieval.compare_rag_chat import exercise
from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
from echomind.retrieval.fusion import combine, rrf


def original(lexical, dense):
    # 7ad7fd8 used the received order directly. Keep its weights and offset unchanged.
    def reciprocal(scores):
        return {k: 1 / (10 + rank) for rank, k in enumerate(scores, 1)}

    return combine([reciprocal(lexical), reciprocal(dense)], [0.65, 0.35])


def reorder(fusion, reverse):
    def rank(lexical, dense):
        # Flip IDs within each exact tie, preserving decreasing score.
        keys = sorted(sorted(dense, reverse=reverse), key=dense.get, reverse=True)
        return fusion(lexical, {k: dense[k] for k in keys})

    return rank


async def run():
    report = {}
    with isolated_chroma() as db, tempfile.TemporaryDirectory() as tmp:
        for method, fusion in (("original", original), ("stable", rrf)):
            results = []
            for reverse in (False, True):
                with patch("echomind.retrieval.knowledge_base.rrf", reorder(fusion, reverse)):
                    results.append(await exercise(Path(tmp) / f"{method}-{reverse}", db, "rrf"))
            first, second = results
            if first.keys() != second.keys() or not first:
                raise ValueError("Incomplete paired execution")
            report[method] = {
                "questions": len(first),
                **{
                    field: [list(key) for key in first if first[key][field] != second[key][field]]
                    for field in ("sources", "citations", "intent", "retrieved")
                },
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = asyncio.run(run())
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    for name, r in report.items():
        print(name, r["questions"], {k: len(v) for k, v in r.items() if k != "questions"})
    return int(any(v for k, v in report["stable"].items() if k != "questions"))


if __name__ == "__main__":
    raise SystemExit(main())
