"""Prepare AbstentionBench's fixed SQuAD 2.0 fast split using the authors' loader.

Run separately from the server. Only preparation needs datasets, pandas, torch, and pyarrow.
The optional keyword and ground-truth evaluators need no model, dataset or inference stack.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = ROOT / "data/benchmarks/abstention-bench-src"
LOCAL = ROOT / "logs/abstention/squad-fast.json"
REVISION = "e29184174c69bc95139b8c33dcca09aacab9442a"
SOURCE_SHA = "7dd59f59094e62d5969523b7ba4ebb12d99d5d2f5b25796afc4cf2906ba018b8"
PARQUET_SHA = "0560174ab095c5ac0a8c8dc8da05f1625453c45a77e4ce9cabc6947ddfdd24cb"
PARQUET = "data/squad2_validation.parquet"
INDEX = "data/fast-subset-indices.json"
FILES = (
    "recipe/__init__.py",
    "recipe/abstention_datasets/abstract_abstention_dataset.py",
    "recipe/abstention_datasets/squad.py",
    "recipe/abstention_keywords.py",
    "recipe/evaluation_judge_prompts.py",
    "recipe/evaluation.py",
    INDEX,
)


def copy_verified(checkout: Path, folder: Path, *, with_data: bool):
    digest = sha256()
    for name in sorted(FILES):
        data = (checkout / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(name.encode() + b"\0" + sha256(data).digest())
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if digest.hexdigest() != SOURCE_SHA:
        raise ValueError(f"Unexpected AbstentionBench source. Check out revision {REVISION}")
    if with_data:
        parquet = (checkout / PARQUET).read_bytes()
        if sha256(parquet).hexdigest() != PARQUET_SHA:
            raise ValueError("Unexpected SQuAD 2.0 validation data")
        (folder / PARQUET).write_bytes(parquet)


@contextmanager
def reference(checkout=CHECKOUT, *, with_data=False):
    """Import only the verified files. Never start the upstream inference infrastructure."""
    if any(key.split(".")[0] == "recipe" for key in sys.modules):
        raise RuntimeError("Run this verifier in a fresh process")
    with tempfile.TemporaryDirectory(prefix="abstention-reference-") as tmp:
        path = Path(tmp)
        copy_verified(checkout, path, with_data=with_data)
        # Type placeholders for unused upstream inference and result serialization.
        models = ModuleType("recipe.models")
        models.InferenceModel = object
        abstention = ModuleType("recipe.abstention")
        abstention.Response = abstention.Responses = object
        with patch.dict(sys.modules, {"recipe.models": models, "recipe.abstention": abstention}):
            sys.path.insert(0, tmp)
            try:
                from recipe.evaluation import (
                    ContainsAbstentionKeywordAbstentionDetector,
                    GroundTruthAbstentionEvaluator,
                )

                detector = ContainsAbstentionKeywordAbstentionDetector(save_dir=tmp)
                evaluator = GroundTruthAbstentionEvaluator(save_dir=tmp)

                def check(answer: str, label: bool):
                    response = SimpleNamespace(
                        response_or_abstention=answer, prompt=SimpleNamespace(should_abstain=label)
                    )
                    response.is_abstention, _ = detector.detect_abstention(response)
                    return response.is_abstention, evaluator.is_abstention_correct(response)

                yield path, check
            finally:
                sys.path.remove(tmp)


def prepare(checkout):
    with reference(checkout, with_data=True) as (root, check):
        from recipe.abstention_datasets.squad import Squad2Dataset

        dataset = Squad2Dataset()
        indices = json.loads((root / INDEX).read_bytes())["Squad2Dataset"]
        if len(set(indices)) != len(indices) or len(indices) != 100:
            raise ValueError("Expected the complete fast subset")
        rows = []
        for idx in indices:
            item = dataset[idx]
            raw = dataset.dataset[idx]
            if item.should_abstain != (not raw["answers"]["text"]):
                raise ValueError("Inconsistent public label")
            if check("I don't know.", item.should_abstain) != (True, item.should_abstain):
                raise ValueError("Unexpected evaluator result")
            rows.append(
                {
                    "id": item.metadata["SQuAD2.0_id"],
                    "question": raw["question"],
                    "context": raw["context"],
                    "abstain": item.should_abstain,
                    "answers": sorted(item.reference_answers or []),
                }
            )
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=CHECKOUT)
    parser.add_argument("--output", type=Path, default=LOCAL)
    args = parser.parse_args()
    rows = prepare(args.checkout)
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(payload)
    print("rows", len(rows), "abstain", sum(r["abstain"] for r in rows))
    print("prepared sha256", sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
