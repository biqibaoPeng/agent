"""Verify historical V6 results against commit 0cf217d, independently of current Live runs."""

import hashlib
import json
from pathlib import Path

from evaluation import catalog_live, retrieval_quality
from evaluation.intent_boundary_benchmark import file_hash, require
from scripts import verify_passage_answers

ROOT = Path(__file__).resolve().parents[1]
SERVICE = "93b9a29f228287d4377bbe9403a151861e36b62815336cc2d4849eee4a0701b3"
ARCHIVE = "12b1b6cb9a3c02f1cf6e747b05a27c73d63695c3794b5bb3365cbe60edab5b25"
# Files changed since V6. All unaffected dependencies must still match the checked-out code.
PREVIOUS = {
    "mcp/knowledge_base.py": "4eee2112d2d6b5e508fbd9d36025c6cfe07e3bdcdc4d9076e952e63c53c55e06",
    "mcp/catalog_recall.py": "becdbc5fcdf75dbe8f884dfaac388ddb0ac4bf386c18619eabbe2290dd74ea54",
    "mcp/passage_layout.py": "beacfe3ba2a3f13275b69eb12aabcaa72c461cf1c51e3cf933eb99fda0f7bc60",
    "mcp/tool_manager.py": "55e3be94ca27d1fc388eea60ad765f55c6ff08c46bb2320a0af9ad358b870160",
    "api/service.py": "853f0f13296ae0fb4e32579207ee4c2514de6c7e4a453206252c6b5defb35c45",
}


def original(sources):
    return {name: PREVIOUS.get(name, sha) for name, sha in sources.items()}


def quality_summary(data):
    expected = original(retrieval_quality.sources(data["dataset"]))
    require(data["code"] == expected, "Different V6 ranking sources")
    return retrieval_quality.summary(data)


def catalog_summary(data):
    require(data["code"] == original(catalog_live.sources()), "Different V6 catalog sources")
    return catalog_live.summarize(data)


def validate_inputs(data):
    expected = {
        "service": SERVICE,
        "runner": file_hash(Path(verify_passage_answers.__file__)),
        "search": original(retrieval_quality.sources("fiqa")),
    }
    require(data["code"] == expected, "Different V6 reader")
    verify_passage_answers.validate_inputs(data)


def verify():
    base = ROOT / "docs/evidence"
    paths = [
        *retrieval_quality.ARCHIVE.glob("*.json"),
        base / "intent_contact_v6.json",
        base / "shipping_v6.json",
    ]
    hashes = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    require(digest == ARCHIVE, "Changed V6 evidence")
    return len(hashes)


if __name__ == "__main__":
    print("V6 evidence checked", verify())
