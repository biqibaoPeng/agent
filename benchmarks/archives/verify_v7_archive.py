"""Check immutable V7 measurements separately from the current Chroma implementation."""

import hashlib
import json

from benchmarks.archives import baseline
from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.ranking import answer_live as live
from benchmarks.ranking import answer_quality as study
from benchmarks.ranking import check_answer_rewrite as rewrite
from benchmarks.ranking import verify_answer_reader as reader
from benchmarks.retrieval import rag_latency

ARCHIVE = "15ddee5fa0f16798ea6cc63d5f8a8dd6fa3e7c54704612c21d7c66ae6ccaa60d"
SERVICE = "be7837752667eb96bfa57e4def64dc0a7301aaaef376cc29b9ce6705d4f3d7e7"
KNOWLEDGE = "4eee2112d2d6b5e508fbd9d36025c6cfe07e3bdcdc4d9076e952e63c53c55e06"


def original_sources(files):
    require("mcp/knowledge_base.py" in files, "Missing knowledge source")
    changed = {
        "mcp/knowledge_base.py": KNOWLEDGE,
        "api/service.py": "6d6f0c65c2ce0ed74dfa8bdf47dfe6226e30f68b7c0ebd4ea389c9e9fe691d25",
        "core/settings.py": "98a6b54382e1b9fe5f034a51170a7185728030fecb9f5daa92c164033db86ad9",
    }
    return {name: changed.get(name, value) for name, value in files.items()}


def ranking_summary(study_module, data):
    """Version-bound summaries for immutable batches and their repeated runs."""
    current = (
        baseline.group("v5/fiqa")
        if study_module is rag_latency
        else baseline.group("v7/" + data["dataset"])
    )
    require(
        data["code"] == original_sources(current), "Different historical retrieval implementation"
    )
    return study_module.summary(data)


def vote_summary(data, votes):
    require(
        votes["code"] == original_sources(baseline.group("v7/fiqa_live")),
        "Different V7 listwise implementation",
    )
    return live.summary(data, votes)


def reader_summary(data):
    expected = dict(
        service=SERVICE,
        runner=baseline.SOURCES["scripts/verify_answer_reader.py"],
        reader=baseline.SOURCES["scripts/verify_passage_answers.py"],
        sources=original_sources(baseline.group("v7/fiqa")),
    )
    require(data["code"] == expected, "Different V7 agent")
    return reader.validate(data)


def verify():
    folder = study.ARCHIVE
    files = {f.name: file_hash(f) for f in folder.glob("*.json")}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    require(digest == ARCHIVE, "Changed V7 evidence")

    def read(name):
        return json.loads((folder / f"{name}.json").read_bytes())

    # Check the V5 latency evidence too. It shares only the unchanged ranking dependencies.
    for profile in rag_latency.PROFILES:
        data = json.loads((rag_latency.ARCHIVE / f"{profile}.json").read_bytes())
        require(data["summary"] == ranking_summary(rag_latency, data), "Different V5 batch")

    for name in ("fiqa", "fiqa_dev", "ecom"):
        run = read(name)
        require(run["summary"] == ranking_summary(study, run), "Changed local metrics")
    votes = read("fiqa_live")
    require(votes["summary"] == vote_summary(read("fiqa"), votes), "Changed Live metrics")
    control = read("rewrite")
    meta, rows, _ = rewrite.inputs(folder, check_code=False)
    require(all(control[k] == v for k, v in meta.items()), "Different rewrite inputs")
    require(control["summary"] == rewrite.summarize(rows, control), "Changed rewrite metrics")
    require(
        control["code"] == original_sources(baseline.group("v7/rewrite")),
        "Different V7 rewrite control",
    )
    citations = read("citations")
    require(citations["summary"] == reader_summary(citations), "Changed reader metrics")
    for name in (
        "contact",
        "service_catalog",
        "service_passage",
        "service_listwise",
        "service_listwise_cpu",
    ):
        require(read(name)["code"] == SERVICE, "Different V7 service")
    require(all(r["code"] == SERVICE for r in read("shipping")["attempts"]), "Different service")
    return len(files)


if __name__ == "__main__":
    print("V7 records checked", verify())
