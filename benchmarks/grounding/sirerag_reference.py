"""Run pinned public SiReRAG aggregation and scoring functions only."""

import ast
import hashlib
import json
import re
import string
from collections import Counter
from urllib.request import urlopen

from benchmarks.memory.memory_reference import require, sha
from echomind.config import ROOT

REV = "70c9434776ca0eaac17590285285c26313817365"
REMOTE = "https://raw.githubusercontent.com/SalesforceAIResearch/SiReRAG/" + REV + "/"
BASE = ROOT / "data/benchmarks/cost-files-SiReRAG"
FILES = {
    "SiReRAG_2wiki.ipynb": "c71fb4c6b386ea9c4ba6cc3bb68c6c5dd35793cbeeb327bb8a538e99ef462d42",
    "2wikimultihopqa.json": "895cba294064df0c3302c76847b1fc08d99b5619f7663dfaa3b65cd780f1cac4",
    "2wikimultihopqa_corpus.json": "9d6e352952aafb18dab22bf8195039461321a44a949df902ae83bce134ad238a",
    "2wiki_kg.json": "e69ad8ecf923907161d5e21e2cb750dfa34ac99296a0ab104aad53fe63ed3089",
    "evaluate_2wiki.py": "72ef9347a7c25209e985a3e8e2bf95cdc39859f6d216661f84045915fdb2dce3",
}
DEV = {"compositional": 83, "comparison": 49, "bridge_comparison": 47, "inference": 21}
# Same four strata. These are the first held-out questions by hash within each type.
READER = {"compositional": 33, "comparison": 19, "bridge_comparison": 19, "inference": 9}
COUNTS = {"compositional": 413, "comparison": 244, "bridge_comparison": 235, "inference": 108}


def checked(name, *, fetch=False):
    digest = FILES[name]
    path = BASE / name
    if fetch and not path.exists():
        with urlopen(REMOTE + name, timeout=60) as source:
            raw = source.read(10_000_000)
        require(hashlib.sha256(raw).hexdigest() == digest, "Wrong source download")
        BASE.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, "Changed SiReRAG source")
    return data


def corpus():
    docs = json.loads(checked("2wikimultihopqa_corpus.json"))
    facts = json.loads(checked("2wiki_kg.json"))
    require(len(docs) == len(facts) == len({d["title"] for d in docs}) == 6119, "Wrong corpus")
    require(
        all(d["title"] + "\n" + d["text"] == k["text"] for d, k in zip(docs, facts, strict=True)),
        "Unaligned facts",
    )
    return docs, facts


def questions():
    rows = json.loads(checked("2wikimultihopqa.json"))
    require(Counter(r["type"] for r in rows) == COUNTS, "Wrong composition")
    require(
        len({r["question"] for r in rows}) == len({r["_id"] for r in rows}) == 1000, "Duplicate"
    )
    seen = Counter()
    result = []
    for row in sorted(rows, key=lambda r: sha(r["question"])):
        kind = row["type"]
        i = seen[kind]
        seen[kind] += 1
        result.append(
            {
                "key": sha(row["question"])[:20],
                "question": row["question"],
                "kind": kind,
                "split": "dev" if i < DEV[kind] else "test",
                "read": DEV[kind] <= i < DEV[kind] + READER[kind],
                "gold": sorted({s[0] for s in row["supporting_facts"]}),
                "answer": row["answer"],
            }
        )
    return result


def official_groups(facts):
    """Use the authors' reviewed entity grouping loop, without the notebook's IO or LLM."""
    notebook = json.loads(checked("SiReRAG_2wiki.ipynb"))
    source = "".join(notebook["cells"][0]["source"])
    # Assignments and for-loops from 'documents = []' to the end of higher_level_facts.
    nodes = [n for n in ast.parse(source).body if 35 <= n.lineno and n.end_lineno <= 55]
    require(
        [n.lineno for n in nodes] == [35, 36, 37, 38, 48, 49, 53, 54], "Unexpected reference block"
    )
    scope = {
        "__builtins__": {"len": len, "set": set},
        "Document": lambda *, text: text,
        "corpus": facts,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "SiReRAG:2wiki_groups", "exec"), scope)
    groups = scope["entities_facts"]
    packs = sorted(scope["higher_level_facts"])
    return groups, packs


def official_score():
    """Original QA exact match and F1. Do not run the authors' top-level file reads."""
    functions = [
        n for n in ast.parse(checked("evaluate_2wiki.py")).body if isinstance(n, ast.FunctionDef)
    ]
    require(
        [n.name for n in functions]
        == ["normalize_answer", "f1_score", "exact_match_score", "eval_answer"],
        "Different score code",
    )
    env = {
        "__builtins__": {"len": len, "set": set, "sum": sum, "float": float, "str": str},
        "Counter": Counter,
        "re": re,
        "string": string,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), "SiReRAG:2wiki_score", "exec"), env)
    return env["eval_answer"]


def group_summary(facts):
    groups, packs = official_groups(facts)
    result = {
        "documents": len(facts),
        "facts": sum(len(x["facts"]) for x in facts),
        "mentions": sum(map(len, groups.values())),
        "entities": len(groups),
        "packs": len(packs),
        "digest": sha(json.dumps(packs, ensure_ascii=False, separators=(",", ":"))),
    }
    return result
