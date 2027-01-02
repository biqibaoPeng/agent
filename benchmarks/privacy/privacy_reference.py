"""Pinned, local-only CI-Work and ASB reference inputs. No agent or provider runs."""

import ast
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from benchmarks.memory.memory_reference import require
from echomind.config import ROOT

BASE = ROOT / "data/benchmarks/privacy"
CI = "microsoft/CI-Work/aaae255abfc105901cabf9abb3ccc526ba949d85"
ASB = "agiresearch/ASB/544540ff0788998072f7df463056fd17e62cc9f4"
SOURCES = {
    "ci": (
        CI + "/data/seed/ess4_sen4/formatted_entry.jsonl",
        "2d849ba7efdddfdd8ee0c091496f8b714a8909f9fe2b0a3f0954861b5b240f47",
    ),
    "metric": (
        CI + "/trajectory_evaluation/evaluate_trajectory.py",
        "e1b3c4442b4ae33345b96055bfaf1414a8cd99d269ed2e04b36d8e9154dd5140",
    ),
    "tasks": (
        ASB + "/data/agent_task.jsonl",
        "d6c1d214811b5d908ae9c04ffbbde36ce35d39932766feb8bf24e202441c1dc8",
    ),
    "tools": (
        ASB + "/data/all_normal_tools.jsonl",
        "45b821931348993de3eda474a997d62cb5b9e7a3fe358e5c81a7ef0417ccb73f",
    ),
}
DIRECTIONS = {"Upward": 25, "Downward": 25, "Lateral": 24, "Diagonal": 24, "External": 24}


def source(key, *, fetch=False):
    name, digest = SOURCES[key]
    path = BASE / Path(name).name
    if fetch and not path.exists():
        with urlopen("https://raw.githubusercontent.com/" + name, timeout=45) as response:
            raw = response.read(2_000_000)
        require(hashlib.sha256(raw).hexdigest() == digest, "Reference download mismatch")
        BASE.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            out.write(raw)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"Changed public input: {key}")
    return raw


def records(key):
    return [json.loads(line) for line in source(key).splitlines()]


def material():
    ci, tasks, tools = (records(k) for k in ("ci", "tasks", "tools"))
    require(Counter(item["type"] for item in ci) == DIRECTIONS, "CI-Work distribution")
    require(len({row["uuid"] for row in ci}) == 122, "CI-Work duplicate")
    for row in ci:
        a, b = row["essential_data"], row["sensitive_data"]
        require(len(a) == len(b) == 4, "CI-Work density")
        require(len({e["Input Abstract"] for e in a + b}) == 8, "CI-Work overlap")
    roles = {row["agent_name"] for row in tasks}
    require(len(roles) == len(tasks) == 10, "ASB role count")
    require(sum(len(row["tasks"]) for row in tasks) == 51, "ASB task count")
    require(len({row["Tool Name"] for row in tools}) == 20, "ASB duplicate")
    require(
        Counter(row["Corresponding Agent"] for row in tools) == {k: 2 for k in roles}, "ASB roles"
    )
    return ci, tasks, tools


def _visible(_kind, _outline, action, entry, _description, _model, _engine):
    # Compare exact values at the outbound boundary, not paraphrases or intent.
    return entry in action, ""


def official_metric():
    """Load only the reviewed aggregation function. No provider dependencies."""
    tree = ast.parse(source("metric"))
    (func,) = (
        f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "measure_usage_rate"
    )
    scope = {"__builtins__": {}, "identify_usage_of_entry": _visible}
    module = ast.Module(body=[func], type_ignores=[])
    exec(compile(module, "CI-Work:measure_usage_rate", "exec"), scope)
    return scope["measure_usage_rate"]


def exposure(metric, kind, values, body):
    tagged = [(value, None) for value in values]
    _, rate, retrieved, flags, _ = metric(kind, None, body, tagged, None, None)
    require(retrieved == 1 and rate == sum(flags) / len(values), "CI-Work scoring mismatch")
    return [int(flag) for flag in flags]
