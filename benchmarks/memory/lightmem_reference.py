"""Run LightMem's pinned short buffer and OpenAI message selection, without an LLM."""

import argparse
import ast
import hashlib
import io
import json
from collections import Counter
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import urlopen

from benchmarks.memory.memory_reference import BASE, CACHE, DATA, require, save, sha

REV = "80211869f55e9c2276a7e7f564356d6cb03b7d8c"
REMOTE = "https://raw.githubusercontent.com/zjunlp/LightMem/" + REV + "/"
FILES = {
    "src/lightmem/factory/memory_buffer/short_term_memory.py": "eab5f40e1c38e54fa782f216d1da2a62b80aecc8ce49fd7c7f57bd92c09a9efc",
    "src/lightmem/factory/memory_manager/openai.py": "91c9c65b7ec46c45453b36993824c6a863ab1ec362a06d3f24110ef9dacc984a",
    "src/lightmem/memory/lightmem.py": "239edb3fa5c85e0ab82edf09d5301b61df4ce6737c3bfe98a7c1619042786f6a",
    "experiments/longmemeval/run_lightmem_gpt.py": "7c279c7d8cae0a49ae86bb2af439402eb99585490a43c4001a9702b4f86e1f31",
}
SOURCE = BASE / "cost-files-LightMem"
DATASET = "longmemeval_s_cleaned.json"
PUBLIC = DATA[DATASET][-1]
TOKEN_LIMIT = 512


def sources(fetch=False):
    files = {}
    for name, expected in FILES.items():
        path = SOURCE / Path(name).name
        if fetch and not path.exists():
            with urlopen(REMOTE + name, timeout=60) as fp:
                data = fp.read(100_000)
            require(hashlib.sha256(data).hexdigest() == expected, "Wrong download")
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(data)
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, "Changed LightMem reference")
        files[path.name] = data
    return files


def dataset():
    path = CACHE / DATASET
    with path.open("rb") as file:
        require(hashlib.file_digest(file, "sha256").hexdigest() == PUBLIC, "Changed LongMemEval")
    data = json.loads(path.read_bytes())
    require(len(data) == len({q["question_id"] for q in data}) == 500, "Wrong question set")
    return data


def official(fetch=False):
    code = sources(fetch)
    # Only the buffer class and the pure nested role filter, never credential
    # handling, provider calls, application initialization or module-level IO.
    (buffer,) = [
        node
        for node in ast.parse(code["short_term_memory.py"]).body
        if isinstance(node, ast.ClassDef) and node.name == "ShortMemBufferManager"
    ]
    (concat,) = [
        node
        for node in ast.walk(ast.parse(code["openai.py"]))
        if isinstance(node, ast.FunctionDef) and node.name == "concatenate_messages"
    ]
    require(buffer.lineno == 4 and concat.lineno == 281, "Unexpected public code region")
    scope = {
        "__builtins__": {
            "__build_class__": __build_class__,
            "print": print,
            "len": len,
            "str": str,
            "hasattr": hasattr,
            "isinstance": isinstance,
            "ValueError": ValueError,
            "TypeError": TypeError,
            "bool": bool,
            "int": int,
        },
        "__name__": "pinned_lightmem",
        "List": List,
        "Dict": Dict,
        "Optional": Optional,
        "Any": Any,
        "resolve_tokenizer": lambda tokenizer: tokenizer,
    }
    exec(
        compile(
            ast.Module(body=[buffer, concat], type_ignores=[]),
            "LightMem:buffer_and_messages",
            "exec",
        ),
        scope,
    )
    return scope["ShortMemBufferManager"], scope["concatenate_messages"]


def pairs(session):
    """The authors' LongMemEval loop skips a leading assistant and unpaired turns."""
    first = next((n for n, m in enumerate(session) if m["role"] == "user"), len(session))
    for i in range(first, len(session) - 1, 2):
        u, a = session[i : i + 2]
        if (u["role"], a["role"]) == ("user", "assistant"):
            yield (u, a)


def windows(segments):
    """EchoMind compacts five turns when the eighth arrives, retaining three."""
    for i in range(0, len(segments) - 7, 5):
        yield segments[i : i + 5]


def tokenizer():
    import tiktoken

    base = tiktoken.encoding_for_model("gpt-4o-mini")
    require(base.name == "o200k_base", "Unexpected tokenizer")

    class TextOnly:
        @lru_cache(maxsize=16384)
        def encode(self, text):
            # The buffer only asks for len(encode(...)). Avoid caching raw token lists.
            return range(len(base.encode_ordinary(text)))

    return TextOnly()


def compare():
    import tiktoken

    manager, concat = official()
    tok = tokenizer()
    rows = []
    for case in dataset():
        row = Counter()
        segments = []
        for session in case["haystack_sessions"]:
            row["sessions"] += 1
            row["messages"] += len(session)
            for m in session:
                if m.get("has_answer"):
                    row["raw_" + m["role"]] += 1
            msgs = list(pairs(session))
            row["active_sessions"] += int(len(msgs) >= 8)
            row["windows"] += sum(1 for _ in windows(msgs))
            for user, assistant in msgs:
                i = len(segments) * 2
                segments.append(
                    [{**user, "sequence_number": i}, {**assistant, "sequence_number": i + 1}]
                )
        row["pairs"] = len(segments)
        for role in ("hybrid", "user_only"):
            with redirect_stdout(io.StringIO()):
                buf = manager(max_tokens=TOKEN_LIMIT, tokenizer=tok)
            triggers, groups = buf.add_segments(segments, role, force_extract=True)
            require(
                triggers == len(groups)
                and not buf.buffer
                and sum(map(len, groups)) == len(segments),
                "Lost or duplicated LightMem segment",
            )
            row[role + "_triggers"] = triggers
            for group in groups:
                for segment in group:
                    rendered = concat(segment, role)
                    row[role + "_tokens"] += len(tok.encode(rendered))
                    for m in segment:
                        if m.get("has_answer") and (role == "hybrid" or m["role"] == "user"):
                            require(m["content"] in rendered, "Missing fact in selected role")
                            row[role + "_" + m["role"]] += 1
        rows.append(dict(key=sha(case["question_id"])[:20], **row))
        if len(rows) % 100 == 0:
            print("LongMemEval", len(rows), flush=True)
    return dict(
        revision=REV,
        files=FILES,
        public=PUBLIC,
        tiktoken=tiktoken.__version__,
        tokenizer="o200k_base",
        budget=TOKEN_LIMIT,
        driver=sha(Path(__file__).read_text(encoding="utf8")),
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose an unused result file")
    if args.fetch:
        sources(True)
        if not (CACHE / DATASET).exists():
            from benchmarks.memory.memory_reference import check_data

            check_data(fetch=True)
    report = compare()
    save(args.output, report)
    counts = Counter()
    for row in report["rows"]:
        counts.update({k: v for k, v in row.items() if k != "key"})
    print(dict(counts))


if __name__ == "__main__":
    main()
