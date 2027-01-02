"""Follow the real EchoMind prompt builder on all natural LongMemEval compactions."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from benchmarks.memory import lightmem_reference as ref
from benchmarks.memory.lightmem_cases import ARMS, DATA, fixtures
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from echomind.memory.manager import MemoryManager
from echomind.memory.models import Message, MsgRole
from echomind.memory.privacy import redact


class Capture:
    """Observe the actual text. This never scores an answer or calls any model."""

    def __init__(self):
        self.messages = self
        self.inputs = []

    async def create(self, **kwargs):
        self.inputs.append(kwargs["messages"][0]["content"])
        return SimpleNamespace(content=["observed"])


async def sample(session, arm, tokens):
    capture = Capture()
    manager = object.__new__(MemoryManager)
    manager._model = "unused"
    manager._client = capture
    manager.memory_summary = arm
    raw = [m for pair in session for m in pair]
    messages = [Message(MsgRole(m["role"]), m["content"]) for m in raw]
    archived = await manager._summarize(messages)
    require(len(capture.inputs) <= 1, "A second summary call was made")
    prompt = capture.inputs[0] if capture.inputs else ""
    visible = prompt or archived
    marks = Counter()
    last = 0
    for turn in raw:
        expected = redact(turn["content"])[:500]
        if turn["role"] == "user":
            marks["users"] += 1
            start = visible.find("user: " + expected, last)
            if start >= 0:
                marks["verbatim_users"] += 1
                last = start + 6 + len(expected)
        if turn.get("has_answer"):
            marks["target_" + turn["role"]] += 1
            if expected in visible:
                marks["retained_" + turn["role"]] += 1
    return dict(
        calls=int(bool(prompt)), tokens=len(tokens.encode(prompt)), visible=sha(visible), **marks
    )


async def audit(arm):
    code = experiment_digest()
    tokens = ref.tokenizer()
    rows = []
    for case in ref.dataset():
        count = Counter()
        ids = []
        for session in case["haystack_sessions"]:
            for segment in ref.windows(list(ref.pairs(session))):
                item = await sample(segment, arm, tokens)
                ids.append(item.pop("visible"))
                count.update(item)
        if ids:
            rows.append(
                dict(
                    key=sha(case["question_id"])[:20],
                    windows=len(ids),
                    inputs=sha(json.dumps(ids)),
                    **count,
                )
            )
    business = []
    for case in fixtures():
        segment = [
            tuple(dict(role=r, content=t) for r, t in zip(("user", "assistant"), p, strict=True))
            for p in case["pairs"][:5]
        ]
        business.append({"key": case["key"], **await sample(segment, arm, tokens)})
    require(code == experiment_digest(), "Source changed")
    return dict(
        code=code,
        arm=arm,
        source=ref.PUBLIC,
        fixtures=DATA,
        tokenizer="o200k_base",
        driver=sha(Path(__file__).read_text(encoding="utf8")),
        business=business,
        rows=rows,
    )


def totals(rows):
    sums = Counter()
    for row in rows:
        sums.update({k: v for k, v in row.items() if type(v) is int})
    return dict(sums)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose an unused output")
    data = asyncio.run(audit(args.arm))
    save(args.output, data)
    print(args.arm, totals(data["rows"]), totals(data["business"]))


if __name__ == "__main__":
    main()
