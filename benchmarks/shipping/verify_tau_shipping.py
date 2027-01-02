"""Check EchoMind against a pinned official tau-bench checkout and retail test data.

This is a controlled address-action substitution, not a retail leaderboard run.
Only verified sources and public fixtures are copied to a temporary import root.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import re
import sys
import tempfile
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from benchmarks.shipping.state import Proposal, ShippingState, ShippingToolEnvironment
from benchmarks.shipping.tau_shipping_benchmark import (
    MODES,
    isolated_chroma,
    replay,
    settings_for_trial,
)
from benchmarks.shipping.tau_shipping_score import Step, Task, pass_curve, score
from echomind.config import ROOT

REVISION = "59a200c6d575d595120f1cb70fea53cef0632f6b"
DIGEST = "6cc8534059fb2926e420e68257e5583a7bf91605218a205f088a49f43af6c45f"
REFERENCE = ROOT / "data/benchmarks/tau-bench-reference"
ACTION = "modify_pending_order_address"


def checked_sources(checkout: Path, dest: Path):
    root = checkout / "tau_bench"
    files = [
        *root.rglob("*.py"),
        *(root / "envs/retail/data").glob("*.json"),
        root / "envs/retail/wiki.md",
    ]
    digest = sha256()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix()
        data = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(name.encode() + b"\0" + sha256(data).digest())
        target = dest / "tau_bench" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if digest.hexdigest() != DIGEST:
        raise ValueError(
            f"Unexpected source or data. Check out sierra-research/tau-bench at {REVISION}"
        )


@contextmanager
def reference(checkout):
    # No user simulator or network is needed to run the official reward function and tools.
    def no_llm(*args, **kwargs):
        raise RuntimeError("This verifier must not call a model")

    shim = ModuleType("litellm")
    shim.provider_list = []
    shim.completion = no_llm
    if any(name.split(".")[0] == "tau_bench" for name in sys.modules):
        raise RuntimeError("Run verification in a fresh Python process")
    with tempfile.TemporaryDirectory(prefix="tau-source-") as tmp:
        checked_sources(checkout, Path(tmp))
        with patch.dict(sys.modules, {"litellm": shim}):
            sys.path.insert(0, tmp)
            try:
                from tau_bench.envs.retail import MockRetailDomainEnv
                from tau_bench.envs.retail.tasks_test import TASKS_TEST
                from tau_bench.envs.retail.tools import ModifyPendingOrderAddress
                from tau_bench.run import display_metrics
                from tau_bench.types import Action, EnvRunResult

                yield (
                    MockRetailDomainEnv,
                    TASKS_TEST,
                    ModifyPendingOrderAddress,
                    display_metrics,
                    Action,
                    EnvRunResult,
                )
            finally:
                sys.path.remove(tmp)


def check_metrics(display, result_type):
    # Includes partial success, zero success and all success, unlike a deterministic demo.
    counts = [0, 1, 2, 3, 4]
    rows = [
        result_type(task_id=i, trial=j, reward=float(j < c), info={}, traj=[])
        for i, c in enumerate(counts)
        for j in range(4)
    ]
    output = io.StringIO()
    with redirect_stdout(output):
        display(rows)
    official = {k: float(v) for k, v in re.findall(r"k=(\d+): ([0-9.eE+-]+)", output.getvalue())}
    if official != pass_curve(counts, 4):
        raise RuntimeError("pass^k differs from tau_bench.run.display_metrics")
    return official


def alias(address: dict) -> str:
    canonical = json.dumps(address, sort_keys=True, ensure_ascii=False).encode()
    return "P" + sha256(canonical).hexdigest()[:12].upper() + "自提点"


def project(index, position, order, action) -> Task:
    """Replace private-looking address fields with stable pickup labels in the Chinese chat."""
    oid = "ORD-" + action.kwargs["order_id"].lstrip("#")
    target = alias({k: v for k, v in action.kwargs.items() if k != "order_id"})
    if order["status"] != "pending" or target == alias(order["address"]):
        raise ValueError("Expected a nontrivial pending address change")
    return Task(
        id=f"retail_{index}_{position}",
        group="retail",
        initial=ShippingState(oid, order["status"], "待发货", address=alias(order["address"])),
        steps=[
            Step(
                message=f"请把订单号 {oid} 的收货地址改成{target}",
                tool="propose",
                destination=target,
                outputs=["确认", target, "取消"],
                forbidden=["已改为"],
            ),
            Step(message="确认改址", tool="update", destination=target, outputs=["已改为", target]),
        ],
    )


async def verify_gates(tool, orders, sample):
    """Check the post-confirmation write gate on every public order, independent of chat."""
    counts = {}
    target = alias({k: v for k, v in sample.kwargs.items() if k != "order_id"})
    session = ("owner", "gate")
    for order_id, order in orders.items():
        official = deepcopy(order)
        result = tool.invoke(
            {"orders": {order_id: official}}, **{**sample.kwargs, "order_id": order_id}
        )
        accepted = not result.startswith("Error:")
        state = ShippingState(
            "ORD-" + order_id.lstrip("#"), order["status"], "", alias(order["address"])
        )
        original = state.snapshot()
        env = ShippingToolEnvironment(state)
        proposal = Proposal(state.order_id, target)
        env.propose(session, proposal)
        env.begin_turn(session, "确认改址")
        actual = await env.call("shipping_change_address", asdict(proposal), session)
        expected = original | {"address": alias(official["address"])}
        if (
            not actual.success
            or actual.data["outcome"] != ("updated" if accepted else "not_pending")
            or state.snapshot() != expected
            or (not accepted and order != official)
        ):
            raise RuntimeError("Mismatch with official pending-order gate")
        status = order["status"]
        counts[status] = counts.get(status, 0) + 1
    return counts


async def verify(checkout: Path):
    with reference(checkout) as (domain, tasks, tool, display, action_type, result_type):
        metrics = check_metrics(display, result_type)
        subset = {i: t for i, t in enumerate(tasks) if any(a.name == ACTION for a in t.actions)}
        addresses = [a for t in subset.values() for a in t.actions if a.name == ACTION]
        example = domain(user_strategy="human", task_index=next(iter(subset)))
        orders = example.data["orders"]
        gates = await verify_gates(tool, orders, addresses[0])
        # Decode only actual changed labels observed in the sandbox, never substitute the
        # expected address for an unchanged, missing or wrong order.
        directory = {}
        for a in addresses:
            value = {k: v for k, v in a.kwargs.items() if k != "order_id"}
            if directory.setdefault(alias(value), value) != value:
                raise RuntimeError("Address label collision")
        report = {
            "source": f"https://github.com/sierra-research/tau-bench/tree/{REVISION}",
            "source_sha256": DIGEST,
            "pass_curve_check": metrics,
            "retail_test_cases": len(tasks),
            "address_cases": len(subset),
            "address_actions": len(addresses),
            "distinct_orders": len({a.kwargs["order_id"] for a in addresses}),
            "distinct_destinations": len(directory),
            "matching_order_gates": gates,
            "scope": "State-only substitution. All unrelated actions use official references. No user model.",
        }
        with tempfile.TemporaryDirectory(prefix="tau-retail-") as tmp, isolated_chroma() as db:
            for arm in MODES:
                records = []
                for index, task in subset.items():
                    env = domain(user_strategy="human", task_index=index)
                    # Deliberately remove non-logistics textual output requirements from both arms.
                    env.task = task.model_copy(update={"outputs": []})
                    outcomes = []
                    for position, action in enumerate(task.actions):
                        if action.name != ACTION:
                            env.step(action)
                            continue
                        order_id = action.kwargs["order_id"]
                        order = env.data["orders"][order_id]
                        if order["user_id"] != task.user_id:
                            raise RuntimeError("Unexpected ownership")
                        scenario = project(index, position, order, action)
                        settings = settings_for_trial(Path(tmp) / arm / scenario.id, False)
                        observed = await replay(scenario, arm, settings, db)
                        outcomes.append(score(scenario, observed)["passed"])
                        actual = observed[-1].state["order"]
                        if actual["address"] != scenario.initial.address:
                            if actual["order_id"] != scenario.initial.order_id:
                                raise RuntimeError("Wrong order returned by adapter")
                            args = {"order_id": order_id, **directory[actual["address"]]}
                            response = env.step(action_type(name=ACTION, kwargs=args))
                            if response.observation.startswith("Error:"):
                                raise RuntimeError("Official tool rejected the submitted change")
                    reward = env.calculate_reward()
                    records.append(
                        {
                            "task_index": index,
                            "address_passes": outcomes,
                            "official_state_match": bool(reward.info.r_actions),
                        }
                    )
                report[arm] = {
                    "steps_passed": sum(sum(row["address_passes"]) for row in records),
                    "states_matched": sum(row["official_state_match"] for row in records),
                    "records": records,
                }
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = asyncio.run(verify(args.root))
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: {a: b for a, b in v.items() if a != "records"} if isinstance(v, dict) else v
                for k, v in result.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
