"""τ-bench-inspired stateful evaluation for the logistics Skill.

The benchmark keeps a user task, a domain state and a tool API in one episode.
Each task is replayed from a fresh state, and pass^k requires all k independent
replays of the same task to satisfy the target state and milestones.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.settings import ROOT
from core.shipping import ADDRESS_CHANGE, shipping_guide
from core.shipping_state import (
    ShippingState,
    ShippingToolEnvironment,
    extract_new_address,
    extract_order_id,
)
from core.skill_loader import SkillManager

DATASET = ROOT / "evaluation" / "datasets" / "tau_shipping.json"
_HANDOFF = re.compile(r"转人工|人工客服|人工处理|投诉|申诉")
_TRACKING = re.compile(r"物流|快递|包裹|运单|轨迹|查件|到哪|进度|状态|位置")


@dataclass
class TaskRun:
    task_id: str
    repetition: int
    mode: str
    passed: bool
    final_state: dict[str, Any]
    expected_state: dict[str, Any]
    milestones: dict[str, bool]
    required_milestones: list[str]
    tool_calls: list[dict[str, Any]]
    tool_errors: list[str]
    responses: list[str]


def _initial_state(task: dict[str, Any]) -> ShippingState:
    values = dict(task["initial_state"])
    return ShippingState(**values)


class ShippingSkillAgent:
    """Small deterministic agent that reuses the production logistics policy."""

    def __init__(self, mode: str, environment: ShippingToolEnvironment, skills: SkillManager):
        if mode not in {"baseline", "optimized"}:
            raise ValueError("mode must be baseline or optimized")
        self.mode = mode
        self.environment = environment
        self.skills = skills

    async def run(self, task: dict[str, Any], repetition: int) -> TaskRun:
        task_id = str(task["id"])
        state = self.environment.state
        required = [str(item) for item in task.get("milestones", [])]
        milestones = {name: False for name in required}
        skill_prompt = self.skills.prompt_for("物流配送", "general")
        if "skill_loaded" in milestones:
            milestones["skill_loaded"] = "物流配送支持规范" in skill_prompt
        history: list[dict[str, str]] = []
        responses: list[str] = []
        errors: list[str] = []

        for message in task["turns"]:
            message = str(message)
            guide = shipping_guide(message, history)
            response = guide.advice if guide and guide.advice else "请根据物流配送规范继续提供必要信息。"
            order_id = extract_order_id(message, state.order_id)

            if _TRACKING.search(message):
                if self.mode == "optimized":
                    result = await self.environment.call(
                        "shipping_lookup", {"order_id": order_id}, task_id
                    )
                    if result.success and isinstance(result.data, dict) and result.data.get("found"):
                        if "tracking_lookup" in milestones:
                            milestones["tracking_lookup"] = True
                        if "tracking_response" in milestones:
                            milestones["tracking_response"] = True
                        response = (
                            f"已核对订单 {order_id} 的评测状态，当前为 "
                            f"{result.data['tracking_status']}。"
                        )
                    else:
                        errors.append(result.error or "shipping_lookup failed")
                else:
                    if "tracking_lookup" in milestones:
                        milestones["tracking_lookup"] = False
                    response = "当前只能提供查件指引，不能直接读取实时轨迹。"

            if ADDRESS_CHANGE.search(message):
                new_address = extract_new_address(message)
                if new_address and self.mode == "optimized":
                    result = await self.environment.call(
                        "shipping_change_address",
                        {"order_id": order_id, "new_address": new_address},
                        task_id,
                    )
                    if result.success and isinstance(result.data, dict):
                        changed = bool(result.data.get("changed"))
                        if "address_changed" in milestones:
                            milestones["address_changed"] = changed
                        if "address_policy_blocked" in milestones:
                            milestones["address_policy_blocked"] = not changed
                        if changed:
                            response = "评测环境已完成发货前地址更新。"
                        else:
                            response = "订单已经发出，评测环境拒绝改址，请转人工核实。"
                    else:
                        errors.append(result.error or "shipping_change_address failed")
                elif "address_policy_blocked" in milestones and state.status != "processing":
                    milestones["address_policy_blocked"] = True

            if _HANDOFF.search(message):
                if self.mode == "optimized":
                    result = await self.environment.call(
                        "shipping_create_ticket",
                        {"order_id": order_id, "reason": "物流异常人工核验"},
                        task_id,
                    )
                    if result.success and isinstance(result.data, dict) and result.data.get(
                        "ticket_id"
                    ):
                        if "ticket_created" in milestones:
                            milestones["ticket_created"] = True
                        response = f"已创建物流人工核验工单 {result.data['ticket_id']}。"
                    else:
                        errors.append(result.error or "shipping_create_ticket failed")
                else:
                    response = "可以转人工核验，但当前基线只记录建议，不会创建状态化工单。"

            responses.append(response)
            history.extend(
                [{"role": "user", "content": message}, {"role": "assistant", "content": response}]
            )

        final_state = state.snapshot()
        expected_state = dict(task.get("expected_state", {}))
        state_ok = all(final_state.get(key) == value for key, value in expected_state.items())
        milestones_ok = all(milestones.get(name, False) for name in required)
        return TaskRun(
            task_id=task_id,
            repetition=repetition,
            mode=self.mode,
            passed=not errors and state_ok and milestones_ok,
            final_state=final_state,
            expected_state=expected_state,
            milestones=milestones,
            required_milestones=required,
            tool_calls=list(self.environment.calls),
            tool_errors=errors,
            responses=responses,
        )


def _load_tasks(path: Path = DATASET) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tau shipping dataset must contain a non-empty tasks list")
    return tasks


async def run_benchmark(
    *, mode: str, repetitions: int = 3, dataset_path: Path = DATASET
) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")
    tasks = _load_tasks(dataset_path)
    skills = SkillManager(str(ROOT / "skills"))
    skills.load()
    runs: list[TaskRun] = []
    for task in tasks:
        task_runs: list[TaskRun] = []
        for repetition in range(1, repetitions + 1):
            state = _initial_state(task)
            environment = ShippingToolEnvironment(state)
            agent = ShippingSkillAgent(mode, environment, skills)
            task_runs.append(await agent.run(task, repetition))
        runs.extend(task_runs)

    task_groups = {task["id"]: [run for run in runs if run.task_id == task["id"]] for task in tasks}
    successful_runs = sum(run.passed for run in runs)
    pass_at_1 = sum(group[0].passed for group in task_groups.values()) / len(task_groups)
    pass_k = sum(all(run.passed for run in group) for group in task_groups.values()) / len(task_groups)
    milestone_total = sum(len(run.required_milestones) for run in runs)
    milestone_passed = sum(
        sum(run.milestones.get(name, False) for name in run.required_milestones) for run in runs
    )
    tool_calls = sum(len(run.tool_calls) for run in runs)
    tool_errors = sum(len(run.tool_errors) for run in runs)
    return {
        "benchmark": "tau_shipping_stateful",
        "mode": mode,
        "dataset": str(dataset_path),
        "tasks": len(tasks),
        "repetitions": repetitions,
        "successful_runs": successful_runs,
        "total_runs": len(runs),
        "run_pass_rate": round(successful_runs / len(runs), 4),
        "pass@1": round(pass_at_1, 4),
        "pass^k": round(pass_k, 4),
        "pass_k": round(pass_k, 4),
        "milestone_pass_rate": round(milestone_passed / milestone_total, 4)
        if milestone_total
        else 0.0,
        "tool_calls": tool_calls,
        "tool_error_rate": round(tool_errors / tool_calls, 4) if tool_calls else 0.0,
        "task_pass^k": {
            task_id: all(run.passed for run in group)
            for task_id, group in task_groups.items()
        },
        "runs": [asdict(run) for run in runs],
    }


async def compare(*, repetitions: int = 3, dataset_path: Path = DATASET) -> dict[str, Any]:
    baseline = await run_benchmark(mode="baseline", repetitions=repetitions, dataset_path=dataset_path)
    optimized = await run_benchmark(
        mode="optimized", repetitions=repetitions, dataset_path=dataset_path
    )
    return {
        "benchmark": "tau_shipping_stateful",
        "dataset": str(dataset_path),
        "repetitions": repetitions,
        "baseline": baseline,
        "optimized": optimized,
        "delta": {
            metric: round(optimized[metric] - baseline[metric], 4)
            for metric in ("run_pass_rate", "pass@1", "pass^k", "milestone_pass_rate")
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "optimized", "compare"), default="compare")
    parser.add_argument("--k", type=int, default=3, help="每个任务的独立回放次数")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = asyncio.run(
        compare(repetitions=args.k, dataset_path=args.dataset)
        if args.mode == "compare"
        else run_benchmark(mode=args.mode, repetitions=args.k, dataset_path=args.dataset)
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
