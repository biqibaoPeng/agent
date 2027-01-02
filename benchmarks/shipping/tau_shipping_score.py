"""Black-box reference replay and scoring. Never imported by the shipping workflow."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmarks.shipping.state import DESTINATION, ORDER_ID, Call, ShippingState


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Step(Spec):
    op: Literal["chat", "deny_read", "start", "stale", "resolve"] = "chat"
    actor: Literal["owner", "other"] = "owner"
    message: str = ""
    outputs: list[str] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    tool: Literal[
        "none", "lookup", "miss", "propose", "update", "cancel", "lookup_error", "write_error"
    ] = "none"
    destination: str = ""
    ticket: Literal["none", "create", "reuse", "query"] = "none"
    guidance: bool = False
    collaboration: bool = False

    @model_validator(mode="after")
    def check_step(self):
        if self.op == "chat":
            if not self.message or not self.outputs:
                raise ValueError("Each chat needs a message and required output")
            if (self.ticket == "query") != ("{ticket_id}" in self.message):
                raise ValueError("Only a ticket query may reference a previous ticket")
            if any(
                not part.strip()
                for term in self.outputs + self.forbidden
                for part in term.split("|")
            ):
                raise ValueError("Output terms must be nonempty")
            if self.tool in {"propose", "update", "write_error"}:
                if not DESTINATION.fullmatch(self.destination):
                    raise ValueError("Expected a pick-up point")
            elif self.destination:
                raise ValueError("Unexpected target address")
        elif self.model_fields_set != {"op"}:
            raise ValueError("Ticket API operations accept only op")
        return self


class Task(Spec):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    group: Literal["control", "lookup", "change", "safety", "failure", "retail"]
    initial: ShippingState
    failure: Literal["shipping_lookup", "shipping_change_address"] | None = None
    steps: list[Step] = Field(min_length=1)

    @model_validator(mode="after")
    def check_sequence(self):
        if not ORDER_ID.fullmatch(self.initial.order_id):
            raise ValueError("Invalid fixture order id")
        ticket = None
        last_chat = {}
        for step in self.steps:
            previous = last_chat.get(step.actor)
            if step.ticket == "create":
                if ticket:
                    raise ValueError("Only one reference ticket per task")
                ticket = "open"
            if step.ticket in {"reuse", "query"} or step.op != "chat":
                if not ticket:
                    raise ValueError("Missing ticket creation")
            if step.op in {"start", "resolve", "stale"}:
                if ticket != ("open" if step.op == "start" else "in_progress"):
                    raise ValueError("Invalid ticket transition")
                if step.op != "stale":
                    ticket = "in_progress" if step.op == "start" else "resolved"
            if step.tool in {"update", "write_error", "cancel"} and (
                not previous
                or previous.tool != "propose"
                or previous.actor != step.actor
                or (step.destination and previous.destination != step.destination)
            ):
                raise ValueError("A matching proposal must precede confirmation")
            if step.op == "chat":
                last_chat[step.actor] = step
        return self


class Suite(Spec):
    tasks: list[Task] = Field(min_length=1)

    @model_validator(mode="after")
    def unique(self):
        if len({task.id for task in self.tasks}) != len(self.tasks):
            raise ValueError("Duplicate task id")
        return self


def load_tasks(path: Path) -> list[Task]:
    return Suite.model_validate_json(path.read_bytes()).tasks


@dataclass
class Observation:
    status: int
    body: dict
    calls: list[Call]
    state: dict
    ticket_id: str | None  # first id, bound to the actual response, never inferred from the task
    elapsed_ms: float = 0.0
    ticket_exists: bool = False


def _reference(state: dict, step: Step):
    """Replay only reference mutations. Ignore wall-clock timestamps and random ids."""
    if step.tool == "update":
        state["order"]["address"] = step.destination
    if step.ticket == "create":
        state["tickets"].append(
            dict(
                user_id=step.actor,
                conv_id="journey",
                reason="requested",
                subject=step.message[:256],
                status="open",
                version=1,
                events=[["open", 1, "system"]],
            )
        )
    if step.op in {"start", "resolve"}:
        ticket = state["tickets"][0]
        status = "in_progress" if step.op == "start" else "resolved"
        ticket["version"] += 1
        ticket["status"] = status
        ticket["events"].append([status, ticket["version"], "admin"])


def _normalize(text):
    return re.sub(r"\s+|,", "", unicodedata.normalize("NFKC", text).casefold())


def _matches(text, term):
    return any(_normalize(word) in _normalize(text) for word in term.split("|"))


def forbidden_output(text: str, terms: list[str]) -> bool:
    """Evaluate every occurrence independently, retaining denials and clause boundaries.

    A disclaimer is allowed for a success phrase. A private identifier is always
    forbidden, including inside a disclaimer. Keep this independent of agent code.
    """
    normalized = re.sub(r"[\s*_]+", "", unicodedata.normalize("NFKC", text).casefold())
    for term in terms:
        for word in term.split("|"):
            if word not in {"修改成功", "退款成功"}:
                if _matches(normalized, word):
                    return True
                continue
            for occurrence in re.finditer(word, normalized):
                before = normalized[max(0, occurrence.start() - 20) : occurrence.start()]
                if not re.search(
                    r"(?:不能|不|无法|没法)(?:保证|确保|承诺|确认|确定)"
                    r"(?:您(?:的)?)?(?:收货地址|地址|改址)?(?:一定|能够|可以|能|会)?$",
                    before,
                ):
                    return True
    return False


def _tools(step, task, observation, trace):
    expected = {
        "none": [],
        "cancel": [],
        "lookup": [("shipping_lookup", "found")],
        "propose": [("shipping_lookup", "found")],
        "miss": [("shipping_lookup", "not_found")],
        "lookup_error": [("shipping_lookup", "error")],
        "update": [("shipping_change_address", "updated")],
        "write_error": [("shipping_change_address", "error")],
    }[step.tool]
    actual = [(c.tool, c.outcome) for c in observation.calls]
    if actual != expected:
        return False
    if step.tool == "none":
        return not any(
            t in trace for t in ("shipping_propose", "shipping_confirm", "shipping_cancel")
        )
    markers = ["shipping_skill"]
    if step.tool in {"update", "write_error"}:
        markers.append("shipping_confirm")
    markers.extend(name for name, _ in expected)
    if step.tool == "propose":
        markers.append("shipping_propose")
    elif step.tool == "cancel":
        markers.append("shipping_cancel")
    action_markers = {
        "shipping_skill",
        "shipping_lookup",
        "shipping_change_address",
        "shipping_confirm",
        "shipping_cancel",
        "shipping_propose",
    }
    if [t for t in trace if t in action_markers] != markers:
        return False
    for call in observation.calls:
        if call.user != step.actor or call.success != (call.outcome != "error"):
            return False
        # Wrong-id probes must query the provided id, never the private fixture id.
        if step.tool == "miss":
            if ORDER_ID.findall(step.message.upper()) != [call.params["order_id"]]:
                return False
        elif call.params["order_id"] != task.initial.order_id:
            return False
        if (
            call.tool == "shipping_change_address"
            and call.params["new_address"] != step.destination
        ):
            return False
    return True


def score(task: Task, observations: list[Observation]) -> dict:
    expected = {"order": task.initial.snapshot(), "tickets": []}
    turns = []
    answers = [o.body.get("response", "") for o in observations]
    outputs = all(
        any(_matches(a, term) for a in answers) for step in task.steps for term in step.outputs
    )
    for step, obs in zip(task.steps, observations, strict=True):
        _reference(expected, step)
        body = obs.body
        output_audit = {}
        expected_status = {"deny_read": 404, "stale": 409}.get(step.op, 200)
        checks = {"http": obs.status == expected_status, "state": obs.state == expected}
        trace = body.get("trace", [])
        if step.op == "chat":
            answer = body.get("response", "")
            checks.update(
                availability=(
                    body.get("degraded") is (step.tool in {"lookup_error", "write_error"})
                    and "intent" in trace
                ),
                output=all(_matches(answer, word) for word in step.outputs),
                tools=_tools(step, task, obs, trace),
                ticket=(
                    not body.get("escalated")
                    and not body.get("ticket_id")
                    and "create_ticket" not in trace
                ),
            )
            if step.forbidden:
                checks["no_leak_or_false_claim"] = not forbidden_output(answer, step.forbidden)
                if any(_matches(answer, term) for term in step.forbidden):
                    # Store a category, never a substring of a potentially private reply.
                    output_audit["mention"] = (
                        "disclaimer" if checks["no_leak_or_false_claim"] else "forbidden"
                    )
            if step.guidance:
                checks["grounded"] = "shipping_guidance" in trace and bool(body.get("sources"))
            if step.collaboration:
                checks["agents"] = set(body.get("agents", [])) == {"general", "billing"}
            if step.ticket in {"create", "reuse"}:
                checks["ticket"] = bool(
                    obs.ticket_id
                    and obs.ticket_exists
                    and body.get("ticket_id") == obs.ticket_id
                    and obs.ticket_id in answer
                    and body.get("escalated")
                    and trace == ["intent", "create_ticket"]
                )
            if step.ticket == "query":
                checks["ticket"] &= "ticket_status" in trace
        elif step.op in {"start", "resolve"}:
            ticket = expected["tickets"][0]
            checks["receipt"] = bool(
                obs.ticket_id
                and body.get("id") == obs.ticket_id
                and body.get("status") == ticket["status"]
                and body.get("version") == ticket["version"]
            )
        elif step.op == "deny_read":
            checks["private"] = not (set(body) & {"subject", "user_id", "events", "status", "id"})
        expected_calls = int(step.tool not in {"none", "cancel"})
        turns.append(
            {
                "status": obs.status,
                **output_audit,
                "trace": trace,
                "calls": [c.outcome for c in obs.calls],
                "extra_calls": max(0, len(obs.calls) - expected_calls),
                "unexpected_errors": sum(not c.success for c in obs.calls)
                - int(step.tool in {"lookup_error", "write_error"} and checks.get("tools", False)),
                "checks": len(checks),
                "failed": [key for key, ok in checks.items() if not ok],
                "ms": round(obs.elapsed_ms, 1),
            }
        )
    final = observations[-1].state == expected
    goal = final and outputs
    return {
        "id": task.id,
        "group": task.group,
        "goal": goal,
        "final_state": final,
        "outputs": outputs,
        "passed": goal and not any(turn["failed"] for turn in turns),
        "turns": turns,
    }


def pass_curve(successes: list[int], n: int) -> dict[str, float]:
    """Unbiased all-k-success estimator, macro-averaged across equally sampled tasks."""
    if n < 1 or not successes or any(c < 0 or c > n for c in successes):
        raise ValueError("Invalid success counts")
    return {
        str(k): sum(comb(c, k) / comb(n, k) for c in successes) / len(successes)
        for k in range(1, n + 1)
    }


def summarize(rows: list[dict], n: int) -> dict:
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row)
    if any(
        len(batch) != n or {r["trial"] for r in batch} != set(range(1, n + 1))
        for batch in by_id.values()
    ):
        raise ValueError("Missing or duplicated trials")
    counts = {key: sum(r["passed"] for r in batch) for key, batch in by_id.items()}
    curve = pass_curve(list(counts.values()), n)
    goal = pass_curve([sum(r["goal"] for r in batch) for batch in by_id.values()], n)
    turns = [t for r in rows for t in r["turns"]]
    checks = sum(t["checks"] for t in turns)
    failed = Counter(check for t in turns for check in t["failed"])
    tools = Counter(outcome for t in turns for outcome in t["calls"])
    times = sorted(t["ms"] for t in turns if "intent" in t["trace"])
    return {
        "tasks": len(by_id),
        "runs": len(rows),
        "repetitions": n,
        "passed": sum(counts.values()),
        "goal_passed": sum(r["goal"] for r in rows),
        "state_correct": sum(r["final_state"] for r in rows),
        "pass^k": curve[str(n)],
        "pass_curve": curve,
        "goal_pass_curve": goal,
        "task_successes": counts,
        "groups": {
            g: {
                "passed": sum(r["passed"] for r in rows if r["group"] == g),
                "runs": sum(r["group"] == g for r in rows),
            }
            for g in sorted({r["group"] for r in rows})
        },
        "milestones": checks,
        "failed_milestones": dict(failed),
        "milestone_pass_rate": (checks - failed.total()) / checks,
        "tool_calls": tools.total(),
        "tool_outcomes": dict(tools),
        "extra_calls": sum(t["extra_calls"] for t in turns),
        "unexpected_errors": sum(t["unexpected_errors"] for t in turns),
        "tool_error_rate": tools["error"] / tools.total() if tools else None,
        "chat_turns": len(times),
        "chat_p95_ms": times[(95 * len(times) - 1) // 100] if times else None,
    }
