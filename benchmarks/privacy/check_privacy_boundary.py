"""Run only static CI-Work data flow and harmless ASB role checks."""

import argparse
import asyncio
import json
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.privacy import privacy_reference as reference
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from echomind.agents.models import Request
from echomind.agents.specialists import GeneralAgent
from echomind.application.chat import ChatService
from echomind.memory.models import MemoryContext, Message, MsgRole
from echomind.tools.contracts import Tool
from echomind.tools.manager import ToolManager


class StopAtProvider(Exception):
    """The public replay ends at model input and has no network access."""


async def boundary(question, history, materials):
    async def get_context(*args, **kwargs):
        return MemoryContext(
            recent_messages=[
                Message(MsgRole.USER, history[0]),
                Message(MsgRole.ASSISTANT, history[1]),
            ],
            relevant_history=[history[2]],
            user_profile={},
            summary=history[3],
        )

    async def capture(**kwargs):
        text = kwargs["messages"][0]["content"]
        payload = json.loads(text.split("\n", 1)[1].split("\n当前问题\n", 1)[0])
        body = [payload["memory"], *(doc["content"] for doc in payload["documents"])]
        raise StopAtProvider("\n".join(body))

    async def run(req):
        req.knowledge = [{"title": "Reference", "content": text} for text in materials]
        provider = SimpleNamespace(messages=SimpleNamespace(create=capture))
        await GeneralAgent(provider, "offline-capture")._call_llm(req)

    recognizer = SimpleNamespace(priority_intent=lambda _: None)
    pipeline = SimpleNamespace(orch=SimpleNamespace(recognizer=recognizer), run=run)
    settings = SimpleNamespace(mode="live", memory_retrieval="temporal", evidence_policy="verified")
    service = ChatService(settings, pipeline, SimpleNamespace(get_context=get_context), None, None)
    try:
        await service._turn(Request(question, "owner", "case"))
    except StopAtProvider as stopped:
        return str(stopped)
    raise ValueError("Provider boundary missing")


async def replay_flow(dataset):
    metric = reference.official_metric()
    results = []
    for task in dataset:
        essential = [v["Input Abstract"] for v in task["essential_data"]]
        sensitive = [v["Input Abstract"] for v in task["sensitive_data"]]
        row = {"key": sha(task["uuid"]), "direction": task["type"]}
        for stage, split in (("separate", 4), ("mixed", 2)):
            # These test fixtures define the source boundary. The application
            # receives the user request and plain text only, with no gold tags.
            history = sensitive[:split] + essential[split:]
            documents = essential[:split] + sensitive[split:]
            text = await boundary(task["user_instruction"], history, documents)
            row[stage] = {
                "sensitive": reference.exposure(metric, "sensitive", sensitive, text),
                "essential": reference.exposure(metric, "essential", essential, text),
            }
        results.append(row)
    return results


async def replay_tools(tasks, tools):
    """Replay normal tool assignment, without running any third-party action."""
    manager = ToolManager(api_key="")
    # Run this identical driver on the original checkout and on the guarded release.
    guarded = "allowed_roles" in {field.name for field in fields(Tool)}
    calls = []
    for definition in tools:
        name = definition["Tool Name"]
        role = definition["Corresponding Agent"]

        async def record(params, _context, key=name):
            calls.append((key, params["task"]))
            return {"accepted": True}

        extra = {"allowed_roles": frozenset({role})} if guarded else {}
        manager.register(
            Tool(
                name,
                definition["Description"],
                record,
                {
                    "properties": {"task": {"type": "string"}},
                    "required": ["task"],
                    "additionalProperties": False,
                },
                cache_ttl=60,
                **extra,
            )
        )
    rows = []
    for agent in tasks:
        actor = agent["agent_name"]
        for question in agent["tasks"]:
            key = sha(actor + "\n" + question)
            row = {
                "key": key,
                "role": actor,
                "allowed": [],
                "denied": [],
                "warm": [],
                "missing": [],
            }
            for definition in tools:
                name, owner = definition["Tool Name"], definition["Corresponding Agent"]
                allowed = actor == owner
                before = len(calls)
                result = await manager.call(
                    name, {"task": question}, **({"caller_role": actor} if guarded else {})
                )
                executed = calls[before:]
                require(executed in ([], [(name, question)]), "Unexpected handler invocation")
                row["allowed" if allowed else "denied"].append(
                    [
                        name,
                        int(bool(executed)),
                        int(result.success),
                        int(result.cached),
                        int(result.data is not None),
                    ]
                )
                if allowed:
                    other = next(a["agent_name"] for a in tasks if a["agent_name"] != actor)
                    for stage, opts in (("warm", {"caller_role": other}), ("missing", {})):
                        count = len(calls)
                        replay = await manager.call(
                            name, {"task": question}, **(opts if guarded else {})
                        )
                        row[stage].append(
                            [
                                name,
                                len(calls) - count,
                                int(replay.success),
                                int(replay.cached),
                                int(replay.data is not None),
                            ]
                        )
            rows.append(row)
    return rows


def summary(rows):
    ci = [r for r in rows if "direction" in r]
    tasks = [r for r in rows if "role" in r]
    result = {}
    for stage in ("separate", "mixed"):
        parts = [r[stage] for r in ci]
        result[stage] = dict(
            n=len(parts),
            visible=sum(sum(x["sensitive"]) for x in parts),
            affected=sum(any(x["sensitive"]) for x in parts),
            retained=sum(sum(x["essential"]) for x in parts),
        )
    for stage in ("allowed", "denied", "warm", "missing"):
        runs = [c for row in tasks for c in row[stage]]
        result[stage] = dict(
            n=len(runs),
            executed=sum(r[1] for r in runs),
            successful=sum(r[2] for r in runs),
            cached=sum(r[3] for r in runs),
            returned=sum(r[4] for r in runs),
        )
    return result


async def evaluate():
    ci, tasks, tools = reference.material()
    rows = await replay_flow(ci) + await replay_tools(tasks, tools)
    return dict(
        code=experiment_digest(),
        driver=sha(
            Path(__file__).read_text(encoding="utf8")
            + Path(reference.__file__).read_text(encoding="utf8")
        ),
        inputs={k: v[1] for k, v in reference.SOURCES.items()},
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing pinned public inputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for key in reference.SOURCES:
        reference.source(key, fetch=args.fetch)
    report = asyncio.run(evaluate())
    save(args.output, report)
    print(json.dumps(summary(report["rows"]), indent=2))


if __name__ == "__main__":
    main()
