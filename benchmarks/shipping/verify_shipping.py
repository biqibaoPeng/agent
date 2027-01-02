"""Run a synthetic shipping journey with throwaway storage and application tokens.

python -m benchmarks.shipping.verify_shipping           # offline, deterministic demo
python -m benchmarks.shipping.verify_shipping --probe   # one billable request, no Chroma startup
python -m benchmarks.shipping.verify_shipping --live    # billable Responses API calls
python -m benchmarks.shipping.verify_shipping --live --tasksetly  # interactive project key
"""

import argparse
import asyncio
import getpass
import json
import os
import re
import secrets
import sys
import tempfile
import warnings
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path

import chromadb
import httpx
from dotenv import dotenv_values

from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from echomind.config import ROOT, Settings
from echomind.evaluation.evaluator import EndToEndEvaluator
from echomind.evaluation.intent import IntentEvaluator
from echomind.providers.client import extract_text_content
from echomind.providers.openai_responses import OpenAIResponsesClient, ResponsesError

DATASET = ROOT / "fixtures" / "shipping.json"
TASKSETLY = ("https://tasksetly.com/v1", "gpt-6.1-sol")


class ConfigurationError(ValueError):
    """An operator-facing error with no credentials or upstream response body."""


def settings_for_run(folder: Path, live: bool, prompt_key=None) -> Settings:
    provider = {}
    if prompt_key:
        if not live or not sys.stdin.isatty():
            raise ConfigurationError("仅可在交互终端中使用 --probe 或 --live 输入新项目密钥")
        url, model = prompt_key
        # Never pair a manually selected host with a key inherited from the environment.
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                key = getpass.getpass(
                    "粘贴新项目密钥（仅密钥，不含引号或 Bearer，输入不显示），按回车继续 "
                )
            except (getpass.GetPassWarning, EOFError) as exc:
                raise ConfigurationError("终端不支持隐藏输入，已取消验证") from exc
        if not key or not key.isascii() or not key.isprintable() or any(c in key for c in " '\""):
            raise ConfigurationError("请输入有效的独立项目密钥")
        provider = dict(provider="openai", model=model, api_key=key, base_url=url)
    elif live:
        fields = ("ECHOMIND_OPENAI_BASE_URL", "ECHOMIND_OPENAI_MODEL", "ECHOMIND_OPENAI_API_KEY")
        # A host override must never borrow a different provider's key from disk.
        values = (
            os.environ if any(k in os.environ for k in fields) else dotenv_values(ROOT / ".env")
        )
        missing = [name for name in fields if not (values.get(name) or "").strip()]
        if missing:
            raise ConfigurationError("请在同一组环境变量或项目 .env 中补齐 " + ", ".join(missing))
        provider = dict(
            provider="openai",
            model=values[fields[1]],
            api_key=values[fields[2]],
            base_url=values[fields[0]],
        )
    return Settings(
        mode="live" if live else "demo",
        data_dir=folder,
        admin_key=secrets.token_hex(24),
        users={name: secrets.token_hex(24) for name in ("owner", "other")},
        allowed_hosts=["test"],
        chat_timeout=120,
        evidence_policy=os.getenv(
            "ECHOMIND_EVIDENCE_POLICY", Settings.model_fields["evidence_policy"].default
        ),
        retrieval_routing=os.getenv(
            "ECHOMIND_RETRIEVAL_ROUTING", Settings.model_fields["retrieval_routing"].default
        ),
        **provider,
    )


def redact(value, settings):
    for private in (settings.api_key, settings.admin_key, *settings.users.values()):
        if private:
            value = value.replace(private, "<redacted>")
    return re.sub(
        r"(?<![a-fA-F0-9])[a-fA-F0-9]{32}(?![a-fA-F0-9])|sk-[a-zA-Z0-9_-]{12,}",
        "<redacted>",
        value,
    )


def no_events(*args, **kwargs):
    pass


async def evaluate(http, admin, dataset, settings, record=no_events):
    live = settings.mode == "live"
    # Keep each conversation intact. Separate live requests avoid a single 180s
    # budget for all model and judge calls. Don't extrapolate a judge score from demo.
    batches = [dataset]
    if live:
        cases = dataset["intent_cases"]
        # Each intent is independent. Leave the per-request service deadline
        # unchanged and keep all turns of any one dialogue in a single batch.
        batches = [
            {"intent_cases": cases[start : start + 3], "dialog_cases": []}
            for start in range(0, len(cases), 3)
        ]
        batches.extend(
            {"intent_cases": [], "dialog_cases": [case]} for case in dataset["dialog_cases"]
        )
    details, turns = [], []
    for index, batch in enumerate(batches, 1):
        record("evaluation", batch=index, batches=len(batches))
        result = (await http.post("/eval/run", headers=admin, json=batch)).raise_for_status().json()
        if result["judge"] != ("llm" if live else "keyword"):
            raise RuntimeError("unexpected judge")
        for row in result["results"]:
            if row["test_id"] == "intent_recognition":
                details.extend(row["metadata"]["cases"])
                continue
            turns.append(row)
            if "response" in row["metadata"]:
                row["metadata"]["response"] = redact(row["metadata"]["response"], settings)
        record("evaluated", batch=index, rows=result["results"])
    expected = [(c["message"], c["expected_intent"]) for c in dataset["intent_cases"]]
    if [(c["message"], c["expected"]) for c in details] != expected:
        raise RuntimeError("missing, duplicated or reordered shipping intents")
    questions = [
        question
        for case in dataset["dialog_cases"]
        for question in (case.get("turns") or [case["question"]])
    ]
    if [row["metadata"]["question"] for row in turns] != questions:
        raise RuntimeError("missing, duplicated or reordered shipping turns")
    intent = IntentEvaluator.score(details)
    passed_turns = sum(row["passed"] for row in turns)
    return {
        "judge": result["judge"],
        "correct_intents": intent["correct"],
        "intents": intent["total"],
        "macro_f1": intent["macro_f1"],
        "passed_turns": passed_turns,
        "turns": len(turns),
        "judge_failures": sum(row["metadata"]["judge_failed"] for row in turns),
        "passed": passed_turns + int(EndToEndEvaluator.intent_passed(intent)),
        "total": len(turns) + 1,
        "failed_questions": [row["metadata"]["question"] for row in turns if not row["passed"]],
        "intent_cases": details,
        "dialog_results": [
            {"passed": r["passed"], "scores": r["scores"], **r["metadata"]} for r in turns
        ],
    }


def isolation_changes(before, after):
    """Separate monitor feedback from changes to live request statistics."""
    changes = {"business": {}, "routing": {}}
    for group in ("agent_stats", "tool_stats"):
        left, right = before[group], after[group]
        for name in sorted(left.keys() | right.keys()):
            key = f"{group}.{name}"
            if name not in left or name not in right:
                changes["business"][key] = "added" if name in right else "removed"
                continue
            old, new = left[name], right[name]
            for metric in sorted(old.keys() | new.keys()):
                if metric in old and metric in new and old[metric] == new[metric]:
                    continue
                feedback = group == "agent_stats" and metric in {"monitor_penalty", "routing_score"}
                target = changes["routing" if feedback else "business"]
                target[f"{key}.{metric}"] = {"before": old.get(metric), "after": new.get(metric)}
    return changes


async def journey(http, settings, provider, record=no_events):
    code = experiment_digest()
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    live = settings.mode == "live"
    admin = {"Authorization": "Bearer " + settings.admin_key}
    owner = {"Authorization": "Bearer " + settings.users["owner"]}
    other = {"Authorization": "Bearer " + settings.users["other"]}
    failed = []

    def check(condition, label):
        if not condition:
            failed.append(label)

    async def chat(message, conv):
        response = await http.post(
            "/chat", headers=owner, json={"message": message, "conv_id": conv}
        )
        data = response.raise_for_status().json()
        check(data["request_id"] == response.headers["X-Request-ID"], "request_id")
        check(not data["degraded"] and data["mode"] == settings.mode, "degraded " + conv)
        return data

    for path in ("/health", "/ready"):
        check((await http.get(path)).raise_for_status().json()["mode"] == settings.mode, path)
    skills = (await http.post("/skills/reload", headers=admin)).raise_for_status().json()
    check(
        not skills["errors"]
        and any(s["name"] == "物流配送支持规范" and s["enabled"] for s in skills["skills"]),
        "shipping_skill",
    )
    turns = []
    ticket_id = None
    ticket_conv = None
    lookup_command = ""
    for i, case in enumerate(dataset["dialog_cases"]):
        questions = case.get("turns") or [case["question"]]
        conv = f"shipping-{i}"
        for question, expected in zip(questions, case["expected"], strict=True):
            before = provider.requests if live else 0
            data = await chat(question, conv)
            sources = [s["title"] for s in data["sources"]]
            matched = expected in data["response"]
            check(data["response"].strip(), "empty " + question)
            if not live:
                check(matched, "keyword " + question)
            if "转人工" in question:
                ticket_id, ticket_conv = data["ticket_id"], conv
                commands = [
                    line for line in data["response"].splitlines() if line.startswith("查询工单 ")
                ]
                check(commands == [f"查询工单 {ticket_id}"], "copyable ticket command")
                if commands == [f"查询工单 {ticket_id}"]:
                    lookup_command = commands[0]
                check(ticket_id and data["trace"] == ["intent", "create_ticket"], "handoff")
                check(not live or provider.requests == before, "handoff called model")
            else:
                check(
                    not data["ticket_id"] and not data["escalated"], "unexpected ticket " + question
                )
                check("knowledge_search" in data["trace"], "retrieval " + question)
                if "海外" in question:
                    check(not sources, "unsupported policy")
                else:
                    check(sources, "missing source " + question)
            if "物流" in question and "退款" in question:
                check(
                    set(data["agents"]) == {"billing", "general"}
                    and {"订单查询", "退款政策"} <= set(sources),
                    "mixed routing",
                )
                check(
                    "退款" in data["response"]
                    and any(word in data["response"] for word in ("物流", "查件", "包裹", "快递")),
                    "incomplete mixed answer",
                )
            if "改收货地址" in question or question == "订单已经发出了":
                check(
                    "配送说明" in sources and "已为您修改" not in data["response"],
                    "address guidance",
                )
            if "查一下我的物流" in question:
                check(
                    any(word in data["response"] for word in ("运单号", "订单号", "快递单号"))
                    and "已查到" not in data["response"],
                    "tracking boundary",
                )
            # Retain the answer for manual review but never export generated identifiers.
            answer = redact(data["response"], settings)
            turns.append(
                dict(
                    question=question,
                    response=answer,
                    model_requests=provider.requests - before if live else 0,
                    intent=data["intent"],
                    agents=data["agents"],
                    sources=sources,
                    matched=matched,
                    degraded=data["degraded"],
                    trace=data["trace"],
                    latency_ms=data["latency_ms"],
                )
            )
            record("chat", turn=len(turns), data=turns[-1])

    if ticket_id:
        path = "/tickets/" + ticket_id
        again = await chat("请转人工，包裹一直没到", ticket_conv)
        check(again["ticket_id"] == ticket_id, "ticket deduplication")
        check("未重复提交" in again["response"], "ticket reuse receipt")
        check((await http.get(path, headers=other)).status_code == 404, "ticket ownership")

        async def lookup(state):
            data = await chat(lookup_command or "查询工单 " + ticket_id, ticket_conv)
            record(
                "ticket",
                state=state,
                trace=data["trace"],
                degraded=data["degraded"],
                latency_ms=data["latency_ms"],
            )
            check(
                state in data["response"]
                and "ticket_status" in data["trace"]
                and not data["ticket_id"],
                "ticket_status " + state,
            )

        await lookup("open")
        for version, status in enumerate(("in_progress", "resolved"), start=1):
            body = {"version": version, "status": status}
            changed = (await http.patch(path, headers=admin, json=body)).raise_for_status().json()
            check(changed["status"] == status, "ticket " + status)
        await lookup("resolved")
    else:
        failed.append("missing ticket")

    monitor = (await http.get("/monitor", headers=admin)).raise_for_status().json()
    check(
        "echomind_chat_requests_total" in (await http.get("/metrics")).raise_for_status().text,
        "metrics",
    )
    scores = await evaluate(http, admin, dataset, settings, record)
    check(scores["passed"] == scores["total"] == len(turns) + 1, "evaluation")
    after = (await http.get("/monitor", headers=admin)).raise_for_status().json()
    changes = isolation_changes(monitor, after)
    record("isolation", changes=changes)
    check(not changes["business"], "evaluation isolation")
    check(
        not (await http.get("/tickets", headers=admin)).raise_for_status().json(),
        "unexpected open tickets",
    )
    if live:
        check(provider.requests == provider.completed and provider.completed > 1, "provider error")
    check(code == experiment_digest(), "application changed during evaluation")
    return {
        "code": code,
        "chat_timeout": settings.chat_timeout,
        "mode": settings.mode,
        "evidence_policy": settings.evidence_policy if live else "demo",
        "retrieval_routing": settings.retrieval_routing if live else "demo",
        "model_requests": provider.requests if live else 0,
        "model_completed": provider.completed if live else 0,
        "usage": provider.usage if live else None,
        "response_models": [redact(m, settings) for m in sorted(provider.response_models)]
        if live
        else [],
        "skills": skills["count"],
        "chat_turns": len(turns),
        "chat_keyword_matches": sum(t["matched"] for t in turns),
        "evaluation": scores,
        "isolation_changes": changes,
        "failed_checks": failed,
        "turns": turns,
    }


async def preflight(client, model):
    response = await client.messages.create(
        model=model, max_tokens=32, messages=[{"role": "user", "content": "请只回复 OK"}]
    )
    if extract_text_content(response.content).strip().upper() != "OK":
        raise ConfigurationError("网关预检未返回预期文本，已停止批量调用")


async def verify(live=False, *, probe=False, prompt_key=None, record=no_events):
    async with AsyncExitStack() as stack:
        folder = stack.enter_context(tempfile.TemporaryDirectory(prefix="echomind-shipping-"))
        record("waiting_for_key" if prompt_key else "starting")
        settings = settings_for_run(Path(folder), live or probe, prompt_key)
        client = None
        if live or probe:
            client = OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
            stack.push_async_callback(client.close)
            # Reject failed authentication before any embedding download or batch.
            record("preflight")
            await preflight(client, settings.model)
            record("authenticated")
            if probe:
                return {
                    "mode": "probe",
                    "model_requests": client.requests,
                    "model_completed": client.completed,
                    "failed_checks": [],
                }
        from api.factory import create_app

        db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
        app = create_app(settings, client=client, chroma_client=db)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
            ) as http:
                return await journey(http, settings, client, record)


def parse_options(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true", help="只验证一次付费模型调用，无需启动存储")
    mode.add_argument("--live", action="store_true", help="跑完整物流验证，会产生多次模型调用费用")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--tasksetly",
        action="store_const",
        dest="prompt_key",
        const=TASKSETLY,
        help="使用预设的 Tasksetly Responses 网关和模型，在终端输入新的服务端密钥",
    )
    source.add_argument(
        "--prompt-key",
        nargs=2,
        metavar=("API_ROOT", "MODEL"),
        help="指定网关根地址和模型，在终端隐藏输入已轮换的项目密钥，无需设置环境变量",
    )
    parser.add_argument("--report", type=Path, help="将脱敏的阶段进度和结果写入新的 JSONL 文件")
    args = parser.parse_args(argv)
    if args.prompt_key and not (args.live or args.probe):
        parser.error("选择网关时需同时指定 --probe 或 --live")
    return args


def main():
    args = parse_options()
    if args.report:
        try:
            args.report.touch(exist_ok=False)
        except OSError:
            print("无法新建报告文件，请检查目录或换一个新文件名")
            return 2

    def record(stage, **fields):
        if args.report:
            event = dict(time=datetime.now(timezone.utc).isoformat(), stage=stage, **fields)
            with args.report.open("a", encoding="utf8") as out:
                print(json.dumps(event, ensure_ascii=False), file=out)
        elif not args.prompt_key:
            return
        if stage == "waiting_for_key":
            # Only display a fixed preset. Custom CLI arguments have not been validated yet.
            target = "  |  ".join(TASKSETLY) if args.prompt_key == TASKSETLY else "自定义网关"
            print("EchoMind 物流验证  |  " + target, file=sys.stderr)
            if args.live:
                print(
                    "输入新项目密钥后开始完整验证，约 100 次模型请求。请保持窗口打开。",
                    file=sys.stderr,
                )
        elif stage == "chat":
            print("已完成物流对话", fields["turn"], file=sys.stderr)
        elif stage == "evaluation":
            print("独立评测", fields["batch"], "/", fields["batches"], file=sys.stderr)
        elif stage == "authenticated":
            print("网关文本预检成功", file=sys.stderr)
        elif stage == "preflight":
            print("正在预检网关...", file=sys.stderr)

    try:
        result = asyncio.run(
            verify(args.live, probe=args.probe, prompt_key=args.prompt_key, record=record)
        )
    except (ResponsesError, ConfigurationError) as exc:
        record("error", reason=str(exc))
        print(str(exc))
        return 2
    except httpx.HTTPStatusError as exc:
        record("error", reason=f"EchoMind HTTP {exc.response.status_code}")
        print(f"EchoMind HTTP {exc.response.status_code}")
        return 2
    except (Exception, KeyboardInterrupt) as exc:
        record("error", reason=type(exc).__name__)
        print(f"验证中断 {type(exc).__name__}")
        return 2
    record("complete", result=result)
    if args.report:
        print("验证完成，未通过的检查数", len(result["failed_checks"]))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result["failed_checks"]))


if __name__ == "__main__":
    raise SystemExit(main())
