"""Generate a human-readable paired audit from the redacted archive, without API calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.routing.benchmark_routing import ARMS, SUITES, cases_for, evidence, load_journal
from benchmarks.routing.verify_routing import ARCHIVE, DIRECT, passed, verify_folder
from benchmarks.shipping.verify_tau_evidence import exact_mcnemar, require


def review_local(folder, suite, report):
    """Recompute each content mark from local answers. Never print text, credentials or prompts."""
    source = folder / f"{suite}.jsonl"
    cases = cases_for(suite)
    with source.open(encoding="utf8") as stream:
        signature = json.loads(stream.readline())["signature"]
    journal = load_journal(source, signature, cases)
    require(len(journal) == len(cases), "Incomplete journal")
    for case, row in zip(cases, report["rows"], strict=True):
        original = journal[case["id"]]
        original.pop("signature")
        for arm in ARMS:
            item = original[arm]
            text = item.pop("review")
            marks = evidence.evaluate_answer(case, text, item["sources"], None)
            require(
                all(item[k] == v for k, v in marks.items()), "Text marks do not match the answer"
            )
        require(original == row, "Projection from journal changed")


def answer_code(row, arm):
    item = row[arm]
    if item["mode"] == "error":
        return "HTTP 异常"
    if item["escalated"]:
        return "转人工"
    if item["degraded"]:
        return "降级"
    if passed(row, arm):
        return "通过"
    if row["abstain"]:
        return "误附来源" if item["sources"] else "未明确拒答"
    if not item["fact"] and not item["expected_source"]:
        return "缺事实和来源"
    return "缺事实" if not item["fact"] else "缺目标来源"


def calls(row, arm):
    c = row[arm]["usage"]
    return f'{c["completed"]}/{c["requests"]}'


def change(a, b):
    return f"{a} → {b}" if a != b else a


def paired_table(report):
    rows = report["rows"]
    cases = cases_for(report["suite"])
    lines = [
        "| 题号 | 类型 | 自适应路径 | 请求完成数 / 发出数 | 联合判定 | 端到端秒数 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for case, row in zip(cases, rows, strict=True):
        label = "依据不足" if case["abstain"] else "可答"
        trace = row["adaptive"]["trace"]
        path = "直取" if DIRECT in trace else "完整"
        if any(v.startswith("retrieval_budget_") for v in trace):
            path = "预算降级"
        elif row["adaptive"]["mode"] == "error":
            path = "HTTP 异常"
        usage = change(*(calls(row, a) for a in ARMS))
        result = change(*(answer_code(row, a) for a in ARMS))
        ms = change(*(f'{row[a]["latency_ms"]/1000:.2f}' for a in ARMS))
        lines.append(f'| {row["id"]} | {label} | {path} | {usage} | {result} | {ms} |')
    return lines


def sensitivity(rows):
    """Post-hoc diagnostics only. The primary tests always include every pair."""
    stable = [
        r
        for r in rows
        if r["full"]["intent"] == r["adaptive"]["intent"]
        and r["full"]["agents"] == r["adaptive"]["agents"]
        and all(
            not r[arm]["degraded"]
            and not r[arm]["escalated"]
            and r[arm]["usage"]["completed"] == r[arm]["usage"]["requests"]
            for arm in ARMS
        )
    ]
    return len(stable), [sum(r[a]["usage"]["requests"] for r in stable) for a in ARMS]


def budget_audit(folder):
    """Replay elapsed-time bounds on old, complete full-route calls only.

    Summing optional model times omits queueing and lookups, so the number of
    early cutoffs is a lower bound. Remaining time includes non-model work and
    overestimates how much time is needed after retrieval. Neither is a score.
    """
    verify_folder(folder)
    waits, remaining = [], []
    total = failed_intents = failed_rewrites = 0
    for suite in SUITES:
        data = json.loads((folder / f"{suite}.json").read_bytes())
        for pair in data["rows"]:
            total += 1
            for arm in ARMS:
                steps = pair[arm]["steps"]
                failures = {s["phase"] for s in steps if not s["completed"]}
                if "intent" in failures:
                    failed_intents += 1
                    failed_rewrites += "rewrite" in failures
            item = pair["full"]
            steps = item["steps"]
            phases = [s["phase"] for s in steps]
            if (
                item["mode"] != "live"
                or item["latency_ms"] > 45_000
                or any(not s["completed"] for s in steps)
                or phases.count("answer") != 1
                or phases[-1] != "answer"
                or not set(phases[:-1]) <= {"intent", "rewrite", "rank"}
            ):
                continue
            wait = sum(s["ms"] for s in steps[:-1])
            waits.append(wait)
            remaining.append(item["latency_ms"] - wait)
    return {
        "full_count": total,
        "eligible": len(waits),
        "failed_intents_either_arm": failed_intents,
        "also_failed_rewrite": failed_rewrites,
        "cutoffs_ms": {
            cut: {
                "optional_over_limit": sum(ms > cut for ms in waits),
                "other_over_reserve": sum(ms > 45_000 - cut for ms in remaining),
            }
            for cut in (22_500, 27_000, 30_000, 33_750)
        },
    }


def by_domain(rows):
    fields = {
        "refund": "退款",
        "order": "订单",
        "account": "账户",
        "tech": "技术",
        "member": "会员",
        "delivery": "配送",
    }
    lines = [
        "| 领域 | 题数 | 自适应直取 | 发出请求（完整 → 自适应） | 联合通过（完整 → 自适应） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    grouped_costs = []
    for prefix, label in fields.items():
        group = [r for r in rows if r["id"].partition("-")[0] == prefix]
        if group:
            total = [sum(r[a]["usage"]["requests"] for r in group) for a in ARMS]
            grouped_costs.append(total)
            ok = [sum(passed(r, a) for r in group) for a in ARMS]
            direct = sum(DIRECT in r["adaptive"]["trace"] for r in group)
            lines.append(
                f"| {label} | {len(group)} | {direct} | {total[0]} → {total[1]} | {ok[0]} → {ok[1]} |"
            )
    require(all(r["id"].partition("-")[0] in fields for r in rows), "Unknown domain")
    if len(grouped_costs) == len(fields):
        wins = sum(a > b for a, b in grouped_costs)
        losses = sum(a < b for a, b in grouped_costs)
        full, adaptive = map(sum, zip(*grouped_costs, strict=True))
        if all(full > a for a, _ in grouped_costs):
            drop = [1 - (adaptive - b) / (full - a) for a, b in grouped_costs]
            lines.extend(
                [
                    "",
                    f"同领域的题可能相关。按领域汇总请求，{wins} 类减少、{losses} 类增加、{len(fields)-wins-losses} 类持平，双侧精确符号检验 p = {exact_mcnemar(wins,losses):.5g}。每次去掉一个领域，剩余五类的请求降幅在 {min(drop):.2%} 至 {max(drop):.2%} 之间。只有六个领域，此处仅检验结果是否集中在某一类。",
                ]
            )
    n, (before, after) = sensitivity(rows)
    if n and before:
        lines.extend(
            [
                "",
                f"补充核对只看两组意图和 Agent 相同、全部调用完成且无降级或转人工的 {n} 对，发出请求 {before} → {after}，减少 {1-after/before:.2%}。这是事后筛选，主表和通过条件始终使用全量样本。",
            ]
        )
    return lines


def failure_table(report):
    locations = {"full": "完整组", "adaptive": "自适应组"}
    lines = []
    for row in report["rows"]:
        for a in ARMS:
            item = row[a]
            failures = [s for s in item["steps"] if not s["completed"]]
            if failures:
                phases = "、".join(f'{s["phase"]} ({s["ms"]/1000:.2f}s)' for s in failures)
                kinds = "、".join(f"{k} × {v}" for k, v in item["failures"].items())
                if not kinds:
                    kinds = (
                        "共享预算耗尽"
                        if any(e.startswith("retrieval_budget_") for e in item["trace"])
                        else "请求中止或超时"
                    )
                lines.append(
                    f'| {row["id"]} | {locations[a]} | {phases} | {kinds} | {answer_code(row,a)} |'
                )
    if not lines:
        return ["本组全部模型调用完成。"]
    return [
        "| 题号 | 组别 | 未完成的阶段 | 记录类别 | 联合判定 |",
        "| --- | --- | --- | --- | --- |",
        *lines,
    ]


def render_case(folder, case_id):
    """Explain one frozen question, reading only the redacted projections."""
    verify_folder(folder)
    for suite in SUITES:
        cases = cases_for(suite)
        if not any(c["id"] == case_id for c in cases):
            continue
        report = json.loads((folder / f"{suite}.json").read_bytes())
        case = next(c for c in cases if c["id"] == case_id)
        row = next(r for r in report["rows"] if r["id"] == case_id)
        target = (
            "明确说明依据不足且不附来源"
            if case["abstain"]
            else f"命中规定事实并引用《{case['title']}》"
        )
        lines = [
            f"# {case_id} · {case['question']}",
            "",
            f"预期{target}。降级、转人工或接口异常均判失败。",
            f"模型为 `{report['model']}`，整轮上限 {report.get('timeout_s', 120)} 秒。"
            f"本题先运行{'完整组' if row['first']=='full' else '自适应组'}。",
            "",
            "| 组别 | 严格判定 | 实际来源 | 完成 / 发出 | 查库 | 新工单 | 用时 |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        labels = {"full": "完整组", "adaptive": "自适应组"}
        for arm in ARMS:
            item = row[arm]
            usage = item["usage"]
            sources = "、".join(item["sources"]) or "无"
            lines.append(
                f"| {labels[arm]} | {answer_code(row, arm)} | {sources} | {calls(row,arm)} "
                f"| {usage['lookups']} | {usage['writes']} | {item['latency_ms']/1000:.3f} 秒 |"
            )
        for arm in ARMS:
            item = row[arm]
            phases = [
                f"{s['phase']} {s['ms']} ms{'（未完成）' if not s['completed'] else ''}"
                for s in item["steps"]
            ]
            trace = " → ".join(item["trace"]) or "未记录"
            lines.extend(
                [
                    "",
                    f"**{labels[arm]}**",
                    "",
                    f"- 请求轨迹为 `{trace}`。",
                    "- 模型调用依次为 " + " → ".join(phases) + "。"
                    if phases
                    else "- 未发出模型请求。",
                ]
            )
        auto = row["adaptive"]
        trace = auto["trace"]
        delta = row["full"]["usage"]["requests"] - auto["usage"]["requests"]
        cost = (
            f"自适应组比完整组{'少' if delta>0 else '多'}发了 {abs(delta)} 次模型请求。"
            if delta
            else "两组发出的模型请求次数相同。"
        )
        lines.extend(["", cost])
        if DIRECT in trace:
            lines.append("原查询通过直取条件，跳过改写与重排。能否回答还要看后续的证据检查。")
        if "evidence_insufficient" in trace:
            lines.append("候选没有提供足够依据。即便检索命中，仍应拒答并隐藏来源。")
        if any(t.startswith("retrieval_budget_") for t in trace):
            lines.append("可选步骤用完共享时间。即便最后返回了正确事实和引用，仍要计入降级。")
        if "answer_unavailable" in trace:
            lines.append("全部生成尝试失败。业务层阻止了由此触发的自动建单。")
        if any(row[a]["usage"]["writes"] for a in ARMS):
            lines.append("本题没有主动请求人工服务。表中的写入均为意外写入，需单独排查。")
        return "\n".join(lines) + "\n"
    raise ValueError("Unknown frozen case")


def render(folder, *, local=False):
    metrics = verify_folder(folder)
    first = json.loads((folder / "faq.json").read_bytes())
    candidate = first.get("candidate", "adaptive")
    seconds = first.get("timeout_s", 120)
    lines = [
        f"# 检索路由的逐题 Live 对照（{seconds:g} 秒）",
        "",
        f"完整组使用 `full`，自适应组使用 `{candidate}`。模型为 `{first['model']}`。应用代码指纹为 `{first['code']}`。",
        "",
        "箭头左侧为完整组，右侧为自适应组。两组相同的值只写一次。直取仍执行最后的 Agent 回答和引用核验。题号对应项目中冻结的 [48 道回归题](../fixtures/evidence_faq.json)和 [24 道新问法](../fixtures/routing_unseen.json)。",
        "",
        "可答题须命中事实表达式且引用正确文档。依据不足题须明确表示无法确定且不附来源。接口失败、降级、转人工均按失败记。改写或重排失败后仍可能由原查询完成有效答复，因此调用完成数与业务通过数分开报告。详情见[评测方法](learning/04-retrieval.md)。",
    ]
    for suite in SUITES:
        report = json.loads((folder / (suite + ".json")).read_bytes())
        if local:
            review_local(folder, suite, report)
        name = "六类客服回归题" if suite == "faq" else "独立新问法"
        if candidate == "auto" and suite == "unseen":
            name = "新问法复测（已用于前一轮）"
        r = metrics[suite]
        stats = r["request_sign_test"]
        lines.extend(
            [
                "",
                f"## {name}",
                "",
                f'以每题请求数为准，自适应组有 {len(stats["wins"])} 题减少、{len(stats["losses"])} 题增加、{stats["ties"]} 题持平。双侧精确符号检验 p = {stats["p"]:.5g}。',
                "",
                *by_domain(report["rows"]),
                "",
                *paired_table(report),
                "",
                "### 未完成的模型请求",
                "",
                *failure_table(report),
            ]
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--check-local", action="store_true", help="Also verify raw journal scoring"
    )
    parser.add_argument("--output", type=Path)
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--case", metavar="ID", help="Show both traces for one frozen question")
    view.add_argument(
        "--budget-audit",
        action="store_true",
        help="Inspect a prior trial at 45s without model calls",
    )
    args = parser.parse_args()
    if args.check_local and (args.case or args.budget_audit):
        parser.error("Use --check-local with the paired report")
    if args.budget_audit:
        result = json.dumps(budget_audit(args.folder), indent=2) + "\n"
    elif args.case is not None:
        try:
            result = render_case(args.folder, args.case)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        result = render(args.folder, local=args.check_local)
    if args.output:
        with args.output.open("x", encoding="utf8") as out:
            out.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
