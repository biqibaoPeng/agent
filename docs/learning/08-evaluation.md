# 第八讲　怎样设计一次能说服面试官的评测

**问题**　如果一次改造之后通过率从 80% 变成 90%，你如何知道是模型进步、样本更容易、重试更多，还是评分规则变了？先确定要验证的主张，再选择证据。

## 1　四层测试各检查什么

| 层次 | 如何运行 | 能发现的问题 |
| --- | --- | --- |
| 契约和行为回归 | `python -m pytest -q` | 接口变化、授权缺失、缓存污染、失败分支、并发覆盖 |
| 运行时评测 | `POST /eval/run` | 当前配置下意图和对话质量是否达到项目阈值 |
| 冻结证据复核 | `python -m benchmarks --jobs 2` | 数据、源码版本、逐题统计、成本或失败记录是否与归档一致 |
| 重新测量 | 使用对应工具的 `--measure` 或授权的 `--live` | 在本机、当前代码和新网关上重新计算结果，需新路径和预算 |

本轮结论在[结果报告](../RESULTS.md)。自动化测试通过意味着既定约束仍满足，覆盖率衡量执行到的代码行。两者都不能换算为真实用户满意度。

## 2　从 /eval/run 读到评分器

[接口处理](../../api/routes/evaluation.py)校验管理员权限和输入。Demo 要求每轮都有期望关键词，同一实例同时只接一个评测请求，冲突返回 429，最长等待 180 秒。`Runtime.evaluator()` 重新创建编排器与工具缓存，通过相同的 `Pipeline.configured` 装配策略。

[EndToEndEvaluator.run](../../echomind/evaluation/evaluator.py) 用独立的临时工单库和评测对话历史。与 `/chat` 相比，它直接进入 Pipeline，不会完整覆盖 ChatService 的 Redis 写回、外层超时和所有身份校验。多轮连续验收还要通过 HTTP 走真实路径。

- [IntentEvaluator](../../echomind/evaluation/intent.py) 计算准确率和 Macro-F1。整组意图在总报告中计作一项。准确率至少 0.75 且没有 provider_failed 的样本才算通过。
- Demo 逐轮检查期望关键词。Live 的 [LLMJudge](../../echomind/evaluation/judge.py) 对相关性、准确性、完整性和有用性评分，取算术平均，至少 0.75 且评审调用成功才能通过。两种模式均不能把已降级的一轮当作通过。
- 评审输入包含被允许的观测结果，隐藏预期答案和实际工单编号。模型裁判仍可能受语言风格或同源偏好影响，要用可计算的事实、来源和终态断言交叉验证。
- 配置基线报告后，某项平均分比历史低超过 0.05 会进入 `regressions`。这是工程阈值，不能代替统计显著性检验。

物流 Demo 的 `14/14` 是一项意图汇总加 13 项对话检查。另列意图时看内部 10 道分类题。不能把 14、10、13 简单相加当成独立样本。

## 3　指标的分母

**分类**　准确率为正确样本数除以总数。对某标签，精确率为 `TP/(TP+FP)`，召回率为 `TP/(TP+FN)`，F1 为两者的调和平均。Macro-F1 对各标签等权平均，少数类的退化不容易被多数类掩盖。转人工还要看实际误建单数量。

**检索**　假设有两道题。第一题的三篇标注文档中，只有一篇排到第一。第二题唯一的标注文档排在第六。则 Hit@1 是 1/2，Hit@10 是 2/2，而宏平均 Recall@10 是 `(1/3 + 1)/2 ≈ 66.67%`。nDCG@10 对越靠后的命中折扣越大，再除以理想排序得分。[rag_revision.quality](../../benchmarks/retrieval/rag_revision.py) 和 [hybrid_benchmark.ndcg_at](../../benchmarks/retrieval/hybrid_benchmark.py) 给出实际计分实现。

**多跳**　证据中包含答案字符串、模型最终 exact 命中、服务路径严格通过是三种不同信号。若答案没有进入候选，优先排查召回。如果已在候选中但被误读，检查结构化引用与字段抽取。出现重试时保留主结果，另报补测。

**工具**　任务最终状态、必要输出、权限和调用轨迹都要检查。`pass^k` 要求 k 次都成功。详见[物流课](06-support.md)。

**成本与稳定性**　同时看逻辑调用、实际上游请求、完成数、报告用量、分位数和降级率。P95 不能由各阶段 P95 相加得到。GPU 排队、冷启动、并发度、缓存是否预热都需单独记录。

## 4　做一次离线复核

在项目根目录运行。整套命令不需要模型密钥。

```shell
python -m benchmarks --list
python -m benchmarks archives
python -m benchmarks intent
python -m benchmarks retrieval ranking routing grounding
python -m benchmarks memory multihop privacy
python -m benchmarks shipping service
```

[检查清单](../../benchmarks/checks.json) 只列离线子命令。[执行器](../../benchmarks/__main__.py) 为每项启动独立进程，清除常用凭证变量，使用 Demo 环境，限制并发、子进程超时和可用参数。失败会显示命令与错误摘要并返回非零退出码。它用于运行受版本控制的可信脚本，无法提供执行任意第三方代码所需的沙箱隔离。

进一步核对历史提交时，在带完整历史的克隆中运行以下命令。

```shell
python -m benchmarks.archives.release --git
python -m benchmarks.shipping.verify_tau_checkpoint
```

[release.py](../../benchmarks/archives/release.py) 对照冻结摘要检查 248 个证据文件和 14 份输入。启用 `--git` 后，它从指定提交读取旧源码并核对原服务、原意图实现和模块摘要，无需切换分支。新的运行使用当前源码指纹。历史报告能被读取，不等于可以作为当前未完成任务的续跑检查点。

## 5　重做一份成对实验

1. 先写假设，如“补充联系失败表达会提高找人召回，同时不增加未经授权的工单”。固定主指标和保护指标。
2. 冻结题号、标签、去重规则和训练划分。把调参集、最终测试集、追加的独立样本分开。不要按结果好坏决定哪一题重试。
3. 两侧使用相同题目、模型、工具和配置，只更改想验证的因素。交替执行优先顺序，同题且输入完全相同的请求可共享一次响应。记录实际发送数，避免把逻辑调用全当成费用。
4. 输出“都答对、都答错、纠正、退步”。二元结果用配对 McNemar 检查差异，连续检索指标按题配对 bootstrap。小样本或多重探索要报告不确定性。
5. 核对质量、成本、延迟和最差情况。保留所有失败行、首次尝试和额外补测。把没有明显收益的方案保留为实验开关或历史记录。

### 可选的 Live 冒烟与重测

以下命令会发起真实模型请求并可能产生费用，需要先按[运行手册](../OPERATIONS.md)配置授权的网关。路径均为新的运行目录。不要使用旧归档作为写入目标。

```shell
python -m benchmarks.shipping.verify_shipping --probe
python -m benchmarks.intent.live_intent_benchmark --live --dataset shipping --limit 2 --concurrency 1 --directory logs/intent-smoke-new
python -m benchmarks.shipping.verify_shipping --live --report logs/shipping-new.jsonl
```

两题只能检查连通性和协议。若要对照完整增强策略，准备公开数据和支持库后用 [intent_focus](../../benchmarks/intent/intent_focus.py) 的 `--recovery` 模式。若要重测英文长文排序，先运行 [answer_quality](../../benchmarks/ranking/answer_quality.py) 生成当前版本的本地候选，再把新文件交给 [answer_live](../../benchmarks/ranking/answer_live.py)。具体准备步骤和资源要求见[运行手册](../OPERATIONS.md)。模型网关、权重和运行硬件变化都会影响可比性。

**毕业练习**　拿一条“我要投诉，之前一直联系不上客服”，写出期望标签、是否还需确认、允许的工具、应有的工单终态和故障路径。给出一个导致现有方案退步的反例。能够解释为什么需要这些断言，比背一个通过率更有价值。

[上一讲](07-reliability.md) · [结果报告](../RESULTS.md) · [面试答辩](../INTERVIEW.md)
