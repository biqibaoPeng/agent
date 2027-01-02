# 第三讲　识别用户要做什么，以及是否授权执行

**先做判断**　“怎么联系人工客服”， “之前始终没人接电话”， “请直接转人工”， “别转人工，我只想知道怎么算运费”。四句话都可能命中“人工或联系”特征，只有第三句给出了明确的转接请求。这里至少要分别判断主题、用户希望得到的帮助、能否触发写操作。

## 1　从 Pipeline 进入识别器

[IntentCategory](../../echomind/intent/models.py) 定义十类标签，覆盖咨询、投诉、办理、问候、转人工、技术、账单、账户、反馈和其他。物流是业务场景，分类仍可以落在咨询或账单上。最终的 `agents` 可以有多个元素。

沿着 [IntentRecognizer.recognize](../../echomind/intent/recognizer.py) 逐步观察。

1. `_cache_key` 包含清洗后的消息和最近三条历史。相同的“那要多久”在上一轮分别讨论退款或配送时不应复用同一结果。缓存最多 1,000 条，命中移至末端，超限淘汰最早项。
2. `priority_intent` 复核明确转接、渠道咨询、查单等高优先级路径。[patterns](../../echomind/intent/patterns.py) 负责上下文、实体和紧急度等规则，[boundaries](../../echomind/intent/boundaries.py) 处理容易混淆的用户表达。
3. 有稳定业务规则时 `_refine_label` 可直接返回。其余样本在 Live 下进入模型和示例检索，在 Demo 下使用本地判断。应用默认策略来自 `Settings.intent_strategy`，经 `Runtime.new_orchestrator` 注入。单独构造 `IntentRecognizer` 的构造函数默认值为 `static`，复现时务必显式指定策略。
4. `_vote_with_confidence` 中先处理明确命中、歧义和不可用情况。需要加权时，模型、示例或向量、模式三方的权重分别为 0.7、0.2、0.1。按类别累积置信度，带引导的路径会按可用权重归一化。低于默认 0.5 的结果可能进入 `other`。这个值是融合分数，未经概率校准。
5. Retrieval 策略再结合业务边界、可选样本库和服务语义复核。模型、支持库或动态细化失败时不把异常结果写入正常缓存。

## 2　Retrieval 到底检索什么

打开 [examples.py](../../echomind/intent/examples.py)。这里要找的是“类似的用户问法及其意图标签”。后面的知识检索要找能回答问题的文档。两者的输入相似，输出和评价指标不同。

- `terms` 统一 Unicode、大小写，切分英文词并抽取中文特征。`ExampleIndex` 使用带逆文档频率权重的单位向量和倒排表。出现频率越低的词通常越有区分度。未知词也进入长度归一化，避免只重合一个普通词就被判为完全一致。
- `_retrieve_intent_examples` 从模板构造索引，默认最多取 20 个邻居。`select_examples` 过滤低于 `max(0.10, 首条分数 × 0.25)` 的候选，每个标签至多四条，一共至多十条。这样单一大类不会占满提示。
- `_classify_with_examples` 可把相关前文和当前追问组合检索，再把筛过的示例交给模型。第一近邻也为融合提供一票，不能自动获得操作权限。

可直接运行下列小实验，看两个查询是否把正确的示例排到前面。样本极小，只用于理解打分。

```python
from echomind.intent.examples import ExampleIndex, select_examples

bank = ExampleIndex([
    ("退款多久能到账", "billing"),
    ("快递多久能送到", "query"),
    ("请帮我转人工", "escalation"),
])
for query in ["退款到账", "快递多久"]:
    print(query, select_examples(bank.search(query, 3)))
```

## 3　论文提供了哪个想法

[Dynamic Label Name Refinement，ACL 2025](https://aclanthology.org/2025.acl-short.3/) 研究少样本对话意图分类。粗标签在局部问题上可能很相似，先从相似示例判断这次要区分哪些类别，再细化标签描述，有机会帮助模型判断。项目保留[官方代码子模块](https://github.com/lilabgyutae/Dyanmic)和[对照驱动](../../benchmarks/intent/dynamic_label_benchmark.py)。论文原型、项目适配和实测指标分别记录在[参考资料](../REFERENCES.md)。

项目的 `dynamic` 路径只在近邻有竞争时调用 `_dynamic_refine_labels`。最高相似度达到 0.95 时跳过，竞争标签达到首位分数的 70% 才有细化的必要。输出仍要映射回固定枚举，失败回到原有分类路径。这样避免后面的路由和工单状态机接受临时标签。

在[早期五个数据集的同题对照](../evidence/intent_live/)中，`adaptive` 答对 845/1,022，`retrieval` 答对 848，`dynamic` 答对 849。后两者分别需要 1,007 和 1,058 次逻辑调用。额外 51 次只换来一题净收益，采用 Retrieval 作为应用默认值。逻辑调用按每个策略分别计数，同题输入相同时实际网关请求可以共享。

## 4　继续处理少数类别

先看混淆样本，再决定在哪个环节改。

| 失败样本类型 | 调整位置 | 需要守住的条件 |
| --- | --- | --- |
| 想问联系方式却被当作要求立即转接 | [service.py](../../echomind/intent/service.py) 和 [boundaries.py](../../echomind/intent/boundaries.py) | 只问渠道先提供指引 |
| 说联系失败、带拼写错误或间接找人 | [recovery.py](../../echomind/intent/recovery.py) | 补充识别机会，仍要检查明确授权 |
| 抱怨与请求办理混在一句话里 | [support.py](../../echomind/intent/support.py) 和 [contrast.py](../../echomind/intent/contrast.py) | 可选的 MiniLM 示例投票及竞争样例复核只在允许的场景介入 |
| 已分类为转人工却没有用户许可 | [permits_handoff](../../echomind/intent/recognizer.py) 和 [编排器](../../echomind/agents/orchestrator.py) | 再查原话，必要时先确认，不允许分类器独自决定写库 |

支持库和竞争样例联合开启属于增强配置。默认环境没有设置 `ECHOMIND_INTENT_SUPPORT_PATH`。开启 `ECHOMIND_INTENT_CONTRAST=true` 还需要配好支持库。样本来源和构建入口见 [build_intent_support.py](../../scripts/build_intent_support.py)。评测题和样本库需要分开，避免把答案变成检索输入。

## 5　如何判断优化有效

[增强配置主集](../evidence/intent_recovery.json)在 V5 与 V6 同题对照中从 949 提升到 960/1,022，纠正 12 题、新错 1 题，准确率增加 1.08 个百分点，Macro-F1 从 88.25% 到 90.15%。投诉命中仍是 49/57，误报从 8 降到 4，改善集中在精确率。

| 转人工子集 | 旧版 | 新版 | 结论的边界 |
| --- | ---: | ---: | --- |
| [默认配置](../evidence/intent_defaults_v6.json) | 15/25 | 16/25 | 实际默认只多识别一条 |
| [增强配置](../evidence/intent_recovery.json) | 16/25 | 21/25 | 双侧精确 McNemar p=0.0625，小样本证据有限 |
| [同源独立追加 800 条](../evidence/intent_generalization.json) | 268/300 | 288/300 | 剩余 500 条均无误报，仍需真实中文流量外部验证 |

```shell
python -m pytest -q tests/intent tests/benchmarks/test_intent_boundary_benchmark.py tests/benchmarks/test_recovery_evidence.py
python -m benchmarks intent
```

**答辩练习**　面试官说“转人工已经做到 96% 了吗”。可以回答“追加的 Bitext 同源样本中，300 个正例命中 288 个。默认配置的另一份 25 题专项命中 16 个。两份样本和配置不同，我会把默认性能、增强配置及触发工单的错误率分开报告”。

[上一讲](02-orchestration.md) · [下一讲　工具与知识检索](04-retrieval.md)
