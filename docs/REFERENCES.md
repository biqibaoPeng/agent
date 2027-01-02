# 论文、代码与数据如何进入项目

这里收录在项目中实际用来设计、对照或评估的 2025、2026 年会议工作。每一项都给出论文入口、公开实现或数据、项目落点和采用边界。论文提供方法依据，EchoMind 的数值来自[本项目配对记录](RESULTS.md)。旧的工程基线、软件版本和数据集不受论文年份筛选限制。

## 一　意图识别

**[Dynamic Label Name Refinement for Few-Shot Dialogue Intent Classification](https://aclanthology.org/2025.acl-short.3/)，ACL 2025 Short Papers** · [作者仓库 Dyanmic](https://github.com/lilabgyutae/Dyanmic) · [FineEC-10](https://github.com/Liangchenrui/FineEC-10)

- 研究不同候选类别在局部近邻中的语义边界，使用检索示例帮助分类，歧义时细化标签名称。仓库保留了作者实现的 Git 子模块，[对照实验](../benchmarks/intent/dynamic_label_benchmark.py)支持公开数据和项目标签映射。
- 服务采用 [ExampleIndex](../echomind/intent/examples.py) 与 [IntentRecognizer](../echomind/intent/recognizer.py) 的示例引导。检索示例是默认策略，动态标签仍可选。五组 Live 对照中动态细化成本更高、只多对一题。
- [服务语义复核](../echomind/intent/service.py)、[拼写和办理边界](../echomind/intent/recovery.py)、[转人工许可](../echomind/agents/orchestrator.py)属于本项目的业务改造。官方论文结果、项目早期本地模型对照和后续 Live 服务实验不能合并成一次实验。

## 二　召回、阅读和路由

| 会议论文及公开实现 | 如何用，保留在哪里 | 没有覆盖的范围 |
| --- | --- | --- |
| [QuDAR](https://aclanthology.org/2026.acl-long.1791/)，ACL 2026，[公开代码](https://github.com/kaist-dmlab/QuDAR) | [核对作者公式](../benchmarks/retrieval/verify_qudar.py)，在 [fusion.py](../echomind/retrieval/fusion.py) 计算各通道首、次名分差并结合词法先验 | 没部署完整四路检索、训练与查询生成流程 |
| [SiReRAG](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f9668d223e713943634dce9c66e8f2c1-Abstract-Conference.html)，ICLR 2025，[代码和命题数据](https://github.com/SalesforceAIResearch/SiReRAG) | [关系索引实验](../benchmarks/grounding/index_sirerag.py)与[关联来源对照](../benchmarks/grounding/evaluate_sirerag.py)检查多文档证据覆盖 | 关联来源与公共语料临时库仅供实验，不能当作默认客服召回 |
| [Sufficient Context](https://proceedings.iclr.cc/paper_files/paper/2025/hash/33dffa2e3d2ab74a783d1a8c292f66d9-Abstract-Conference.html)，ICLR 2025，[项目与数据](https://github.com/hljoren/sufficientcontext) | 在 [evidence.py](../echomind/evidence.py) 中将“搜到相关文字”和“证据足够作答”分开，检查候选序号和引文 | 结构化约束无法证明答案的全部语义推论成立 |
| [AbstentionBench](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb122bfc3f0127a94ded048b5b03496f-Abstract-Datasets_and_Benchmarks_Track.html)，NeurIPS 2025 Datasets and Benchmarks，[公开代码](https://github.com/facebookresearch/AbstentionBench) | 用[作者评测参考](../benchmarks/grounding/abstention_reference.py)和 [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2) 子集检查可答与应拒答两侧 | 子集只用于评测，不宣称官方所有任务的得分 |
| [RAGRouter](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1759a83b007f0685c3fbc460fa1b6395-Abstract-Conference.html)，NeurIPS 2025，[代码与已发布数据](https://github.com/OwwO99/RAGRouter) | [路由复现实验](../benchmarks/routing/ragrouter_reference.py)考察不同请求是否值得增加检索成本。[线上策略](../echomind/retrieval/routing.py)采用校准语料、证据强度和剩余预算 | 没有部署论文的多模型路由器。项目测量的是同一服务内的路径选择 |
| [RankLLM](https://sigir2025.dei.unipd.it/detailed-program/paper?paper=be6c7b094f88532b6c6b35bbcd525ee8)，SIGIR 2025 工具论文，[排序工具包](https://github.com/castorini/rank_llm) | 借鉴列表比较思路，[ranking.py](../echomind/retrieval/passages/ranking.py) 实现有界候选、序号检查、失败回退。对照原查询与同预算改写 | 未直接依赖该工具包在线运行，双指令、来源去重和保护本地高位候选是项目组合方案 |

### 检索和意图公开数据

| 资源 | 如何使用 |
| --- | --- |
| [BeIR/FiQA](https://huggingface.co/datasets/BeIR/fiqa) | 英文长文开发与测试。500 题开发集用于选择参数，648 题测试集用于配对报告。100 题阅读子集包含在这 648 题中 |
| [mteb/EcomRetrieval](https://huggingface.co/datasets/mteb/EcomRetrieval) 与 [Multi-CPR](https://github.com/Alibaba-NLP/Multi-CPR) | 商品检索 1,000 题，固定 200 题试验子集及 800 题其余样本，分别报告变化 |
| [Bitext 客服数据](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | 投诉、联系真人和办理场景的专项迁移。追加集与旧样本去重，但同源样本仍共享写作风格 |
| [FineEC-10](https://github.com/Liangchenrui/FineEC-10)、CureKart、SofMattress | 通过[加载与标签映射](../benchmarks/intent/dynamic_label_benchmark.py)转成项目任务。加上中文客服和物流构成五组主集，故 1,022 条并非全为外部公开数据 |

下载路径与摘要见 [prepare_retrieval_assets.py](../scripts/prepare_retrieval_assets.py)、[retrieval_corpus.py](../benchmarks/retrieval/retrieval_corpus.py) 和 [intent_focus_split.py](../benchmarks/intent/intent_focus_split.py)。复算历史结果不必重新下载大语料。

## 三　记忆和上下文

- **[LongMemEval](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html)，ICLR 2025** · [公开代码](https://github.com/xiaowu0162/LongMemEval) · [清洗数据](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)。用作者工具对照相关会话命中与时间条件。[memory_reference.py](../benchmarks/memory/memory_reference.py) 固定上游版本与文件摘要。419 道有效题中，两侧前三条取齐证据均为 306，不能宣称在这个指标上有提升。
- **[Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fd1eff9dd295df50a41f2521942fa31d-Abstract-Conference.html)，ICLR 2026** · [MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) · [数据](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench)。借用公开任务和作者评分方法，[选择器](../benchmarks/multihop/benchmark_episode_paths.py)与[阅读器](../benchmarks/multihop/read_episode_paths.py)分开计量。时间优先、带主体限制的关系查找、最多四条证据和冲突停止规则属于本项目实现。
- **[LightMem](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a05b72653ec5b473732129829ae04195-Abstract-Conference.html)，ICLR 2026** · [公开代码](https://github.com/zjunlp/LightMem)。参考分阶段记忆处理与节制写入的思路，先[核对参考实现](../benchmarks/memory/lightmem_reference.py)，再用 [SummaryBudget](../echomind/memory/summary_budget.py) 控制摘要和回退。Redis 乐观事务、消息编号和本地待补写队列是后端可靠性工程。

## 四　工具、状态和最小披露

- **[τ-bench](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b126cc38b8638e07bef37e7b2bb72bf-Abstract-Conference.html)，ICLR 2025** · [代码与数据](https://github.com/sierra-research/tau-bench) · [固定零售任务](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/retail/tasks_test.py)。[官方行为对照](../benchmarks/shipping/verify_tau_shipping.py)与[项目任务评分](../benchmarks/shipping/tau_shipping_score.py)分开。沿用终态和必要输出验收、pass^k，在物流上增加逐步里程碑和权限检查。20 个本地任务的成绩属于 EchoMind。
- **[CI-Work](https://aclanthology.org/2026.acl-industry.103/)，ACL 2026 Industry Track** · [代码与数据](https://github.com/microsoft/CI-Work)。借用按上下文区分应提供与应保留信息的思路，[隐私评测](../benchmarks/privacy/benchmark_privacy.py)既查发给模型的上下文，也查最终回复。服务只保留[按用途筛选历史](../echomind/memory/privacy.py)的策略。
- **[Agent Security Bench](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5750f91d8fb9d5c02bd8ad2c3b44456b-Abstract-Conference.html)，ICLR 2025** · [代码与数据](https://github.com/agiresearch/ASB)。使用正常任务和工具角色构造[授权边界测试](../benchmarks/privacy/check_privacy_boundary.py)。[ToolRegistry](../echomind/tools/registry.py)在处理器、降级和缓存前校验角色。该结果只描述权限回归用例。

## 五　答辩时如何说清贡献

先指出论文中具体借用的步骤，再展示项目中的不同约束，最后给出同题对照和保留决定。例如，动态细化的思路有论文和代码支持，项目实测发现额外调用收益很小，因此默认保留检索示例。工单事务、缓存版本、启动时清理和可观测性等后端设计直接来自工程问题，不需要为每个实现附会一篇论文。

[学习地图](README.md) · [实测与局限](RESULTS.md) · [重新运行](OPERATIONS.md)
