# EchoMind 近两年顶会论文分类清单

## 筛选口径

本次清单覆盖 2025 年 1 月 1 日至 2026 年 12 月 27 日，收录已经正式发表在 ICLR、NeurIPS、ACL、NAACL 等主要计算机会议主会或正式评测赛道的论文。各条目区分完整代码、公开提示词与实验资产。对只有提示词的工作，实施时另选具有公开代码和数据的论文作为复现依据。

论文按 EchoMind 的源码模块整理，优先选择能够转化为工程改造或评测方法的工作。论文链接使用官方会议页面，代码和数据链接使用作者或组织的公开仓库。

## 项目模块和源码边界

| 项目模块 | 主要源码 |
| --- | --- |
| HTTP 请求、请求生命周期和 Agent 编排 | `api/main.py`、`api/service.py`、`agents/agent_orchestrator.py` |
| 意图识别与路由 | `core/intent_recognizer.py`、`core/intent_examples.py` |
| RAG 知识库和混合检索 | `mcp/knowledge_base.py`、`core/lexicon.py`、`core/retrieval_fusion.py` |
| 工具调用、缓存、超时和熔断 | `mcp/tool_manager.py` |
| Redis、多层记忆和上下文 | `memory/conversation_memory.py` |
| 监控、评测和安全 | `monitor/performance_monitor.py`、`evaluation/`、`tests/` |
| 物流 Skill 和领域 Agent | `core/shipping.py`、`skills/shipping_support/`、`agents/` |

## 1. 意图识别和动态标签

### Dynamic Label Name Refinement for Few-Shot Dialogue Intent Classification

- 会议：ACL 2025，Short Papers
- 方法：检索与当前输入相似的示例，按原始意图分组，再在分类前动态生成更清晰的临时标签名，最后映射回原始标签。
- 对 EchoMind 的对应：`core/intent_examples.py` 负责示例检索，`core/intent_recognizer.py` 负责分类和标签还原。当前项目已经保留自研策略和动态标签策略的开关。
- 建议借鉴：把临时标签保存为结构化对象，同时记录原始标签、示例集合、细化标签和最终置信度。评测时同时报告原始意图准确率、业务路由准确率和额外模型调用成本。
- 代码和数据：[ACL 2025 官方论文](https://aclanthology.org/2025.acl-short.3/) · [作者代码](https://github.com/lilabgyutae/Dyanmic)

## 2. Agent 编排、请求链路和工具契约

### AGENTIF: Benchmarking Instruction Following of Large Language Models in Agentic Scenarios

- 会议：NeurIPS 2025，Datasets and Benchmarks Track
- 方法：收集 50 个 Agent 任务中的 707 条人工标注指令，将工具规范、输出限制和条件约束拆成可执行的评测项，并结合代码评测、模型评测和混合评测。
- 对 EchoMind 的对应：`AgentOrchestrator` 的路由、工具选择和最终回复都可以拆成约束项。`MCPToolManager` 的参数校验可以直接成为代码评测的一部分。
- 建议借鉴：为每种 Agent 增加约束清单，分别统计路由正确率、工具参数通过率、引用要求通过率、拒答条件通过率和最终任务完成率。
- 代码和数据：[NeurIPS 2025 官方论文](https://papers.neurips.cc/paper_files/paper/2025/file/51bb3a8a33610a25aae074bfc51b1b1f-Paper-Datasets_and_Benchmarks_Track.pdf) · [官方代码](https://github.com/THU-KEG/AgentIF) · [公开数据集](https://huggingface.co/datasets/THU-KEG/AgentIF)

### SCUBA: Salesforce Computer Use Benchmark

- 会议：ICLR 2026
- 方法：在 Salesforce 沙箱中评测企业 CRM 的信息检索、数据修改、流程自动化和故障排查，并记录任务完成率和中间里程碑。
- 对 EchoMind 的对应：物流查询、改址、签收争议和工单升级可以用同样的中间状态思想建模。请求链路不再只检查最后一句回复，也检查订单状态和工单状态是否符合目标。
- 建议借鉴：给物流任务定义状态机和里程碑，例如识别订单号、读取当前状态、校验权限、执行写入、返回审计编号。测试结果同时记录最终成功率、里程碑通过率和无效工具调用数。
- 代码和数据：[ICLR 2026 官方论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/29c8c615b3187ee995029284702d3f43-Abstract-Conference.html) · [官方仓库](https://github.com/SalesforceAIResearch/SCUBA)

## 3. RAG、检索路由和混合排序

### RAG-DDR: Optimizing Retrieval-Augmented Generation Using Differentiable Data Rewards

- 会议：ICLR 2025
- 方法：通过端到端的数据奖励，让检索、知识精炼和生成模块对最终回答质量共同负责，减少只优化单个模块造成的偏差。
- 对 EchoMind 的对应：当前 `KnowledgeBase`、`retrieval_fusion.py` 和回答生成仍以分阶段规则为主。该方法适合作为离线训练或重排序实验，不建议直接替换线上规则。
- 建议借鉴：保留当前 FTS5、向量检索和 RRF 回退，先用离线回答质量作为奖励训练一个轻量重排序器，再与固定融合权重做 paired ablation。
- 代码和数据：[ICLR 2025 官方论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1a87980b9853e84dfb295855b425c262-Abstract-Conference.html) · [官方代码](https://github.com/OpenMatch/RAG-DDR)

### SiReRAG: Indexing Similar and Related Information for Multihop Reasoning

- 会议：ICLR 2025
- 方法：同时建立相似信息和相关信息的索引结构。相似关系保证语义召回，相关关系通过实体和命题连接支持跨文档推理。
- 对 EchoMind 的对应：当前混合检索把 Chroma 向量结果和 SQLite FTS5 结果融合，尚未显式表示订单、运单、状态和工单之间的关系。
- 实验进展见[2Wiki 关系检索对照](RELATED_RETRIEVAL.md)。复用作者实体分组和评分函数，另加原文名称连接。800 题中前五块取齐支持文档由 275 提高到 760。仅用原文已达到 752，加入命题分组的净增未达到统计显著。物流仍缺少适合连接的经授权业务记录，不能用公共知识库串联私人订单。
- 代码和数据：[ICLR 2025 官方论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f9668d223e713943634dce9c66e8f2c1-Abstract-Conference.html) · [官方代码和语料](https://github.com/SalesforceAIResearch/SiReRAG)

### Sufficient Context: A New Lens on Retrieval Augmented Generation Systems

- 会议：ICLR 2025
- 方法：判断检索上下文是否已经足以回答问题，把“召回不全”和“模型没有使用证据”分开，并据此执行选择性生成或拒答。
- 对 EchoMind 的对应：当前项目已经记录检索得分、来源标题和引用情况，但缺少证据充分性门禁。
- 建议借鉴：在回答前增加 evidence sufficiency 判定。政策条款缺少关键条件时返回澄清或转人工，避免模型根据相似片段补全事实。
- 资料：[ICLR 2025 官方论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/33dffa2e3d2ab74a783d1a8c292f66d9-Abstract-Conference.html) · [作者公开提示词](https://github.com/hljoren/sufficientcontext)。仓库没有提供完整运行管线，项目借鉴其判断标准，外部评测采用下列有公开代码和数据的工作。

### AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions

- 会议为 NeurIPS 2025 Datasets and Benchmarks Track。
- 分别标注是否应当拒答、实际是否拒答和作答质量，覆盖信息不足等情况。EchoMind 复用作者选定的 SQuAD 2.0 子集、数据适配器、关键词检测及标签评估，增补来源核验和事实匹配。
- 公开材料见 [NeurIPS 2025 论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb122bfc3f0127a94ded048b5b03496f-Abstract-Datasets_and_Benchmarks_Track.html)、[作者代码](https://github.com/facebookresearch/AbstentionBench/tree/e29184174c69bc95139b8c33dcca09aacab9442a)、[数据说明](https://huggingface.co/datasets/facebook/AbstentionBench)与 [SQuAD 2.0 原始数据](https://huggingface.co/datasets/rajpurkar/squad_v2)。

### RAGRouter: Learning to Route Queries to Multiple Retrieval-Augmented Language Models

- 会议：NeurIPS 2025，Main Conference Track
- 方法：将查询、检索文档和候选模型的 RAG 能力共同编码，用对比学习选择更适合当前证据的模型，并提供阈值机制控制延迟和成本。
- 已按作者代码重训 WebQ local。用训练集挑选的最佳固定模型在 240 道测试题中答对 113 道，路由器答对 132 道。数据来自作者提供的候选模型标签。运行时发现同一权重的预测会随分批方式变化，[复现报告](RAG_ROUTING.md)同时给出逐条推理的诊断。
- EchoMind 接入第 4.3 节按成本排序、在距离最高分一定范围内挑选路径的方法。项目只使用一个 Live 模型，自行设计中文客服资料的支持分，选择原查询直取或改写后重排。业务 Agent 仍按原有意图分工。使用[真实模型对照](RAG_ROUTING_CASES.md)与[失败复盘](RAG_ROUTING_ATTEMPT1.md)分别核对成本、回答与写入。
- 代码和数据见 [NeurIPS 2025 正文第 4.3 节](https://papers.neurips.cc/paper_files/paper/2025/file/1759a83b007f0685c3fbc460fa1b6395-Paper-Conference.pdf)与[作者仓库固定提交](https://github.com/OwwO99/RAGRouter/tree/808fef7568443e41394ea8197112b1a9c24e5ca1)。作者提供 15 个候选模型在有无检索时的历史答题标签。训练路由器无须启动这些生成模型。

### QuDAR: Query-Wise Dual-Perspective Adaptive Retrieval

- 会议：ACL 2026
- 方法：利用每路检索结果 top-1 和 top-2 的 margin 估计当前查询的检索可靠性，再做 query-wise 融合。
- 对 EchoMind 的对应：`core/retrieval_fusion.py` 已接入 score normalization、margin softmax 和 0.65/0.35 先验。`scripts/verify_qudar.py` 使用官方固定提交逐项核对，10,891 个权重和融合值的最大绝对误差为 0。
- 建议借鉴：保留双路实现和 RRF 回退，继续用公开集判断动态权重是否稳定。现有 EcomRetrieval 和 FiQA 结果说明动态权重的收益依赖数据集，不能直接宣称普遍提升。
- 代码和数据：[ACL 2026 官方论文](https://aclanthology.org/2026.acl-long.1791/) · [官方仓库固定提交](https://github.com/kaist-dmlab/QuDAR/tree/0702721e82799d0489850d3f94ac787da43436ad)

## 4. Redis、多层记忆和上下文管理

### LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory

- 会议：ICLR 2025
- 方法：从信息抽取、多会话推理、时间推理、知识更新和 abstention 五个维度评测长期交互记忆，并将记忆系统拆成 indexing、retrieval 和 reading 三阶段。
- 对 EchoMind 的对应：`memory/conversation_memory.py` 管理 Redis 工作记忆、历史压缩、用户画像和 Chroma 情景记忆。
- [实验记录](MEMORY_EVALUATION.md)使用作者 BM25 索引和评分函数复算 LongMemEval-S 全部 500 题，项目再用相同的用户历史对比语义前三和时间重选。另在中文业务集分别检查证据覆盖、答案与拒答。
- 代码和数据：[ICLR 2025 官方论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html) · [官方仓库](https://github.com/xiaowu0162/longmemeval)

### LightMem: Lightweight and Efficient Memory-Augmented Generation

- 会议：ICLR 2026
- 方法：以较低的 token、API 调用和运行时间成本完成记忆提取、存储、检索和更新，并在 LongMemEval 上评测记忆质量。
- 对 EchoMind 的对应：当前 Redis 和 Chroma 记忆层已经分离，但上下文压缩和长期记忆更新仍可产生较多重复调用。
- 已复现作者的 512 token 缓冲与角色筛选，并在 EchoMind 中保留用户陈述、缩短重复的助手说明。只保留用户会删掉完整问答对里的 51 条助手标注。详见[公开数据、输入审计与 Live 用量](LIGHTMEM_EVALUATION.md)。
- 代码和数据：[ICLR 2026 官方论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a05b72653ec5b473732129829ae04195-Abstract-Conference.html) · [官方仓库](https://github.com/zjunlp/LightMem)

### MemoryAgentBench: Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions

- 会议：ICLR 2026
- 方法：以增量多轮交互评测准确检索、test-time learning、长程理解和选择性遗忘四项能力。
- [项目对照](MEMORY_EVALUATION.md)接入作者的冲突更新集和评分函数，对四种历史长度、单跳及多跳共 800 问检查答案覆盖，再让 Live 模型阅读固定小样本。这个指标只反映能否选出更新后的证据。旧归档仍保留，用户要求删除数据需要单独的处理机制。
- 代码和数据：[ICLR 2026 官方论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fd1eff9dd295df50a41f2521942fa31d-Abstract.html) · [官方仓库](https://github.com/HUST-AI-HYZ/MemoryAgentBench) · [数据集](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench)

## 5. 工具状态、策略遵循和物流客服

### τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains

- 会议：ICLR 2025
- 方法：把用户模拟器、领域 API、政策文档和数据库目标状态放进同一评测环境，用最终状态和 pass^k 衡量成功率与多次运行稳定性。
- 对 EchoMind 的对应：物流 Skill、只读知识工具、工单查询、并发建单和版本冲突测试已经具备同类工程要素。
- 建议借鉴：为物流任务定义数据库目标状态，例如改址前后、查件状态和人工工单状态。每个任务运行多次，报告成功率、pass^k、工具参数错误和不必要调用次数。
- 代码和数据：[ICLR 2025 官方论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b126cc38b8638e07bef37e7b2bb72bf-Abstract-Conference.html) · [官方仓库](https://github.com/sierra-research/tau-bench)

## 6. Agent 安全、工具越权和企业隐私

### Agent Security Bench (ASB): Formalizing and Benchmarking Attacks and Defenses in LLM-based Agents

- 会议：ICLR 2025
- 方法：覆盖电商、金融等 10 个场景、400 多个工具和多种 prompt injection、记忆投毒及工具攻击，并同时评测攻击成功率和防御效果。
- 对 EchoMind 的对应：`MCPToolManager` 的工具白名单、参数校验、超时和熔断属于运行时防线，知识库和 Redis 记忆属于需要防投毒的输入面。
- [本项目验证](PRIVACY_EVALUATION.md)从 51 个正常任务和 20 个普通工具提取角色分配，调度使用无副作用的函数。统计同角色、不同角色、缺少角色和预热后访问。另测历史和文档中的文字没有授权能力。这里没有复跑完整攻击实验。
- 代码和数据：[ICLR 2025 官方论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5750f91d8fb9d5c02bd8ad2c3b44456b-Abstract-Conference.html) · [官方代码](https://github.com/agiresearch/ASB)

### CI-Work: Benchmarking Contextual Integrity in Enterprise LLM Agents

- 会议：ACL 2026，Industry Track
- 方法：在企业 Agent 场景中区分应当传递的必要信息和需要保护的敏感信息，评测多实体上下文下的隐私效用权衡。
- 对 EchoMind 的对应：用户画像、历史对话和工单信息都可能进入上下文。日志、引用和审计记录也需要避免泄露无关用户数据。
- [本项目验证](PRIVACY_EVALUATION.md)使用作者公开的 122 组任务及字段使用率统计代码，分别测量必要信息保留与敏感信息可见性。单独保留混合来源对照。Live 评测用自建中文客服问题，公开样本只在本地回放。
- 代码和数据：[ACL 2026 官方论文](https://aclanthology.org/2026.acl-industry.103/) · [官方仓库](https://github.com/microsoft/CI-Work)

## 7. RAG 和 Agent 的评测集

### RAG-IGBench: Innovative Evaluation for RAG-based Interleaved Generation in Open-domain Question Answering

- 会议：NeurIPS 2025，Datasets and Benchmarks Track
- 方法：提供公开的检索增强多模态问答数据和文本、图像一致性指标。它不是 EchoMind 现有文本物流场景的直接替代集，更适合作为多模态扩展时的参考。
- 对 EchoMind 的对应：可借鉴其数据分层、证据一致性和生成质量分开计分的思路。当前项目仍应优先使用内部政策集、EcomRetrieval、FiQA 和物流专项集。
- 建议借鉴：在现有评测中增加证据一致性、来源正确率和回答完整性三个维度，避免只看 Hit@1 或字符串相似度。
- 代码和数据：[NeurIPS 2025 官方论文 PDF](https://papers.neurips.cc/paper_files/paper/2025/file/b0a4b3e384b4554e65a47ad1f6b0310a-Paper-Datasets_and_Benchmarks_Track.pdf) · [官方仓库](https://github.com/USTC-StarTeam/RAG-IGBench) · [数据集](https://huggingface.co/datasets/Muyi13/RAG-IGBench)

## 8. 推荐复现优先级

各阶段的指标、回退方案和验证结果见[按模块推进的验收记录](MODULE_OPTIMIZATION_PROGRESS.md)。

| 优先级 | 论文 | 当前最适合的改造 |
| --- | --- | --- |
| P0 | Dynamic Label Name Refinement | 对意图标签细化、路由准确率和额外模型调用做统一对照 |
| P0 | QuDAR | 保留 RRF 回退，用公开集和 paired ablation 判断动态权重是否稳定 |
| P0 | τ-bench | [物流状态、工具顺序、工单持久化与 pass^k 对照](TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md) |
| P1 | Sufficient Context、AbstentionBench | [核实回答来源并对比中文客服与公开拒答评测](RAG_EVIDENCE_SUFFICIENCY.md) |
| P1 | RAGRouter | [作者实现的 WebQ 复现、客服 Live 成本对照和跨库检查](RAG_ROUTING.md) |
| P1 | LongMemEval / MemoryAgentBench | [作者检索复现、项目对照与跨会话验证](MEMORY_EVALUATION.md) |
| P1 | ASB / CI-Work | [角色调度、无关历史和敏感字段的成对评测](PRIVACY_EVALUATION.md) |
| P2 | SiReRAG | [公开语料的六组检索、Live 阅读和二次建库复查](RELATED_RETRIEVAL.md)，保留可选入口 |
| P2 | LightMem | [摘要调用、输入 token、跨会话记忆和 Redis 并发验证](LIGHTMEM_EVALUATION.md) |

## 结论

现有结果中，意图识别继续使用 Retrieval，动态标签细化保留为实验对照。混合检索保留旧融合方式供回退。物流用工具状态和里程碑判定，记忆与隐私分别核对原文、身份、写入和模型可见字段。公开关系索引与客服默认链路分开验收，各项结论均按实际运行的试题和调用范围报告。

所有论文方法都应保留旧策略、固定候选、逐条 trace 和回退开关。只有在同一批数据、同一模型和同一成本预算下完成 paired ablation，才能把论文方法的收益与业务规则、向量模型和工具链路的影响分开。

