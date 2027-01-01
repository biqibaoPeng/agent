# EchoMind 第六轮优化｜转人工、业务意图与检索质量

> 本文对应 [V6 提交 0cf217d](https://github.com/biqibaoPeng/agent/commit/0cf217ddfe1f252217506c51bd8a68d38e3ab332)。在最新分支使用 `python -m scripts.verify_v6_archive` 核验历史存档。本文中与旧版源码绑定的 `--check-code` 命令需在对应提交运行。当前检索对照和复跑步骤见[第七轮报告](INTENT_RAG_V7.md)。

本轮在 [V5 快照 b6e6dfd](https://github.com/biqibaoPeng/agent/commit/b6e6dfd9245ad3c929ee4c382f68718af1a1f1d6) 的基础上保留 Retrieval，重新运行开关两侧的代码。下面的差值均取自同一批问题、同一轮测量。上轮数字仅用于解释为什么选择这些问题。

| 目标 | V5 同轮基线 | V6 | 判断 |
|---|---:|---:|---|
| 增强配置主集转人工召回 | 16/25 | 21/25 | 多发现 5 人，两侧各有 1 条误报。正例少，配对 p=0.0625 |
| 默认配置转人工召回 | 15/25 | 16/25 | 单独对照同一批 25 个正例，未加载示例库和竞争示例 |
| 新抽 Bitext 找人召回 | 268/300 | 288/300 | 多发现 20 人，另 500 条中均无误报，p=0.00000191 |
| 主集咨询和办理互相误判 | 24 | 18 | 减少 25%，公开下单问题仍然困难 |
| FiQA 新索引首条命中 | 285/648 | 319/648 | 净增 34 题，检索 P50 降低 11.25% |
| FiQA 存量索引首条命中 | 285/648 | 297/648 | 不改文档 ID，增益较小 |
| 中文商品首条命中 | 561/1,000 | 568/1,000 | 空结果 17 → 14，三项指标的差值区间都跨零 |

**如何解释这些结果**　找人专项和 FiQA 新库的收益最可信。主集的变化主要在英文客服，中文 100 条仍为 99 条正确。商品检索只有小幅改善。没有把专项准确率、模型调用成功率或离线检索分数当作整个客服的解决率。

## 1. 从用户一句话到工单

### 1.1 为什么要分开识别和授权

“我联系不上人工客服”表达了需求，但用户还没有确认要创建工单。“我想查客服的电话”只需要联系方式。如果单纯给“客服”这个关键词加权，两种情况都容易被当作可以建单的请求。

1. [IntentRecognizer.priority_intent](../core/intent_recognizer.py) 先处理已有高优先级规则和工单号。只在 Retrieval 并开启服务复核时，才用 [contact_intent](../core/service_recovery.py) 补充识别。只修复短话术中的有限词汇和连写，候选修复必须唯一，修复后仍须满足找人语法。对拒绝、引用、历史描述、费用或联系方式另行判断。
2. 普通请求沿用原本的示例检索和模型分类。`commerce_review` 利用具体动作和条件修正咨询、办理、评价边界。例如有明确日期的送货安排偏向办理，条件式下单问题偏向咨询。投诉、退款、支付等明确业务不由这些泛化词覆盖。
3. 对原判为投诉、仅表达服务无效的短消息，`breakdown_evidence` 只在无会话历史、模型正常且有示例库时尝试二次投票。要求转人工票占比至少 0.90、相似度至少 0.68。订单、账号、支付、产品损坏等实际问题有否决条件。投票失败可回到原路径。
4. [AgentOrchestrator](../agents/agent_orchestrator.py) 仍依据原始用户消息判断是否具备建单权限。拼写修复、模型标签、训练示例都不能授权写入。间接请求先返回 `handoff_confirmation`，流程咨询可以返回 `handoff_guidance`。用户明确要求转人工后，才进入已有的工单与幂等流程。

### 1.2 对照设计与主集

[首批评测](../evaluation/intent_focus.py) 包含 2,726 个位置。两侧使用相同的 1,179 条训练示例、竞争示例、模型和标签映射。每题交替先跑的版本，只有请求完全相同才共享一次真实 Responses 输出，不跨问题复用。模型名按网关返回记录为 `gpt-6.1-sol`。本轮没有使用本地生成模型。

首批保存了 2,429/2,429 个已完成的 Live 请求。终端中断时最近的检查点已保存 1,947 次调用，恢复时复核源码和划分，沿用已落盘的行。另一次独立抽样 800 条，完成 449/449 次调用。规则直接返回和同题共享使请求总数小于两组位置数之和的两倍。仓库记录标签、顺序、状态、计数及摘要，不保存密钥和完整模型对话。

| 主集 | V5 正确 | V6 正确 | 变化 |
|---|---:|---:|---:|
| 中文客服 100 | 99 | 99 | 0 |
| 物流 10 | 10 | 10 | 0 |
| FineEC 200 | 192 | 192 | 0 |
| CureKart 459 | 417 | 428 | +11 |
| SofMattress 253 | 231 | 231 | 0 |
| 合计 1,022 | 949 | 960 | +11 |
| 主集去重 1,017 | 944 | 955 | +11 |

- 准确率 92.86% → 93.93%，同题差值 +1.08 个百分点，95% 区间为 [+0.49, +1.76]。Macro-F1 从 88.25% 提至 90.15%。12 题纠正、1 题退步，双侧精确 McNemar p=0.00342。
- 转人工的召回 64% → 84%，精确率 94.12% → 95.45%。两侧都将 SofMattress 中一句明确要求连接坐席、标注为办理的话识别为转人工。保留原始标注计为误报。CureKart 中仍有 4 条漏判，分别是极短的联系词、号码无效、无用、投诉。此类短句本身缺乏明确授权。
- 投诉召回均为 49/57，误报从 8 条降至 4 条，精确率 85.96% → 92.45%。咨询误判为办理 10 → 7，办理误判为咨询 14 → 11。唯一新增错误将一句含有重复主语的购买意愿判为咨询，金标为办理。上轮的 23 次混淆和本轮的 24 次基线来自不同 Live 运行。
- 64 条边界用例两侧全部正确。子集和主集去重结果均来自同一批预测，不能再相加。

完整结果见[首批记录](evidence/intent_recovery.json)。主集此前参与过故障分析，属于回归集。

### 1.3 如何判断有没有记住测试样本

沿用原始映射，`contact_human_agent` 是转人工，`contact_customer_service` 是咨询。两批新样本按预定类别配额与哈希顺序选取，排除规范化后与训练、模板、竞争示例、上一批评测重复的文本及标签冲突，代码会校验样本摘要。它们来自同一公开 Bitext 数据源，存在相似模板，均提高了少数类比例。

| Bitext 子集 | V5 → V6 正确数 | Macro-F1 | 转人工真阳性 | 用途 |
|---|---:|---:|---:|---|
| 既有两批 540 | 487 → 494 | 92.62% → 93.94% | 19 → 19 / 20 | 回归 |
| 第五轮专项 500 | 414 → 484 | 88.73% → 96.66% | 83 → 99 / 100 | 回归 |
| [本轮首批 600](../evaluation/intent_recovery_split.py) | 484 → 535 | 88.34% → 92.79% | 82 → 88 / 100 | 首版 Live，后续用于错误分析 |
| [独立追加 800](../evaluation/contact_generalization.py) | 571 → 721 | 82.66% → 91.00% | 268 → 288 / 300 | 最终版 Live，同源留出 |

首批 600 条仍有 12 个找人漏判。冻结追加组后，针对连写、介词拼错和“不知道如何联系”增加了有约束的早期规则，同时保留对拒绝和否定的检查。复核首批 2,726 个位置，只有这 600 条里的 9 个结果受影响。复用其他位置的原始记录后，600 条变为 544 条正确、找人命中 97/100。**这是已有样本的规则回放，不能作为新一轮独立 Live 成绩。** [追加记录](evidence/intent_generalization.json) 同时保存受影响行号和最终版的独立测量，支持校验首版与最终版的代码差异。

独立追加组提升 18.75 个百分点，准确率差值 95% 区间为 [+16.38, +21.25]，纠正 150 条、退步 0 条。具体来源如下。

| 原始类别 | 数量 | V5 正确 | V6 正确 | 解释 |
|---|---:|---:|---:|---|
| 联系真人 | 300 | 268 | 288 | 剩余 8 条判为其他、4 条判为咨询 |
| 联系客服部门 | 300 | 161 | 282 | 贡献 121 条净增，余下 18 条判为其他 |
| 投诉 | 50 | 50 | 50 | 无变化 |
| 发表评价 | 50 | 39 | 48 | 增加 9 条 |
| 修改配送地址 | 50 | 39 | 39 | 仍有 7 条咨询、4 条技术问题 |
| 下单 | 50 | 14 | 14 | 仍有 33 条判为咨询，另 3 条落入其他类别 |

独立组的转人工召回从 89.33% 提到 96.00%，两侧其余 500 条均无误报。这个结论来自完整 V5/V6 对照，无法单独归因于拼写修复。既有 540 条的咨询与办理混淆仍有 23 条，600 条首版为 36 → 35。主集的改善没有同幅度迁移到这些组。后续若引入购买阶段判断，应先在独立训练集区分“了解下单步骤”和“现在替我下单”，保留涉及地址和订单的写入确认。

**为什么不把所有购买疑问都改成办理**　同一类问法在不同数据源的业务定义有差别。Bitext 的 `place_order` 包含“我不清楚如何购买”，映射为办理。HINT3 的商品咨询也包含“如何买某款商品”。开发中尝试过让带“帮助”和购买动作的句子统一进入办理，能够纠正一部分 Bitext，却把带具体尺寸的选购咨询改错。本次未放开这条规则。区分办理意图与写入许可仍是两个判断。

### 1.4 实际执行了哪些写入

| 验证路线 | 观测 | 证据 |
|---|---|---|
| 最终版所有新增找人判定 | 56 个独立会话，168 次 `POST /chat`。首次均询问确认且未建单，确认后共 56 张工单、56 条事件，重复请求 56 次均复用 | [接口记录](evidence/intent_contact_v6.json) |
| 同意与拒绝边界 | 54/54，创建 12 张工单，零误建、零漏建，Live 76/76 | [授权专项](evidence/handoff_v6.json) |
| 客服分流 | 72/72，9 次建单、15 次先确认、16 条投诉、8 条咨询、8 条拒绝、16 条其他，Live 135/135 | [分流专项](evidence/service_v6.json) |

[工单脚本](../scripts/verify_contact_flow.py) 使用隔离的应用和 SQLite，实际核对表中的工单与事件。同一会话第二轮明确要求真人，第三轮验证幂等复用。168 轮中只有 4 次需要真实模型，规则和工单逻辑直接完成其他步骤。54 和 72 条专项在最后的拼写增量前执行，[回归测试](../tests/test_contact_spelling.py) 进一步检查该增量对这些输入没有改变。未向真实客服系统提交工单。

### 1.5 如果按默认配置启动，能否复现 84%

[单独的配置对照](../scripts/verify_intent_defaults.py) 取主集全部 25 条转人工和 57 条投诉，按金标入组。每题先后顺序交替，四种配置仅在模型请求完全相同时共享一次回复。共完成 67/67 次 Live 请求。[配置对照记录](evidence/intent_defaults_v6.json)

| 配置 | 转人工命中 | 投诉命中 | 82 条合计正确 |
|---|---:|---:|---:|
| 默认 Retrieval，无可选示例库 | 15 → 16 / 25 | 46 → 46 / 57 | 61 → 62 |
| Retrieval + 训练示例库 + 竞争示例 | 16 → 21 / 25 | 46 → 46 / 57 | 62 → 67 |

**默认部署本次测得 64%，增强配置为 84%。** 同为 V6，开启增强后多出的 5 条分别来自 4 条原判为投诉和 1 条原判为其他。这里联合切换了示例库与竞争示例，没有分别估计两者的独立影响。两类以外的流量没有进入这一子集，不能用它估计全局精确率。

这组是单独发起的新一轮模型调用，投诉命中为 46 条，早先完整主集为 49 条。两轮都没有发现 V6 对投诉召回的额外提升。面试时建议同时给出启用条件、分母与模型波动，配置步骤见第 4 节。

## 2. RAG 从入库到返回证据

### 2.1 先找出耗时和漏召回分别发生在哪里

以“用户提问 → 搜索候选 → 重排 → 返回带来源的片段 → 生成”拆开观察。公开全集测试调用实际 `KnowledgeBase.search`，在返回文档处计分。Live 商品实验再向前覆盖问题改写，接口验收再向后覆盖生成和引用。这三种测量的耗时含义不同。

**FiQA 长文**　V5 每 500 字符切块。同一来源可能占多个候选，条件、金额、例外又可能分散在两块。只提高向量相似度权重，无法让重排器看到缺失的半句话。应用在 [Runtime](../api/service.py) 按模型和已有集合选择两条路径。

- [新库分块](../mcp/passage_layout.py)。对 UTF-8 字节数不超过字符数 1.25 倍的文本，块长上限采用 1,500 字符。多字节占比高的文档保持 500 字符，以控制模型截断风险。相同 57,638 篇原始文档，包含 38 个空文本，分块从 115,371 降至 65,439，减少 43.28%。这是块数变化，物理存储占用还取决于索引和元数据。
- 新库重排在 `top_k=10` 时从 45 个候选缩至 20 个，第一阶段得分的权重从 8 调到 6。保持 multilingual-E5-large-instruct 编码器和 BGE-reranker-v2-m3 重排器。分块更长使单对推理更贵，但候选更少，整次查询的中位数下降。三项变化是组合对照，不能从总收益推断各自的独立贡献。
- [存量库](../mcp/passage_knowledge.py)。保留已提交分块和引用 ID。每个来源选一个锚点，最多对 24 个来源打分。锚点在开头时，按来源、分块序号、总数、标题和内容校验前两个相邻片段。缺片、冲突和过长前缀会阻止拼接。补充内容只送入重排器，返回时仍保留每个 ID 对应的原文。策略约束查询沿用已有排序。
- [合并排序](../mcp/knowledge_reranker.py) 使用重排器 logit 加上有界初排贡献 `prior × (clip(score, 0, 1) − 0.5)`，长文再加入来源信号。排序分数是相对相关性，不能当作答案正确的概率。

**中文商品**　V5 全集中有 17 条返回空列表。检查流程发现，型号中的空格、标点和字母分段会导致按词匹配失败。泛化改写又可能把未知型号改写成通用品类，返回一堆与型号无关的商品。

- [商品检索](../mcp/product_knowledge.py) 仍使用 CoROM 召回和重排，将初排权重从 3 调成 2。在 200 题选型子集上，Hit@1 从 60.5% 到 61.5%，Recall@10 从 86.5% 到 87.0%，nDCG@10 从 0.73528 到 0.73783。保留原召回深度，不增加第二个大模型重排步骤。
- [型号匹配](../mcp/catalog_recall.py) 仅在原始结果为空、满足短商品词约束且不涉及策略要求时执行。从已有 FTS 索引预选最多 128 个候选，再核对标题或正文中最多 4 个连续分段。允许分隔符不同，拒绝把较短型号当作另一串型号的子串。
- [工具管理器](../mcp/tool_manager.py) 在有可用商品重排器、允许生成且请求符合商品特征时，先检索原文并复用该分支。命中直接合并排序。原文为空时才尝试一次最多 3 个别名的改写，校验格式、数字顺序和原文中的字面证据。无可靠结果时允许返回空列表。角色权限和已有的工具超时仍生效。

### 2.2 公开数据全量对照

[评测入口](../evaluation/retrieval_quality.py) 复用相同的语料、标注、编码器和重排器。两个版本在单个进程预热后，对每题串行交替顺序，记录逐题前十个来源、候选数、实际打分数和微秒耗时。检索阶段不使用生成、答案缓存或人工改写。需要重排却走降级的样本会使该轮验收失败。硬件为 RTX 4060 Laptop 8 GB，Windows Python 3.11，PyTorch 2.11 CUDA，Chroma 0.6.3。

| 数据与索引 | Hit@1 | Recall@10 | nDCG@10 | MRR@10 | P50 / ms | P95 / ms |
|---|---:|---:|---:|---:|---:|---:|
| [FiQA 开发 500](evidence/rag/v6/fiqa_dev.json) | 46.20% → 51.20% | 53.76% → 56.67% | 0.47010 → 0.50963 | 0.54883 → 0.59940 | 217.1 → 192.5 | 252.2 → 228.7 |
| [FiQA 新库 648](evidence/rag/v6/fiqa.json) | 43.98% → 49.23% | 52.16% → 55.82% | 0.44821 → 0.49085 | 0.53011 → 0.57618 | 215.5 → 191.3 | 246.7 → 232.4 |
| [FiQA 存量库 648](evidence/rag/v6/fiqa_existing.json) | 43.98% → 45.83% | 52.16% → 53.37% | 0.44821 → 0.46228 | 0.53011 → 0.54757 | 218.6 → 196.9 | 702.0 → 466.2 |
| [EcomRetrieval 1,000](evidence/rag/v6/ecom.json) | 56.10% → 56.80% | 84.70% → 85.10% | 0.70350 → 0.70822 | 0.65763 → 0.66271 | 182.6 → 183.2 | 245.4 → 248.6 |

Hit@1 看第一条是否命中，Recall@10 按题计算前十覆盖的相关文档比例，nDCG@10 对靠前的相关结果给更高权重，MRR@10 看第一条相关结果排名的倒数。FiQA 一题可能有多个相关来源。两条 648 题是相同问题的两种部署方式，不能相加成两份独立测试。

| 配对差值 | 首条纠正 / 退步 | Hit@1 变化及 95% 区间，百分点 | Recall@10 变化及 95% 区间，百分点 | nDCG@10 变化及 95% 区间 | Hit@1 精确 p |
|---|---:|---:|---:|---:|---:|
| FiQA 新库 | 53 / 19 | +5.25 [+2.78, +7.87] | +3.66 [+1.99, +5.37] | +0.04264 [+0.02978, +0.05584] | 0.0000756 |
| FiQA 存量库 | 27 / 15 | +1.85 [0, +3.86] | +1.21 [+0.11, +2.32] | +0.01408 [+0.00675, +0.02154] | 0.0884 |
| 商品 | 18 / 11 | +0.70 [−0.30, +1.80] | +0.40 [−0.20, +1.00] | +0.00472 [−0.00050, +0.01046] | 0.2649 |

按查询做 10,000 次配对重采样估计区间。FiQA 新库有 570/648 题更快，均值降低 27.78 ms，95% 区间为 [25.77, 29.70] ms。商品均值下降 0.75 ms，差值区间 [−3.13, +1.26] ms 覆盖零。存量库首轮尾延迟较高，需结合复跑判断稳定性。这些分位数不含生成、网络、启动和建索引耗时。

商品全库含 100,902 条文档。移除 200 题选型子集后，余下 800 题首条命中 55.00% → 55.63%，Recall@10 为 84.25% → 84.63%，nDCG@10 为 0.69556 → 0.70082。CoROM 有同源训练背景，公开评测也被项目多轮使用。这个切片有助观察方向，不能证明跨域泛化。

同一实现的近似向量索引重建后会波动。本轮旧路径前十与 V5 历史档案完全一样的有商品 980/1,000、FiQA 613/648。因此用本轮同题基线 43.98% 计算 FiQA 提升，历史的 44.14% 只作参照。

#### 独立进程再跑一轮

| 路径 | 复测 P50 / ms | 复测 P95 / ms | V6 更快的题数 | 相对首轮前十变化的题数，V5 / V6 |
|---|---:|---:|---:|---:|
| FiQA 新库 | 636.4 → 422.9 | 758.6 → 508.0 | 646/648 | 0 / 0 |
| FiQA 存量库 | 596.4 → 401.8 | 845.2 → 468.9 | 633/648 | 1 / 1 |
| 商品 | 179.5 → 179.7 | 230.8 → 222.8 | 510/1,000 | 1 / 1 |

[复跑记录](evidence/rag/v6/repeat.json)保存完整耗时、变化行、首轮和复跑的摘要。[重建脚本](../scripts/verify_rag_repeat.py)会核对时间先后、候选工作量和逐题排序。三组 Hit@1、Recall@10 和 nDCG@10 均与首轮相同。两轮运行时机器负载没有锁定，长文的绝对耗时波动很大。可以说长文两次配对的中位数和尾延迟都下降，不能承诺固定的服务响应时间。商品纯检索没有测得稳定加速。

### 2.3 首条变好，究竟是找到了新文档，还是把已有文档排得更靠前

对同题前十列表做[来源级核算](../scripts/audit_rag_changes.py)。下表的“新进前十”按之前没有、现在至少有一篇相关文档的题目计数。右侧两列统计命中状态从无到有和从有到无，和前四列存在交集。

| 路径 | 原第 2–10 位升到第 1 | 从前十外进入第 1 | 原第 1 降到第 2–10 位 | 原第 1 跌出前十 | 新进前十 | 失去全部相关文档 |
|---|---:|---:|---:|---:|---:|---:|
| FiQA 新库 | 49 | 4 | 16 | 3 | 34 | 19 |
| FiQA 存量库 | 27 | 0 | 15 | 0 | 14 | 7 |
| 商品 | 15 | 3 | 11 | 0 | 7 | 3 |

FiQA 新库首条纠正的 53 题中，49 题原本已有相关文档排在第二到第十位。648 题实际重排的文本对数从 29,160 降至 12,960。存量库仍取 29,160 个候选，合并来源后只重排 15,552 对。新库仍有 141 题在两侧前十都无相关文档，继续调整前十内部顺序无法解决它们。

商品两侧实际打分均为 88,957 对。3 条空结果直接恢复为正确首条，另外 14 条仍空。还有 11 条原本正确的第一名被降级，说明继续减小初排权重有代价。

**为什么没继续叠加排序模型**　只在 200 道选型题上，用已计算的候选分值做过一次探索性五折回放。按问题 ID 哈希分折，在另外四折按 15% 首条命中、15% 前十召回、70% nDCG 选权重。尝试加入词法和向量的一致性、倒数名次等额外特征，或在候选顶部再混入 BGE 重排分数。两种做法的折外 Hit@1 都是 61.0%，低于现有的 61.5%，Recall@10 均为 87.0%。两者都没有上线。这个小试验复用了选型样本和临时候选分数，不纳入正式全量结果。

### 2.4 商品查询通过真实模型改写会怎样

[Live 配对脚本](../evaluation/catalog_live.py) 执行 `MCPToolManager.search_with_rewrite`。对照为原有通用改写，候选为原词优先和受限别名。每题交替顺序。取 V5 归档中 17 个空结果，对照 12 个经全语料检查不存在的合成型号，再从剔除选型题的非空集合中按哈希取 60 个符合商品探测条件的问题。这个样本有意放大难例，不能把其节省比例外推到全部请求。

| [首次 GPU 配对组](evidence/rag/v6/catalog_initial.json) | 首条命中 | 前十命中 | nDCG@10 | 改写调用 | 路径耗时中位数 |
|---|---:|---:|---:|---:|---:|
| 17 个历史空结果和 12 个未知型号 | 3 → 4 / 17 | 3 → 4 / 17 | 0.17647 → 0.23529 | 29 → 24 | 4,059 → 2,945 ms |
| 60 个原本非空的商品查询 | 34 → 34 / 60 | 51 → 51 / 60 | 0.69837 → 0.70305 | 60 → 0 | 4,354 → 213 ms |
| 合计 89 对，其中 77 道有正例 | 37 → 38 / 77 | 54 → 55 / 77 | 0.58315 → 0.59978 | 89 → 24 | 4,225 → 224 ms |

- V5 通用改写给 17 个旧空结果都返回了候选，其中 14 个列表未命中标注。V6 有 4 个列表命中，13 个为空。对 12 个合成未知型号，正确返回空列表从 0/12 提至 12/12。无标注命中只能说明评测未命中，不能断言每一篇候选都绝对无关。
- 两侧请求共 113/113 完成，合计输入加输出 token 从 93,716 降至 24,934。89 次中少调 65 次改写，路径计时包含模型改写、召回与重排，未包含最终答案生成。60 条非空组的首条命中数相同，其中两条提升、两条退步。
- V5 两个查询各有一次检索分支失败，最终仍成功返回，V6 没有分支失败。主表保留全部观测。另将受影响的两个问题两侧同时剔除，剩 87 对，首条命中 36 → 37 / 76，前十命中 53 → 54 / 76，未知型号拒答 0 → 11 / 11，耗时中位数 4,182 → 224 ms。
- [CPU 先导实验](evidence/rag/v6/catalog_cpu.json) 单独保留。29 对、53 次模型请求完成。基线有 29 次重排降级，首条 3/17 → 4/17，前十均 4/17，未知型号拒答 0/12 → 12/12。资源负载和重排状态不同，不能与 GPU 对照拼接。

### 2.5 混合型号边界的修复

补充检查发现，当英文型号被模型翻译成含中文的别名，旧逻辑直接做子串匹配。`黄蜂 712` 可以误中 `黄蜂 7120` 或 `黄蜂 712Pro`，同一串数字也可能被改成含小数点的另一组数字。现在同时校验数字分组和别名两端的拉丁字母、数字边界。仍支持全角字符、中文紧邻的同款型号，以及一个标题里既有错误候选又有正确候选的情况。

[商品专项](../tests/test_catalog_recovery.py) 在修复前跑出 7 个失败、38 个通过，修复后 45 个全部通过。工具管理器的合并测试还检查了错误型号在进入重排器前就被排除。此前的 GPU 观测保留在上一节。

[修复后 GPU 记录](evidence/rag/v6/catalog_live.json)来自相同的 89 对问题，重新发起改写请求。V5 完成 88/89 次，V6 完成 24/24 次。两侧均无检索分支失败或重排降级。下表保留所有观测。

| 复测组 | 首条命中 | 前十命中 | nDCG@10 | 改写调用 | 路径耗时中位数 |
|---|---:|---:|---:|---:|---:|
| 17 个历史空结果和 12 个未知型号 | 4 → 3 / 17 | 4 → 3 / 17 | 0.23529 → 0.17647 | 29 → 24 | 4,179 → 2,626 ms |
| 60 个非空商品查询 | 34 → 34 / 60 | 51 → 51 / 60 | 0.70025 → 0.70305 | 60 → 0 | 3,818 → 217 ms |
| 合计 89 对，其中 77 道有正例 | 38 → 37 / 77 | 55 → 54 / 77 | 0.59760 → 0.58679 | 89 → 24 | 3,971 → 226 ms |

- 旧路径有 1 次改写请求未完成，查询 `200860` 仍拿到了检索结果。成对移除后剩 88 对，首条 38 → 37 / 76，前十 54 → 53 / 76，中位数 3,965 → 226 ms。结论不变。
- 单看 77 题，V6 将 13 题留空，返回了文档却未命中标注的从 22 题减为 10 题。另 12 个未知型号正确留空从 0 增至 12。前者含有应当找到的商品，不能当成正确拒答。两侧已报告的输入加输出 token 分别为 97,630 和 28,991，未完成请求缺少用量数据。
- 对比两次 GPU 实验的 V6 改写结果，唯一出现列表变化的问题是 `200281`。这是一个纯字母的品牌查询，首次命中护发霜，复测返回美发披肩。数字边界检查无法消除纯字母品牌的跨语言歧义。归档没有保留改写原文，不能将一题的变化归因于边界修复。
- 两轮首条净增分别是 +1 和 −1。首次纠正 3 题、退步 2 题，复测纠正 2 题、退步 3 题，两轮的双侧精确 McNemar p 均为 1。能重复观察到的是少调 65 次改写、未知型号正确留空，以及这个特定样本的路径用时下降。现有数据不支持商品 Live 命中率提高的结论。

### 2.6 检索的变化有没有传到模型引用

从同一批 648 道 FiQA 测试题中，按固定盐和题目 ID 的 SHA-256 排序取前 100 条，摘要为 `5f7ac061…`。抽样没有使用任何版本的命中状态。它和全集有重叠，属于二次分析。[代码](../scripts/verify_passage_answers.py) 先通过真实工具管理器检索，关闭模型改写，两侧各取 3 个片段，使用相同的 [GeneralAgent](../agents/agent_orchestrator.py) 和 [证据核验器](../core/evidence.py) 生成并检查答案。每题交替先测的版本，不给模型看相关性标注。测试单独覆盖检索到阅读的路径，没有经过意图分流、改写和个人记忆。

| [100 题配对原始记录](evidence/rag/v6/passage_live.json) | 旧库 | 新库 |
|---|---:|---:|
| 前三至少有一篇标注相关文档 | 52 | 64 |
| 通过服务端原文引用检查 | 55 | 69 |
| 其中引用至少一篇标注相关文档 | 37 | 48 |
| 仅引用未标注为相关的文档 | 18 | 21 |
| 资料不足 | 45 | 30 |
| 证据格式或原文核验失败 | 0 | 1 |
| 已完成 Live 调用 | 100/100 | 100/100 |
| 输入 / 输出 token | 76,591 / 17,827 | 104,838 / 23,622 |

从 37 条变为 48 条，包含 17 条新增和 6 条回退，双侧精确 McNemar p=0.0347。17 个新增命中里，10 条是原前三没有相关文档，7 条是两侧都检索到了相关文档但只有新库引用。新库还剩 36 条前三没有标注相关文档，16 条拿到了相关候选但没有成功引用。第 66 题的公开问题 ID 为 `6122`，新库触发 `evidence_invalid`，按未命中处理。脱敏归档没有保存完整原始回复，无法断定触发了哪一条格式或引文规则。

**这项测量只能说明模型引用了哪些资料。** 服务端核对了引用位置和连续原文，公开标注定义了相关文档，但标注可能不完整，正确引用也不能保证推理无误。样本只有 100 题，每题每版各生成一次，存在模型采样波动。新库输入 token 增加 36.88%，总 token 增加 36.05%。纯检索提速和生成成本需要分别看。

## 3. 工程回归与 Live 验收

### 3.1 接口和物流

| 验收场景 | 结果 | 判定方式 |
|---|---|---|
| [商品接口](evidence/rag/v6/service_catalog.json) | 4/4，Live 16/16 | 第一条来源、重排、数值事实、引用、无误建工单、无降级 |
| [长文接口](evidence/rag/v6/service_passage.json) | 4/4，Live 16/16 | 相同断言，使用独立的 E5 知识库 |
| [首次物流](evidence/shipping_initial_v6.json) | 14/14，Live 112/112 | 独立意图 10/10，13 轮模型评审全部通过，最低 0.845 |
| [型号修复后物流](evidence/shipping_v6.json) | 14/14，Live 110/110 | 独立意图 10/10，13 轮模型评审全部通过，最低 0.8575 |

[知识库接口验收](../scripts/verify_retrieval_service.py)启动隔离应用，依次调用 `/knowledge/add`、`/search` 和 `/chat`。同一品类放入含不同数值的干扰文档，既检查排在首位的来源，也检查最终响应引用和具体事实。这 8 题是受控的集成测试，规模和分布都不同于公开基准。

[物流验收](../scripts/verify_shipping.py)分别执行实际对话和独立评测。实际对话的 13 轮都未降级，最后一轮明确要求转人工，不调用模型就建单。核验了 `open → in_progress → resolved` 的状态变化，并从对话查询了开始和结束两个状态。检查前后业务数据没有串写，末次能看到监控指标引起的路由分数变化。Live 验收使用 120 秒聊天超时，不能据此保证默认 45 秒下的通过率。

**物流的 14/14 有明确边界。** 13 轮独立生成和评审分别计分，每轮通过门槛为 0.75，另有 1 项意图门槛。两轮实际对话的字面关键词命中都是 11/13。首题需要“订单号”，回复用了“运单号”，两者对应不同业务标识，保留为风险。第三题需要“未发货”，回复用“发货前”，含义接近，仍按字面漏判。模型评审和关键词匹配没有互相替代。

### 3.2 部署与故障恢复

在独立 Compose 项目中运行应用、Nginx、Redis、Chroma 和 Prometheus，使用回环地址与临时端口。基础、ranking 和 BGE 配置都做了配置校验。BGE 需要显式提供 `ECHOMIND_KNOWLEDGE_BGE_DIR`。五服务联调使用基础配置，完成后释放测试容器和临时卷。

- 通过 Nginx 运行[业务演示](../scripts/demo.py)，离线评测 8/8，物流 14/14，并检查工单流转。项目知识库的神经检索中，19 道有答案问题全部首条命中，4 道库外问题全部留空。这是内部小集。
- [恢复演练](../scripts/check_stack.py)重启应用后，已建工单和知识索引仍可用。停止 Redis 后，存活检查返回 200，就绪检查返回 503，聊天带 `degraded=true`。恢复后能读取前三轮，八轮之后保留最近六条消息与摘要，过期时间正常。
- 停止 Chroma 后检索降级，仍可创建和查询人工工单。恢复依赖后复查服务，并确认 Prometheus 采集了降级请求。

### 3.3 自动化测试

| 执行环境 | 通过 | 跳过 | 覆盖率 | pytest 耗时 |
|---|---:|---:|---:|---:|
| Windows，Python 3.11.15，PyTorch 2.11 CUDA | 1,895 | 0 | 87.46% | 161.90 秒 |
| Linux 断网容器，Python 3.12，PyTorch 2.11 CPU | 1,895 | 0 | 87.63% | 116.24 秒 |
| Linux 断网基础镜像，Python 3.12 | 1,885 | 10 | 86.07% | 108.83 秒 |

按 [.coveragerc](../.coveragerc) 统计应用和评测模块覆盖率，门槛为 85%。每套都将 `ResourceWarning` 和 `PytestUnraisableExceptionWarning` 视为错误。V5 有 1,664 项，本轮新增 231 项。两套含 PyTorch 的环境完整执行了需要它的 10 项测试。基础镜像的完整警告汇总中，8,859 条均来自 Chroma 0.6.3 的 `chromadb/types.py:144` 使用 Pydantic 已弃用的实例属性 `model_fields`。保留警告，后续升级依赖时需要复核这个接口。

**回归期间发现的两个工程问题**

- 原有入库测试将商品和长文重排的初排权重写死为 3 和 8，切换配置后失败。[测试](../tests/test_knowledge_revision.py)现同时覆盖开关两侧。开启时分别检查 2 和 6，关闭时仍检查 3 和 8，并验证写入后可搜索且不会混用个人记忆。
- 首次 Linux 回归两套环境各失败 2 项。800 条留出集的预测、分数和配对检验完全一致，但 10,000 次按金标类别分层的配对重采样使用了不同版本的 NumPy。固定种子 `20261230` 时，五类计数序列中，差异首先出现在咨询组，准确率提升区间上界在 2.5.5 为 21.125 个百分点，在 2.4.6 为 21.25 个百分点。将[开发依赖](../requirements-dev.txt)固定到实验使用的 NumPy 2.4.6 后，Windows 和 Linux 五组抽样计数摘要及两项区间逐项相同。线上依赖范围、原始记录和严格相等断言都保持不变。

[CI 工作流](../.github/workflows/ci.yml)里的 73 条离线评测和归档验证命令，分别在 Windows 和 Linux 断网容器中全部通过。Ruff 检查通过，266 个文件格式合规，`pip check` 没有报告依赖冲突。这些校验按已保存的逐题记录重算指标，不会重新请求模型。

## 4. 启用、回退和复现

### 4.1 开关和数据边界

| 场景 | 配置与操作 |
|---|---|
| 使用本轮意图复核 | `ECHOMIND_INTENT_STRATEGY=retrieval`、`ECHOMIND_INTENT_SERVICE_REVIEW=true`、`ECHOMIND_INTENT_SERVICE_RECOVERY=true`。三项均为默认值。设最后一项为 `false` 并重启，其他条件相同时回到 V5 复核逻辑 |
| 复现主集的示例投票 | Live 路径额外设置 `ECHOMIND_INTENT_SUPPORT_PATH=./data/models/intent-support-v1.npz` 和 `ECHOMIND_INTENT_CONTRAST=true`。默认两项为空和关闭 |
| 默认 FAQ | 继续使用 `ECHOMIND_KNOWLEDGE_FUSION=confidence`。默认无需为本轮新增重模型 |
| 商品库 | `ECHOMIND_KNOWLEDGE_FUSION=catalog`，`ECHOMIND_KNOWLEDGE_CATALOG_DIR=./data/models` 指向两个 CoROM 目录的父目录。不再配置独立 E5、BGE 或重排器路径 |
| 英文长文库 | `ECHOMIND_KNOWLEDGE_FUSION=passage`，`ECHOMIND_KNOWLEDGE_E5_DIR=./data/models/multilingual-e5-large-instruct`，`ECHOMIND_KNOWLEDGE_RERANKER_DIR=./data/models/bge-reranker-v2-m3`。清空其他编码器目录 |
| 复现本次 GPU 推理 | 宿主机将 `ECHOMIND_KNOWLEDGE_ENCODER_DEVICE` 和 `ECHOMIND_KNOWLEDGE_RERANKER_DEVICE` 均设为 `cuda`。本机需支持 CUDA。Compose 的 ranking 配置使用 CPU，时延不能直接对比 |
| 回退检索代码 | `ECHOMIND_KNOWLEDGE_DOMAIN_QUALITY=false` 后重启。商品回到旧召回和旧权重，存量长文库停止上下文拼接。`ECHOMIND_KNOWLEDGE_FAST_SEARCH` 是独立开关，两侧均保持开启 |

**切换索引需另做数据迁移。** 空白 E5 知识库在开启质量优化时创建 `knowledge_e5_v2_*`。有 V1 集合的部署不会自动改写数据。已经使用 V2 的部署关闭开关后沿用 V2 文档与分块，仅恢复旧版重排配置。要取得新库收益，保留旧库存档，在单独的 Chroma 存储中从原始文档重新入库，核对数量、来源、引用和线上增量写入后再切换连接。仅重建原 ID 对应的向量无法恢复跨块的原始上下文。需要回滚数据时切回同步过增量的旧存储。下方 `scripts.passage_index` 只负责公开实验索引。

### 4.2 直接复核归档，不调用模型

在项目根目录运行。包含指纹验证的命令需要使用本报告对应的代码版本。首轮意图在修复拼写前测完，第一条只重算其记录，第二条组合验证首轮和最终版的源码指纹。不能给第一条单独加 `--check-code` 来校验历史文件。

~~~powershell
python -m pip install -r requirements-dev.txt
python -m evaluation.intent_focus --recovery
python -m evaluation.contact_generalization --check-code
python -m scripts.verify_intent_defaults --check-code
python -m scripts.audit_service_focus --report docs/evidence/intent_recovery.json --extension docs/evidence/intent_generalization.json --consent docs/evidence/handoff_v6.json --service docs/evidence/service_v6.json
python -m scripts.verify_contact_flow --first docs/evidence/intent_recovery.json --extension docs/evidence/intent_generalization.json --report docs/evidence/intent_contact_v6.json --check-code
python -m evaluation.retrieval_quality --check-code
python -m scripts.verify_rag_repeat --quality
python -m evaluation.catalog_live --check-code
python -m evaluation.catalog_live --report docs/evidence/rag/v6/catalog_cpu.json
python -m scripts.audit_rag_changes --quality
python -m scripts.verify_passage_answers --check-code
python -m scripts.verify_retrieval_service --folder docs/evidence/rag/v6 --check-code
python -m scripts.verify_shipping_snapshot --check-code
python -m pytest -q --cov --cov-report=term --cov-fail-under=85 -W error::ResourceWarning -W error::pytest.PytestUnraisableExceptionWarning
python -m ruff check .
python -m ruff format --check .
python -m pip check
~~~

### 4.3 使用原始数据重做检索

需要额外的磁盘空间、Chroma MiniLM ONNX 缓存和与机器匹配的 PyTorch。公开资源的地址与文件摘要由[准备脚本](../scripts/prepare_retrieval_assets.py)维护。FineEC、HINT3 和 Bitext 的输入经脚本映射到项目意图，原始结果与项目标签得分不可混用。商品用 EcomRetrieval 开发集全量 1,000 条，FiQA 开发集 500 条、测试集全部 648 条。这里的“全量”以这些公开划分为准。

~~~powershell
git submodule update --init -- third_party/official_dynamic

python -m pip install -r requirements-dev.txt -r requirements-retrieval-bench.txt
python -m scripts.prepare_retrieval_assets fineec bitext ecom fiqa catalog e5 reranker --fetch
if (-not (Test-Path -LiteralPath data/models/intent-support-v1.npz)) {
    python -m scripts.build_intent_support --public --output data/models/intent-support-v1.npz
}
New-Item -ItemType Directory -Path logs/check6 -Force
python -m evaluation.contact_generalization --check-splits --check-code
python -m scripts.retrieval_corpus ecom --neural --catalog-dir data/models/nlp_corom_sentence-embedding_chinese-base-ecom --cuda
python -m scripts.retrieval_corpus fiqa --neural --e5-dir data/models/multilingual-e5-large-instruct --cuda
python -m scripts.passage_index --device cuda
python -m evaluation.retrieval_quality --measure fiqa --dev --device cuda --report logs/check6/fiqa_dev.json --check-code --check-splits
python -m evaluation.retrieval_quality --measure ecom --device cuda --report logs/check6/ecom.json --check-code --check-splits
python -m evaluation.retrieval_quality --measure fiqa --device cuda --report logs/check6/fiqa.json --check-code --check-splits
python -m evaluation.retrieval_quality --measure fiqa --existing --device cuda --report logs/check6/fiqa_existing.json --check-code --check-splits
python -m scripts.verify_passage_answers --prepare --device cuda --report logs/check6/passage_live.json
~~~

要独立复跑，用另一个新目录分别重复后三条测试集检索命令。`scripts.verify_rag_repeat --quality --pack <第二批目录> --report <新的输出路径>` 以仓库第一批为参考，要求两轮环境一致。已有同名结果会从检查点继续或直接复核，不会自动开始新实验。

### 4.4 使用真实网关

这些命令会产生实际费用。先在本机配置项目已有的 OpenAI Responses 兼容网关、模型名和 API 密钥。测试程序在临时环境生成服务身份。不要将密钥、原始响应、完整语料或权重提交到 Git。必须先完成上面的数据准备和本地检索。所有输出使用新的本地路径。

~~~powershell
python -m evaluation.intent_focus --recovery --live --batch 4 --report logs/check6/intent.json --check-code --check-splits
python -m evaluation.contact_generalization --live --first logs/check6/intent.json --report logs/check6/generalization.json --batch 4 --check-code --check-splits
python -m scripts.verify_intent_defaults --live --report logs/check6/defaults.json --check-code --check-splits
python -m scripts.verify_contact_flow --live --first logs/check6/intent.json --extension logs/check6/generalization.json --report logs/check6/contact.json --check-code
python -m scripts.check_handoff_consent --live --output logs/check6/handoff.json
python -m scripts.check_handoff_consent --live --focus --output logs/check6/service.json
python -m evaluation.catalog_live --live --device cuda --report logs/check6/catalog_live.json --check-code --check-splits
python -m scripts.verify_passage_answers --live --report logs/check6/passage_live.json --check-code --check-splits
python -m scripts.verify_retrieval_service --live --device cuda --folder logs/check6/knowledge --check-code
python -m scripts.verify_shipping --live --report logs/check6/shipping.jsonl
python -m scripts.verify_shipping_snapshot --pack logs/check6/shipping.jsonl --report logs/check6/shipping_summary.json --check-code
~~~

从最终版重跑时，拼写修复会直接用于首批 600 条。追加组仍使用同一固定划分，回放新增数可以是零。网关逐次输出和近似向量索引存在波动。验收对照应保留原始分母、模型返回的名称、网关异常、样本哈希和实测配置。第三方网关的返回名无法单独证明服务端权重身份。

## 5. 面试时如何讲清这次改动

**可以用这段话介绍主线**

> 我先把转人工拆成两个判断。系统能否理解用户想找人，以及用户是否允许系统建单。前者通过识别联系失败、修正受限拼写并参考相似示例来提高召回。后者保留原文校验和确认流程。在增强配置的主集中，25 个找人请求从识别出 16 个提高到 21 个，误报仍为 1 个。样本偏少，我又从同源公开数据中抽取 300 个找人请求和 500 个对照，召回从 89.33% 提到 96%。最后将 56 个新增判定全部送进真实接口，确认前没有创建工单，重复确认也没有多建。
>
> 检索方面，我把长文问题按来源排查。53 个首位纠正里有 49 个原本就出现在前十，说明候选顺序很重要。新库加长适合的文本分块，并减少送给重排器的候选。FiQA 的 648 题首位多命中 34 题，第一轮检索中位耗时下降 11.25%。我再固定抽 100 题交给模型生成，引用标注相关资料的答案从 37 个增加到 48 个。代价是输入 token 增加约 37%。

**追问时最容易混淆的三个地方**

1. **线上默认能达到 84% 吗？** 该数字需要示例库和竞争示例。默认配置在同一批找人正例上另测为 64%。同源专项经过人为配额抽样，也不能代表线上分布。
2. **所有知识库都能提速吗？** 长文新库要重建索引，已有库保留原 ID 时只多命中 12 题。商品纯检索的延迟基本不变。商品调用改写更少，但两轮 Live 的首位变化方向相反。
3. **还能从哪里继续提高？** 先分开处理两类错误。新库有 141 道题两侧前十都没有相关来源，后续应考察初召回的覆盖率。另有 16 道 Live 样本拿到了相关候选却没有成功引用，值得独立验证片段裁剪和证据选择。对下单与咨询的冲突，先统一业务定义，再用新样本验证，避免把询问步骤直接当成允许下单。
