# EchoMind 意图识别与 RAG 第四轮实测

本文是第四轮历史记录。若要运行当时的源码指纹校验，请在单独目录检出 [254dfaa](https://github.com/biqibaoPeng/agent/commit/254dfaab80362f23f4a207c30223ccf274595171)。后续的少数类、授权边界和检索耗时对照见[第五轮报告](INTENT_RAG_V5.md)。

| 同轮配对 | V3 | V4 | 最重要的限制 |
| --- | --- | --- | --- |
| 意图主集 1,022 题准确率 | 90.02% | **91.98%** | 错误减少 19.61%，主要改善来自咨询和操作请求 |
| 新抽 Bitext 270 题准确率 | 80.74% | **84.81%** | 同一公开数据源，按业务标签映射 |
| EcomRetrieval 首位 / 前十召回 / nDCG@10 | 48.90% / 76.00% / 0.62398 | **56.10% / 84.70% / 0.70350** | 同源领域模型，检索中位耗时多 92 毫秒 |
| FiQA 首位 / 前十召回 / nDCG@10 | 39.35% / 45.71% / 0.39174 | **43.83% / 52.18% / 0.44775** | 每条有多个相关来源，检索中位耗时多 259 毫秒 |

建议保留默认轻量 FAQ 路径，按语料类型选择增强配置。新的意图策略没有增加模型请求次数。两个公开检索任务的三项指标逐题配对区间均高于零，改善伴随额外算力开销。下文给出失败计数、复现方式和适用范围。

## 如何读这次对比

这轮回答三个问题。原有 Retrieval 已经做了示例检索，继续加什么能减少错误？公开语料上，收益来自找到了更多证据，还是把已有证据排得更靠前？如果把增强接进服务，延迟、引用和工单会有什么变化？

基线是 [V3 代码快照](https://github.com/biqibaoPeng/agent/commit/1e0b79acdbd9b98cf564bc74a0ac9818c8a27721)。比较时在同一进程启用旧配置和新配置。分类共享 Live 返回，检索使用独立索引、相同语料、相同评分方式，交替执行先后顺序。旧版完整报告见 [V3](INTENT_RAG_V3.md)。

## 一、意图识别

### 为什么改

用户说想买某种商品时，可能只是想了解商品，也可能要系统执行下单。原先的英文示例投票遇到长商品名、型号或品牌时，容易把商品相似当成操作相似。另一类错误出现在咨询取消费用、发表评价和提交投诉之间。一次多数投票很难表达相互排斥的证据。

这次沿用 [ACL 2025 动态标签细化论文](https://aclanthology.org/2025.acl-short.3/) 中用示例帮助区分近邻意图的思路。[官方仓库](https://github.com/lilabgyutae/Dyanmic/tree/b0665e615cc59d4bc90211a395dc9bae02ccfba2)提供 HINT3 划分。历史复现实验见[动态标签对比](INTENT_DYNAMIC_EVALUATION.md)。本轮自行实现的是分类后的边界复核，没有重新训练模型、改生产标签或增加提示词。

### 请求如何执行

1. [Runtime](../api/service.py) 在启动时加载向量支持库。原有的 1,179 条样本来自 FineEC、CureKart、SofMattress 的训练部分，构建时过滤规范化重复、标签冲突和评测重合。文件只含向量、标签、格式与摘要。
2. [IntentRecognizer](../core/intent_recognizer.py) 先执行原有分流、规则、示例检索和模型分类。历史上下文、精确模板、拒绝转人工、模型失败等情况保留原有处理。增强只在 `retrieval` 路径上工作。
3. [IntentSupport](../core/intent_support.py) 继续计算八个邻居的加权共识。对表达购买兴趣的句子，再生成一个隐藏商品名的版本。两个版本同批编码，原文参与原有投票，泛化后的句子参与主题比较。
4. [ContrastIndex](../core/intent_contrast.py) 预先编码 46 条人工编写的说明，覆盖九个主题，包含保留原判的竞争主题。每个主题只取最高相似度，再比较两个不同主题。最高分至少 0.50、领先至少 0.04，并符合该主题的词语和操作条件时才允许改判。阈值是开发时的选择，不代表模型置信概率。
5. 例如 `I am looking to buy a turntable` 的商品槽可以泛化，`Please place the order for me` 的执行动作会阻止这类改写。中文另走保守的语义规则，处理积分查询、流程咨询和明确的物流延误。该模块不能把任何类别改成转人工，也不会授予工具权限。

### Live 结果

[逐题归档](evidence/intent_revision.json)由[配对驱动](../evaluation/intent_revision.py)生成。模型为 `gpt-6.1-sol`。1,626 个输入中 61 个走规则，1,565 次模型请求有 1,564 次完成。唯一一次网关或协议失败在中文客服组，两版回退都答对，题目保留在分母。两版对同一条输入复用相同请求结果，顺序交替，没有多花一次模型调用来判断边界。

| 划分 | V3 | V4 | 改对 / 改错 | 准确率变化 |
| --- | ---: | ---: | ---: | ---: |
| 中文客服 | 97/100 | 99/100 | 2 / 0 | +2.00 个百分点 |
| 物流 | 10/10 | 10/10 | 0 / 0 | 持平 |
| FineEC-10 | 192/200 | 192/200 | 0 / 0 | 持平 |
| CureKart | 398/459 | 413/459 | 15 / 0 | +3.27 个百分点 |
| SofMattress | 223/253 | 226/253 | 3 / 0 | +1.19 个百分点 |
| **主集** | **920/1,022** | **940/1,022** | **20 / 0** | **+1.96 个百分点** |
| 主集内各划分去重 | 915/1,017 | 935/1,017 | 20 / 0 | +1.97 个百分点 |
| 边界回归 | 62/64 | 64/64 | 2 / 0 | +3.13 个百分点 |
| Bitext 原样本 | 218/270 | 232/270 | 14 / 0 | +5.19 个百分点 |
| Bitext 新样本 | 218/270 | 229/270 | 11 / 0 | +4.07 个百分点 |

主集准确率从 90.02% 到 91.98%，错误由 102 个减到 82 个，相对减少 19.61%。按金标类别等权平均的 Macro-F1 从 85.05% 到 85.98%。双侧精确 McNemar 检验 p=1.91×10⁻⁶。历史 V3 单独那次跑出 921 题，本轮同请求对照答对 920 题。跨次差异不算作本轮优化收益。

- 20 个改对里，15 个金标为 `query`，5 个为 `request`。其中 13 个是 CureKart 的 `request → query`。主集有 562 个咨询类问题，准确率比宏平均 F1 更容易受大类影响。
- [Bitext](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) 按原始 27 类各取十条，映射到业务标签。新一组在排除训练文本、已测文本和手写说明后按哈希顺序抽取，未用于本轮调参。两组 Macro-F1 分别为 68.20% → 76.91% 和 62.60% → 69.02%，配对 p 分别为 0.000122 和 0.000977。两组同源，不能据此推断所有行业。
- 仍有 82 条主集错误。`request` 只答对 124/154，`escalation` 为 13/25。部分公开标签会把投诉、要求联系电话或单独一句回电要求映射到不同类型。为避免误建工单，仍要求当前用户有明确授权。未观察到回退只描述这批输入。
- [FineEC-10](https://github.com/Liangchenrui/FineEC-10/tree/352079069bb49ca27f97cde99ef6a1f27de1320b) 和 HINT3 的历史错误曾用于分析。主集属于迭代回归，新抽的 Bitext 更适合观察迁移。没有对全部分组做多重检验校正，不能把每个小组都称为显著改善。

[分类审计](../scripts/audit_intent_changes.py)在每个金标类别内对整对预测有放回抽样，保留各类原始题数。固定种子 20261230 做 10,000 次抽样。主集准确率增量的 95% 区间为 [1.17, 2.84] 个百分点，Macro-F1 为 [0.53, 1.39] 个百分点。去掉那次失败调用，结果仍为 20 条改对、0 条改错，919/1,021 到 939/1,021。新 Bitext 的两个区间分别为 [1.85, 6.67] 和 [1.76, 12.06] 个百分点。这些区间描述题目抽样的不确定性，没有覆盖网关随机性或业务类别占比变化。

对改变标签的样本，用原始问题和归档中的 V3 最终标签重新走分类边界判断。主集的 20 条中，13 条来自购买兴趣主题，2 条来自明确下单或协助操作，3 条来自定制，2 条来自中文只读咨询。13 条购买兴趣都经过商品名泛化。将同一批次里编码的原句向量送入相同判断，有 4 条无法得到相同的纠正。新 Bitext 的 11 条改对中有 6 条来自费用、2 条来自评价、2 条来自操作、1 条来自投诉。这里只回放了标签有变化的样本，不能据此把 4 条当作在全部样本上去掉泛化的净损失。

## 二、RAG 检索

### 从检索请求到返回证据

[KnowledgeBase](../mcp/knowledge_base.py) 对查询做词项处理，分别从 SQLite FTS5 和 Chroma 取候选。两路先归一化，再结合各自第一名、第二名分差调节权重，保留原有操作范围过滤。融合逻辑见 [retrieval_fusion.py](../core/retrieval_fusion.py)。分差思想借鉴 [ACL 2026 QuDAR](https://aclanthology.org/2026.acl-long.1791/) 与[官方代码](https://github.com/kaist-dmlab/QuDAR/tree/0702721e82799d0489850d3f94ac787da43436ad)，本轮调整的是项目里的模型组合、候选预算和证据聚合。

| 项目 | 中文商品库 `catalog` | 长文问答库 `passage` |
| --- | --- | --- |
| V3 对照 | BGE-small-zh + BGE reranker | MiniLM + BGE reranker |
| V4 编码和重排 | CoROM 电商双塔 + 配套交叉编码器 | multilingual-E5-large-instruct + BGE reranker v2-m3 |
| 请求十条时的预算 | 每路取 100 个，融合后最多重排 100 个 | 每路取 100 个，融合后最多重排 45 个 |
| 初始词项权重 | 0.25 | 0.10 |
| 重排时的召回分数系数 | 3 | 8 |
| 额外约束 | 两个不同汉字可作为被修饰语隔开的商品词线索 | 每个来源最多用三段不同证据支持，弱段贡献递减 |

商品模型由 [Multi-CPR 官方仓库](https://github.com/Alibaba-NLP/Multi-CPR#released-models)发布，分别是[电商召回](https://modelscope.cn/models/damo/nlp_corom_sentence-embedding_chinese-base-ecom/summary)与[电商重排](https://modelscope.cn/models/damo/nlp_corom_passage-ranking_chinese-base-ecom/summary)。它们接受过同源电商数据训练。测得的是领域模型和工程策略的组合收益，现有材料无法独立证明预训练阶段排除了每一条评测输入。选择时须向面试官说明这个限制。[模型实现](../mcp/knowledge_catalog.py)校验三个文件后只加载权重，检索取归一化首位向量，重排保留成对输入的分段标记。

长文模型遵循 [E5 模型卡](https://huggingface.co/intfloat/multilingual-e5-large-instruct)的查询指令和掩码平均池化。文档不加查询指令。[E5Encoder](../mcp/knowledge_e5.py) 按长度分桶，限制填充后的 token 数并恢复原顺序。重排使用固定的 [BGE 公开权重](https://huggingface.co/BAAI/bge-reranker-v2-m3)。

[重排器](../mcp/knowledge_reranker.py)把模型输出和首阶段分数相加。设首阶段分数截断到 0 至 1 后为 s，模型输出为 z，组合值为 `v = z + λ × (s − 0.5)`。长文再按来源计算支持分。若最强的三个不同段落为 v₁ ≥ v₂ ≥ v₃，则加分为 `3 × ln Σ exp((vᵢ − v₁) / 2)`。一段时加分为零，最多增加 3 ln 3。重复内容不会重复投票。最后保留能覆盖必要操作的片段，优先返回不同来源，降低同一文章挤占前十的概率。

正式服务的 [MCPToolManager](../mcp/tool_manager.py) 先合并改写查询，保留原查询候选，再按原问题统一打分。多个分支共享最终候选上限。模型排队或评分超时会回退到已过滤的召回结果。默认内置六篇 FAQ 继续走原有校准路径。大库策略只在显式配置后启用，不能把下表数字当作默认启动后的线上指标。

### 如何避免挑样本

- [EcomRetrieval](https://huggingface.co/datasets/mteb/EcomRetrieval) 是公开 dev 集，包含 100,902 条商品和 1,000 条查询。先按查询 ID 的 SHA-256 排序取前 200 条做开发，另 800 条在本轮选参时保留。历史版本评测过完整集，这 800 条不属于全新盲测。
- [BEIR FiQA](https://github.com/beir-cellar/beir) 使用 500 条官方 dev 做选参，正式评测使用不重叠的 648 条 test。原语料 57,638 篇，其中 38 篇为空，两版都索引 115,371 个分块。两版都使用原有 500 字符切分和同一套相关性标注。
- [正式驱动](../evaluation/rag_revision.py) 预热后对每题分别调用两版 `KnowledgeBase.search`。交替先后顺序，返回结果按原文 ID 去重，使用相同的二值相关性。只传入问题，不向检索器传入标准答案。开发阶段尝试的其他配置不计入正式结果。
- Hit@1 看第一篇是否相关。Recall@10 先计算每题前十覆盖了多少比例的相关原文，再对题取平均。nDCG@10 对越靠后的命中给越小权重，并按理想排名归一化。逐题配对自助抽样 10,000 次，随机种子 20261230，给出各指标差值的 95% 区间。首位命中另用双侧精确 McNemar 检验。
- 下表测量的是本机检索和本地重排，含向量化、FTS、Chroma 与排序，不含冷启动、网关改写和大模型回答时间。使用 RTX 4060 Laptop GPU，V3 召回编码在 CPU，V4 编码和两版重排在 GPU。机器负载会影响耗时。

清理开发缓存前，已把开发记录中的查询 ID 和相关文档 ID 与原始划分逐项核对。商品的 200/800 和 FiQA 的 500/648 两组划分内部，开发与保留部分的查询 ID、规范化查询文本、标注为相关的原文 ID 三项交集都为空。文本先做 NFKC 和大小写折叠，再只保留字母和数字。这个检查不排除近义改写，也不说明模型预训练时是否见过这些数据。

为便于核对开发子集，查询 ID 按字符串升序排列，每行一个，以 LF 结尾，以 UTF-8 编码后取 SHA-256。商品的 200 条对应 `fafa1e68c599c8fbbf17ca1e8c5e9ba925dd18e56cbae67b6beadb046cf93086`。FiQA 官方 dev 的 500 条对应 `ec9a4e5d0c3daa4cfbd465934a328f681bcdc87882d023ca7ff5b023a76642b1`。

### 中文商品检索

[电商逐题排名、耗时和置信区间](evidence/rag/v4/ecom.json)

| 集合 | 指标 | V3 | V4 | 增量及 95% 区间 |
| --- | --- | ---: | ---: | ---: |
| 全部 1,000 条 | Hit@1 | 48.90% | 56.10% | +7.20 个百分点 [4.70, 9.80] |
| | Recall@10 | 76.00% | 84.70% | +8.70 个百分点 [6.70, 10.70] |
| | nDCG@10 | 0.62398 | 0.70350 | +0.07952 [0.06320, 0.09620] |
| 本轮保留 800 条 | Hit@1 | 46.88% | 55.00% | +8.13 个百分点 [5.25, 11.00] |
| | Recall@10 | 75.13% | 84.25% | +9.13 个百分点 [6.88, 11.38] |
| | nDCG@10 | 0.61019 | 0.69556 | +0.08537 [0.06624, 0.10492] |

首位改对 122 条、改错 50 条，净增 72 条，p=3.95×10⁻⁸。保留集改对 105 条、改错 40 条，p=6.49×10⁻⁸。1,000 个目标中有 100 个从前十之外进入前十，另有 13 个跌出前十。122 个首位改善里有 97 个是原本就在前十的商品向前移动。50 个首位回退里有 47 个仍能在前十找到。

| 在新候选上的消融 | Hit@1 | Recall@10 | nDCG@10 |
| --- | ---: | ---: | ---: |
| 仅第一阶段 | 47.60% | 77.60% | 0.61814 |
| 仅用重排模型分数决定次序 | 54.40% | 84.10% | 0.69224 |
| 取前 30 个候选做融合重排 | 56.10% | 83.40% | 0.69761 |
| 完整策略 | 56.10% | 84.70% | 0.70350 |

只用新召回阶段时，首位比旧版完整流程低 1.3 个百分点。配套重排是主要增益来源。扩大重排深度从 30 到 100 又带来 1.3 个百分点的 Recall@10，首位没有变化。该消融重复使用同一候选池中已打出的分数，不能直接推算小预算下的真实时延。

两版重排降级均为 0 次。p50 从 221.1 到 313.1 毫秒，p95 从 261.1 到 356.9 毫秒。V4 的 963 条查询返回十篇不同结果，17 条无结果。对照本次 V3 与历史归档，972 条完整排名完全一致，三项汇总指标相同。近似索引重建后可能存在细小差异。

### 英文长文检索

[FiQA 逐题排名、耗时和置信区间](evidence/rag/v4/fiqa.json)

| 官方 test 全部 648 条 | V3 | V4 | 增量及 95% 区间 |
| --- | ---: | ---: | ---: |
| Hit@1 | 39.35% | 43.83% | +4.48 个百分点 [1.85, 7.10] |
| Recall@10 | 45.71% | 52.18% | +6.47 个百分点 [4.55, 8.46] |
| nDCG@10 | 0.39174 | 0.44775 | +0.05601 [0.04066, 0.07114] |

首位从 255 条命中提高到 284 条，54 条改对、25 条改错，双侧 p=0.00147。42 条改对来自原先在前十的证据上移，另 12 条原先未进前十。25 条回退中有 22 条仍在前十。两版都给每条问题返回了十个不同来源。

按“前十有没有至少一篇相关文档”计，63 条从无到有，17 条从有到无。按“前十包含几篇相关文档”计，122 条增加，36 条减少。FiQA 一道题可能对应多篇文章，因此这两种计数都不能代替逐题平均的 Recall@10。

| 新候选的排序方式 | Hit@1 | Recall@10 | nDCG@10 |
| --- | ---: | ---: | ---: |
| 只取第一阶段的前十个片段再去重 | 43.06% | 48.43% | 0.42440 |
| 仅用重排模型分数决定次序 | 39.04% | 49.15% | 0.40617 |
| 保留首阶段分数，去掉同源多段加分 | 43.06% | 51.17% | 0.43875 |
| 只重排 30 个候选，保留同源加分 | 43.83% | 51.43% | 0.44348 |
| 完整策略，重排 45 个候选 | 43.83% | 52.18% | 0.44775 |

长文上，只有 311 条查询的前十个原始片段来自十篇不同文章。第一阶段与完整策略的差异包含了返回不同来源的收益。直接依赖交叉编码器会丢失第一阶段的排序信号，首位命中比只取第一阶段低 4.01 个百分点。控制重排深度后，聚合同源不同段落分别带来约 0.77 个百分点的 Hit@1、1.01 个百分点的 Recall@10 和 0.00900 的 nDCG@10。把预算从 30 放宽到 45，首位持平，Recall@10 又提高 0.76 个百分点。

两版重排降级均为 0 次。p50 从 643.0 到 901.9 毫秒，p95 从 958.9 到 1,215.8 毫秒。历史 V3 的三项指标为 39.51%、45.94%、0.39377，本次重建旧索引后 616/648 条完整排名与历史一致。正文采用同一轮成对结果。即使单看历史 V3，当前三项也都更高。

### 历史基线与问题难度

为了检查索引重建对结论的影响，额外用 [V3 FiQA 归档](evidence/rag/v3/fiqa.json)逐题替换对照组排名，保持 V4 不变。相对历史版本，首位 54 胜 26 负，p=0.00232。三项差值依次为 +4.32 个百分点、+6.24 个百分点、+0.05398，所有区间下界仍高于零。这个检查复用了同一批 V4 结果，不增加样本数。

按相关原文数量再看本轮 FiQA 的 648 题。220 题仅有一篇标注相关原文，首位 18 胜 10 负，p=0.185。428 题有多篇标注相关原文，首位 36 胜 15 负，p=0.00460，Recall@10 从 40.94% 到 48.17%。这些是事后分组，单文档组没有足够证据单独宣称首位显著提升。多文档组仍有超过一半的标注证据未进前十。

## 三、默认 FAQ 和真实服务验证

### 默认路径回归

原有六篇 FAQ 继续使用校准保护。用 [check_policy_scope.py](../scripts/check_policy_scope.py) 在隔离库重新执行 smoke 23 题、挑战 14 题、回归 340 题、边界 48 题、配对 48 题。字符 n-gram 和 MiniLM 各跑 473 题，两条路径均有 389 题命中正确首位，84 题按预期返回空列表。两个结果对象与 [V3 的 guarded 归档](evidence/rag/v3/scope.json)完全相同，包含逐题顺序、全部排名和各组统计，无需重复保存相同数据。默认问答质量保持不变。

### Live 端到端冒烟

[服务验证脚本](../scripts/verify_retrieval_service.py)通过 ASGI 调用真实 FastAPI 路由，使用独立临时目录、Chroma 内存库、临时鉴权信息和实际的 OpenAI Responses 客户端。先调用 `/knowledge/add` 写入四篇合成资料，再按题调用 `/search` 与 `/chat`，最后检查 `/tickets` 为空。每题使用独立会话。

每组都有成对干扰文档，例如容量相异的两种保温杯、行李柜关闭时间不同的两个游客中心。通过要求是搜索首篇正确、实际触发重排、答案含目标数值且不含干扰数值、引用目标文章、没有工单、Live 服务未降级。此处验证了可观测的回答要素，无法检查自由文本的所有错误。

| 最终代码 | 六项全部通过 | Live 完成数 | 输入 / 输出 token |
| --- | ---: | ---: | ---: |
| [中文商品](evidence/rag/v4/service_catalog.json) | 4/4 | 16/16 | 4,858 / 981 |
| [英文长文](evidence/rag/v4/service_passage.json) | 4/4 | 16/16 | 33,179 / 975 |

两组使用 `gpt-6.1-sol`，服务代码摘要相同，均未创建工单。此前[商品首次联调](evidence/rag/v4/service_catalog_first.json)也通过 4/4，消耗 16 次请求、13,156 个输入和 1,115 个输出 token。首次联调早于检索代码最后一次调整，单独保留，未重复计入最终八题。

意图配对另消耗 1,565 次网关请求，返回用量的 1,564 次合计 2,028,103 个输入和 85,055 个输出 token。检索公开集评测使用本地向量模型和重排器，未调用生成式模型。未使用本地 Qwen。公开集的排序提升与这八道合成题的服务通过率分别报告。没有做大规模真实用户回答正确率的对照实验。

## 四、如何在服务里启用

项目默认启动仍使用 `confidence` 检索和原有意图路径。增强依赖额外的模型、资源和新索引，须显式开启。没有改写本机的 `.env`，仓库不包含密钥、模型权重和业务数据。

### 启用意图增强

在已有 Live 网关配置的基础上增加下列设置。下节提供公开向量库的构建命令。

```dotenv
ECHOMIND_MODE=live
ECHOMIND_INTENT_STRATEGY=retrieval
ECHOMIND_INTENT_SUPPORT_PATH=./data/models/intent-support-v1.npz
ECHOMIND_INTENT_CONTRAST=true
```

### 选择知识检索策略

商品库配置如下。`CATALOG_DIR` 指向两个 CoROM 模型所在的父目录。

```dotenv
ECHOMIND_KNOWLEDGE_FUSION=catalog
ECHOMIND_KNOWLEDGE_CATALOG_DIR=./data/models
ECHOMIND_KNOWLEDGE_ENCODER_DEVICE=cuda
ECHOMIND_KNOWLEDGE_RERANKER_DEVICE=cuda
```

长文库配置如下。两组选择一组，切换前清空其他知识模型路径。

```dotenv
ECHOMIND_KNOWLEDGE_FUSION=passage
ECHOMIND_KNOWLEDGE_E5_DIR=./data/models/multilingual-e5-large-instruct
ECHOMIND_KNOWLEDGE_RERANKER_DIR=./data/models/bge-reranker-v2-m3
ECHOMIND_KNOWLEDGE_ENCODER_DEVICE=cuda
ECHOMIND_KNOWLEDGE_RERANKER_DEVICE=cuda
```

1. 有旧数据时先备份并暂停知识写入。确认当前集合名和实际 Chroma 路径。以默认旧集合迁往商品库为例，运行 `python -m scripts.reindex_knowledge --chroma-dir ./data/chroma --source knowledge_base --catalog-dir data/models/nlp_corom_sentence-embedding_chinese-base-ecom --device cuda`。迁往长文库改用 `--e5-dir data/models/multilingual-e5-large-instruct`。远端 Chroma 使用 `--host` 和 `--port` 代替 `--chroma-dir`。迁移工具使用具体编码器目录，与服务的 `CATALOG_DIR` 参数不同。
2. [迁移脚本](../scripts/reindex_knowledge.py)只处理知识集合。写入独立集合，核对 ID、原文及元数据，遇到冲突会停止。切换后用带干扰资料的问题检查首位、引用、延迟与降级计数。确认通过后再恢复写入。服务没有自动双写。
3. 回滚意图增强时设 `ECHOMIND_INTENT_CONTRAST=false`。回滚知识库前先同步切换后的资料变更，再恢复旧融合策略、旧模型目录并重启。回到默认知识库时使用 `confidence` 并清空可选知识模型目录。保留原索引直至校验通过。

### Docker CPU 路径

运行 `python -m scripts.prepare_retrieval_assets catalog e5 reranker --bundle data/ranking --with-intent` 可将两组已验证权重及公开向量库复制到一个**新目录**。只部署商品库可只选 `catalog`，只部署长文库可选 `e5 reranker`。`--with-intent` 仅接受归档中的公开向量库。不要将整个业务数据目录作为模型目录挂载。

[Compose 覆盖配置](../docker-compose.ranking.yml)把该目录只读挂载到 `/app/data/models`，两个设备都设为 `cpu`。容器使用上面的相对模型路径。先执行 `docker compose --env-file .env.example -f docker-compose.yml -f docker-compose.ranking.yml config --quiet` 检查配置。实际部署时使用自己的 Live 环境和同一组 `-f` 参数。CPU 需要独立测量延迟和并发容量。

验证时曾遇到 Windows 临时文件权限导致 Linux 非 root 用户无法读取模型的问题。现在在目标目录创建临时文件，让它继承目录权限，校验完整文件摘要后再以硬链接发布，避免覆盖同名文件。目标分区须支持硬链接。

本次在断网 Linux 容器内，以 UID 1000、2 个 CPU 核和 7 GiB 内存上限分别加载两种配置。两次都通过了支持库分类、两条新资料入库、真实重排和首位校验。此项验证覆盖模型和文件权限，未调用网关。

## 五、复现与验证

### 离线核对归档

以下使用仓库内的脱敏证据。依赖安装完成后，校验不需要 API 密钥、公开语料或大模型权重。意图归档保存标签、分支和状态，检索归档保存公开题号、相关文档 ID 和各阶段排名。复算与重新请求模型是两种不同的验证。

```powershell
python -m pip install -r requirements-dev.txt
python -m evaluation.intent_revision
python -m scripts.audit_intent_changes
python -m evaluation.rag_revision --check-code
python -m scripts.audit_rag_changes --stress-checks
python -m scripts.verify_retrieval_service
python -m pytest -q tests/test_intent_revision.py tests/test_rag_revision.py tests/test_knowledge_revision.py
```

### 从公开数据重新构建

基准环境使用 Python 3.11。`--fetch` 会下载公开文件，已有文件只验证摘要。首次使用 MiniLM 可能需要下载 Chroma 的默认模型。实测使用 Windows 与 PyTorch 2.11.0 的 CUDA 12.8 构建，GPU 机器需要先安装对应版本的 PyTorch。

```powershell
git submodule update --init -- third_party/official_dynamic
python -m pip install -r requirements-dev.txt -r requirements-retrieval-bench.txt
python -m scripts.prepare_retrieval_assets fineec bitext ecom fiqa encoder catalog e5 reranker --fetch
python -m scripts.build_intent_support --public --output data/models/intent-support-v1.npz
python -m evaluation.intent_revision --check-splits
python -m scripts.audit_intent_changes --explain-changes
python -m evaluation.rag_revision --check-splits --check-code
```

从训练划分重新生成的支持库 SHA-256 为 `4e10f93d02b01d91f381cb2b48302c89f518ecfbf2486e111f7b3f8dc87918f8`，1,179 条标签和向量均与归档版本一致。不同系统浮点库可能产生差异。若不一致，先核查运行环境，正式配对工具会拒绝混用。

**V3 的 BGE 导出需要独立环境。** 同样的权重在服务依赖 Transformers 4.46.3 下会导出 391 个节点，使用 5.27.1 导出 384 个节点。两者都能通过短句、混合批次和 512 token 数值验证，但不能混用索引。下面用独立解释器导出一次，随后仍用原来的基准环境。导出目录必须是新路径。

```powershell
python -m venv .venv-bge-export
.\.venv-bge-export\Scripts\python.exe -m pip install -r requirements-bge-export.txt
.\.venv-bge-export\Scripts\python.exe -m scripts.export_knowledge_encoder data/models/bge-small-zh-v1.5 data/benchmarks/rank-v3/bge-zh
Get-FileHash -Algorithm SHA256 data/benchmarks/rank-v3/bge-zh/model.onnx
```

实测恢复的计算图 SHA-256 为 `eb9d1c0d8323ba14ef3eb00e2232d94727dfd39142fcce03db417d7178a296c3`，与历史 V3 完全相同。三个数值校验的最大绝对误差均小于 2×10⁻⁷。建索引前先核对这个摘要。

```powershell
python -m scripts.retrieval_corpus ecom --neural --bge-dir data/benchmarks/rank-v3/bge-zh
python -m scripts.retrieval_corpus ecom --neural --catalog-dir data/models/nlp_corom_sentence-embedding_chinese-base-ecom --cuda
python -m scripts.retrieval_corpus fiqa --neural
python -m scripts.retrieval_corpus fiqa --neural --e5-dir data/models/multilingual-e5-large-instruct --cuda
python -m evaluation.rag_revision --dataset ecom --measure --device cuda --output logs/check/ecom.json
python -m evaluation.rag_revision --dataset fiqa --measure --device cuda --output logs/check/fiqa.json
python -m scripts.check_policy_scope --output logs/check/faq.json
```

公开索引在 `logs/rag_m4/indices` 下按数据集和编码器隔离。重新跑正式测试需指定新的输出文件，同名中断记录用于续跑。Windows 路径含中文时，建库后要确认 HNSW 已持久化，脚本会检查索引标记。若用 CPU，去掉建索引命令里的 `--cuda` 并将评测设备改为 `cpu`，延迟需另测。

### Live 复测

下列命令需要已配置的 Live API，会按调用量计费。第一条跑两版分类，第二条经过服务入口。请使用新的输出路径，保留原始归档。

```powershell
python -m evaluation.intent_revision --live --report logs/check/intent.json --check-splits
python -m scripts.verify_retrieval_service --live --folder logs/check/service --device cuda
```

### 工程回归

| 环境 | 测试结果 | 语句覆盖率 |
| --- | ---: | ---: |
| Windows，Python 3.11.15，含 PyTorch 2.11 | 1,457 通过，0 跳过 | 89.61% |
| 断网 Linux，Python 3.12.16，含 CPU PyTorch 2.11 | 1,457 通过，0 跳过 | 89.82% |
| 断网 Linux，基础镜像 | 1,451 通过，6 跳过 | 88.48% |

基础测试镜像不带 PyTorch，跳过两个张量测试和四个模型文件测试。完整 Linux 环境通过 BuildKit 的只读挂载复用 `ranking` 镜像里的 CPU 依赖，并重新运行全部测试。Windows 最终回归和 Linux 基础镜像各出现 7,580 条警告，按来源归类均来自 `chromadb/types.py:144`。Chroma 0.6.3 在实例上访问了 Pydantic 2.13.4 已弃用的 `model_fields` 接口。此次保留固定依赖，后续升级时应重测已有 Chroma 集合的读取与迁移。

按项目 `.coveragerc` 统计语句覆盖率，最低要求为 85%。在本机执行了 CI 的 51 条离线评测与校验命令，全部通过。Ruff 检查与格式校验覆盖 230 个文件。`pip check` 以及默认、BGE、ranking 三组 Compose 配置校验均通过。

```powershell
python -m pytest -q --cov --cov-report=term-missing --cov-fail-under=85 -W error::ResourceWarning -W error::pytest.PytestUnraisableExceptionWarning
python -m ruff check .
python -m ruff format --check .
python -m pip check
```

- [分类边界测试](../tests/test_intent_revision.py)覆盖下单、条件句、否定、转人工、模型失败、复用相同请求和统计区间。
- [检索测试](../tests/test_knowledge_revision.py)覆盖独立索引、模型哈希、策略约束、词项保护、短长文本的批次还原、重复段落和超时。[排名归档测试](../tests/test_rag_revision.py)会重算指标，检测篡改、缺失、重复文档和不一致的 Live 记录。
- [断点续跑测试](../tests/test_revision_resume.py)模拟限流和两套检索任务的中断。已保存的失败请求保留在分母，续跑会拒绝不一致的模型或设备配置。检索每 20 条保存一次，意图逐批保存，进程意外终止时未写入的最后一批可能需要重跑。
- [模型文件测试](../tests/test_retrieval_checkpoints.py)临时生成小型 BERT 与 XLM-R，覆盖真实反序列化、单条和批量结果一致性、损坏的权重、锁竞争与超时恢复。随机初始化的小模型只用于程序正确性验证。
- 在默认生产镜像中，以非 root 用户启动只监听容器内部的 Uvicorn。用 [demo.py](../scripts/demo.py) 通过真实 HTTP 检查退款追问、多 Agent 分工和工单状态流转，通用 8/8、物流 14/14，随后 4 并发的 24 个热缓存请求全部成功。该环境使用进程内存储和嵌入式 Chroma，不能据此估算外部 Redis 或真实模型的吞吐。

### 五服务恢复验证

在独立 Compose 项目中启动应用、Nginx、Redis、Chroma 和 Prometheus，使用本机动态端口和全新数据卷。就绪接口确认 Redis 已连接、Chroma 是服务端模式。通过 Nginx 再跑演示，通用 8/8、物流 14/14。应用容器执行 `python -m evaluation.retrieval --neural`，内置检索集 19 题首位命中，4 题按预期拒答。

[故障恢复脚本](../scripts/check_stack.py)仅针对这套可丢弃的演示栈执行。故障和恢复均通过实际 HTTP 请求及存储记录核对。

| 操作 | 实测现象 |
| --- | --- |
| 导入知识并建单，重启应用 | 客户端重新发现动态端口，工单状态和知识首位结果保留 |
| 停止 Redis | `/health` 返回 200，`/ready` 返回 503，对话标记为降级 |
| 恢复 Redis | 前三轮顺序完整，八轮后保留最近六条消息和摘要，两者 TTL 生效 |
| 停止 Chroma | 检索降级，重复转人工复用原工单，状态查询仍可用 |
| 恢复 Chroma | 就绪恢复，可继续处理工单，Prometheus 能查询到降级次数 |

## 六、面试时如何说明取舍

### 一分钟项目介绍

我在 EchoMind 里负责意图路由和知识检索。先把两步分开评测，定位到购买意愿和执行请求经常混淆，长文章也会有多个相似片段占据前排。我给意图分类增加了可选的本地复核，让相近主题互相竞争，保留转人工授权边界。用同一份真实模型输出做对照，主集错误从 102 条降到 82 条，没有增加模型请求。检索端给商品和长文分开选模型，融合首阶段分数并限制同源证据重复加分。公开集上商品和长文首位分别提高 7.20 和 4.48 个百分点。两条路径的检索中位耗时分别增加约 92 和 259 毫秒，所以我保留了默认轻量配置，并提供独立索引和回滚方式。

### 可能的追问

**为什么没有直接换大模型？** 在保持同一次 Live 分类结果不变时，仍能用本地示例改善购买兴趣、明确操作和费用咨询之间的判别。这样能单独看到判别逻辑的作用。下一步需要补充有业务定义的转人工与投诉样本，不能为提高标签分数放宽建单授权。

**为什么两种库使用不同方案？** 商品名称短，行业模型能比较品牌、类型和修饰语。FiQA 文章长，多段可能共同支持同一个答案，必须把段落证据和原文返回顺序分开考虑。若只保留重排器，长文首位反而下降。保留召回分数且限制同源投票次数，才能同时兼顾首位和覆盖。

**收益值得上线吗？** 若知识库只有六篇 FAQ，继续用轻量默认路径。若业务库与实验语料相近，先用自己的历史查询做脱敏标注和并行回放，核对正确引用、无答案拒答、超时与 p95，再决定开关。重排深度 30 的离线结果值得在延迟要求严格的环境中单独实测。本次没有测量该预算的真实耗时。
