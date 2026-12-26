# 混合检索优化与评测报告

## 目标

本轮改造优化 KnowledgeBase 的候选召回和排序，服务入口仍是 Pipeline、MCPToolManager、knowledge_search 和 KnowledgeBase.search。应用默认使用 ECHOMIND_KNOWLEDGE_FUSION=confidence，设置为 rrf 可以回退到改造前的加权倒数排名。

改造包含三部分。

- core/lexicon.py 增加查询侧的客套话清理、业务同义词和上下文提示。查询分词不会改变已经写入 Chroma 的向量。
- mcp/knowledge_base.py 保留向量和 FTS5 两路召回，使用一次向量查询共享新旧方案的候选。关键词命中的向量候选之外的片段会补回，经过业务操作约束和词语锚点过滤。
- core/retrieval_fusion.py 实现归一化、top-1 与 top-2 margin、temperature=2 的 softmax 和固定的 0.65/0.35 词项与向量先验。该部分对应 QuDAR-confidence 的公开公式。

## 论文与官方实现

借鉴的是 QuDAR 的 query-wise confidence fusion。论文描述了从每路 top-1 与 top-2 分数差推断当前检索路可靠性的做法。项目只接入 confidence fusion，并保留已有的两路召回和客服领域过滤，没有接入论文中的四路检索、LLM 相关性评分和训练流程。[ACL 2026 论文](https://aclanthology.org/2026.acl-long.1791/) · [官方代码固定提交](https://github.com/kaist-dmlab/QuDAR/tree/0702721e82799d0489850d3f94ac787da43436ad)

scripts/verify_qudar.py 会先校验官方 fusion.py 和 results.py 的 SHA-256，再加载纯函数。4 条作者样例和 258 组包含空列表、并列分数、单元素和负分的输入共比较 10,891 个权重与融合值，最大绝对误差为 0。

## 数据集

| 数据集 | 用途 | 规模 |
| --- | --- | ---: |
| 项目 regression | 领域回归 | 300 个有答案，40 个库外 |
| 项目 boundary | 未参与原始开发的边界题 | 36 个有答案，12 个库外 |
| MTEB EcomRetrieval test | 中文电商公开评测 | 1,000 个查询，100,902 篇 corpus |
| BEIR FiQA test | 英文金融公开评测 | 648 个查询，57,638 篇 corpus，按项目 500 字符切为 115,371 个片段 |

公开数据只使用官方 test split。公开集按原始 corpus id 去重，同一来源的多个片段只算一个相关来源。数据下载、哈希校验、分块和索引构建在 scripts/retrieval_corpus.py。

## 检索结果

所有结果都来自同一批候选的 paired ablation。baseline 是旧关键词和旧 RRF，terms_only 只换查询词，margin_only 只换 margin 融合，fixed 使用新查询词和固定 0.65/0.35 归一化，proposed 使用新查询词和 margin 自适应权重。

### 项目回归

| 索引 | baseline Hit@1 | proposed Hit@1 | baseline Recall@3 | proposed Recall@3 | baseline MRR@3 | proposed MRR@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ngram regression | 92.0% | 100.0% | 98.33% | 100.0% | 0.9489 | 1.0000 |
| MiniLM regression | 92.67% | 100.0% | 98.33% | 100.0% | 0.9544 | 1.0000 |
| ngram boundary | 94.44% | 97.22% | 97.22% | 97.22% | 0.9583 | 0.9722 |
| MiniLM boundary | 94.44% | 97.22% | 97.22% | 97.22% | 0.9583 | 0.9722 |

40 个 regression 库外问题中两套索引都保持 40 个空结果。boundary 的 12 个库外问题有 6 个返回空结果。其余误召回集中在知识库只覆盖部分业务字段的问法，不能用排序指标代替回答可用性。

### 公开数据

| 数据集与索引 | baseline Hit@1 | proposed Hit@1 | baseline Recall@10 | proposed Recall@10 | baseline nDCG@10 | proposed nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EcomRetrieval ngram | 25.5% | 29.8% | 57.3% | 57.4% | 0.4048 | 0.4269 |
| EcomRetrieval MiniLM | 27.7% | 29.6% | 58.1% | 58.2% | 0.4230 | 0.4314 |
| FiQA MiniLM | 24.2% | 22.5% | 28.8% | 36.7% | 0.2432 | 0.2743 |

EcomRetrieval 的 paired nDCG@10 增量为 0.0222，95% bootstrap 区间为 [0.0151, 0.0297]。FiQA 的首位命中下降，但 Recall@10 增长 7.86 个百分点，nDCG@10 增长 0.0310。该结果支持把改造用于提高候选覆盖，同时需要针对英文金融查询增加专门的首位排序策略或重排评测。

在 EcomRetrieval 上，proposed - fixed 的 nDCG 增量为 0.00034，95% 区间包含 0。当前公开结果不能证明动态权重单独带来稳定收益，主要收益来自查询词和归一化融合。

## Agent 链路验证

scripts/compare_rag_chat.py 使用隔离的 demo FastAPI 应用运行 425 道内部题，分别切换 rrf 和 confidence。它记录来源标题、实际引用标题、检索 trace 和意图，并检查引用必须属于当前响应的来源。

修正物流提示前，regression 中正确来源引用为 279/300，改造后为 290/300。补充物流时间与退件邮费的语义边界后，正确来源引用为 295/300。排序指标仍然单独保存，避免把文档命中直接当成最终回答正确。

## 代码级回归

专项测试覆盖以下边界。

- 旧 rrf 和新 confidence 的数学公式、空列表、单元素、并列分数和温度参数。
- 一次向量请求共享五组 ablation，改造前 Git 快照与 rrf 回退模式在 425 道题、三个 Top-K 上返回一致。
- FTS5 标题命中补回、业务操作约束、工具缓存、HTTP /search 和 Windows 中文路径下 Chroma HNSW 文件重开。
- 官方数据哈希、FiQA test-only join、断点构建、报告完整性、逐条排名重算和 /chat 引用来源校验。
- 物流轨迹更新时间和送达时效的区分，退件快递费不会再注入标准配送时效。

重现命令如下。

~~~powershell
.\.venv-win\Scripts\python.exe -m scripts.verify_qudar
.\.venv-win\Scripts\python.exe -m pytest -q tests/test_hybrid_retrieval.py tests/test_hybrid_benchmark.py tests/test_shipping.py
.\.venv-win\Scripts\python.exe -m evaluation.hybrid_benchmark --dataset smoke challenge regression boundary --directory docs/evidence/rag
.\.venv-win\Scripts\python.exe -m evaluation.hybrid_benchmark --dataset ecom --neural --directory docs/evidence/rag
.\.venv-win\Scripts\python.exe -m scripts.compare_rag_chat --output docs/evidence/rag_chat.json
~~~

公开评测的逐条脱敏结果保存在 docs/evidence/rag，对话链路结果保存在 docs/evidence/rag_chat.json。
