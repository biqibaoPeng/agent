# 意图识别与 RAG 第三版优化报告

## 结论

本轮优化保留原有 Retrieval 流程，在两个边界较明显的模块增加了可关闭、可校验的增强。

- 意图识别使用公开训练样本构建脱离文本的 MiniLM 向量支持库。它只在英文、无历史、非人工转接、非明确命令等受控条件下参与决策。
- RAG 使用本地固定版本的 BGE reranker。它只处理公开知识候选，不处理个人记忆。多路查询先合并和过滤，再统一重排一次。
- 内置六篇 FAQ 保留原有校准排序。知识库导入新文章后，校准失效，才启用第二阶段重排。
- 启动阶段校验模型与索引，不兼容时拒绝启动。请求阶段重排超时或分数无效时返回已通过过滤的召回结果。权限不足时直接拒绝工具调用。

意图支持库对 query 与 billing、complaint 混淆对使用单独的共识门槛，物流边界补充了 lost 和 slow 等表达。账户、账单等边界由原识别器的规则和模型融合路径处理。向量投票只在主流程给出初步类别后运行。

## 借鉴来源与融入方式

| 方向 | 公开论文和代码 | 项目中的取舍 |
| --- | --- | --- |
| 意图识别 | [ACL 2025 Dynamic Label Name Refinement](https://aclanthology.org/2025.acl-short.3/) 和[官方仓库](https://github.com/lilabgyutae/Dyanmic) | 论文通过训练样本检索帮助 LLM 理解混淆意图。项目没有改写生产标签，也没有把示例塞回 LLM prompt，而是用冻结的向量邻居作受限的后融合投票 |
| RAG | [ACL 2025 SetR](https://aclanthology.org/2025.acl-long.861/) 和[官方仓库](https://github.com/LGAI-Research/SetR) | 借鉴从单纯排序转向集合覆盖的思想，项目按 source_id 去重，并优先保留覆盖不同 policy operation 的证据。没有声称复现 SetR 的训练过程 |
| Reranker | [BAAI bge-reranker-v2-m3 模型卡](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 使用固定本地权重和 SHA-256 校验。模型是可选组件，不作为默认部署依赖 |

## 代码路径

### 意图

- core/intent_support.py 保存向量库格式、归一化、KNN 加权投票和安全门槛
- scripts/build_intent_support.py 从官方公开训练划分构建 1,179 条脱敏向量库
- core/intent_recognizer.py 在既有规则、历史上下文和模型分类之后执行受控后融合
- evaluation/intent_consensus.py 使用同一条 Live 请求比较 before 和 after
- scripts/audit_intent_consensus.py 对同一份 Live 结果做 nearest、uniform、weighted 的离线敏感性分析

### RAG

- mcp/knowledge_reranker.py 负责权重校验、长度分桶、批量打分、融合和 source 集合选择
- mcp/knowledge_base.py 负责候选召回、policy 过滤、校准语料保护和文档来源标识
- mcp/tool_manager.py 把多路改写的候选池与最终重排分开。候选池只用于内部合并，不能直接作为普通 top-k 返回
- evaluation/cross_retrieval.py 记录同一问题的 before、distinct、cross10、cross30、blended 和 after 六种结果
- scripts/prepare_retrieval_assets.py 只下载固定 revision 的缺失文件，下载后先验哈希，不覆盖已有文件

## 意图识别结果

Live 使用项目已配置的 gpt-6.1-sol，每条问题的两种方案共享同一请求，失败也保留在分母中。主集包含 1,022 道题，另外有 64 道边界题和 270 道独立 Bitext 迁移题。

| Split | Before | After | 改对 | 改错 |
| --- | ---: | ---: | ---: | ---: |
| boundaries | 62/64 | 62/64 | 0 | 0 |
| support_zh | 97/100 | 97/100 | 0 | 0 |
| shipping | 10/10 | 10/10 | 0 | 0 |
| FineEC | 189/200 | 192/200 | 3 | 0 |
| CureKart | 375/459 | 399/459 | 24 | 0 |
| SofMattress | 213/253 | 223/253 | 10 | 0 |
| **主集合** | **884/1,022** | **921/1,022** | **37** | **0** |
| Bitext transfer | 213/270 | 216/270 | 4 | 1 |

分组和合计均由[同轮逐题归档](evidence/intent_consensus.json)复算。主集合 Accuracy 从 86.50% 到 90.12%，Macro-F1 从 81.57% 到 84.85%，配对 McNemar p 为 1.46e-11。CureKart 和 SofMattress 贡献了 34 个纠正。更早的 915/1,022 取自另一次请求，两个轮次相差 6 题，不能全部归因于代码变化。Bitext 有 1 个回退和 1 次模型请求失败，均已计入统计，McNemar p 为 0.375，迁移收益尚不显著。

公开集有标签冲突。同一句 'Call me' 在 CureKart 与 SofMattress 中有不同标签。项目没有删除这些题，也没有用最终预测改写 gold。报告按数据集原始标签分别统计。

## RAG 结果

### EcomRetrieval

这是 MTEB 官方仓库的 dev 划分，1,000 个 query。项目使用本地固定语料和 qrels，不能把它描述成隐藏测试集。

| 指标 | Before | After | 变化 |
| --- | ---: | ---: | ---: |
| Hit@1 | 40.00% | 48.90% | +8.90 pp |
| Recall@10 | 72.10% | 76.00% | +3.90 pp |
| nDCG@10 | 0.55638 | 0.62398 | +0.06760 |
| query-paired nDCG 95% CI | — | — | [0.05301, 0.08227] |
| 改对 / 改错 | — | — | 126 / 37 |
| p50 / p95 | 125.8 / 165.0 ms | 217.9 / 282.0 ms | 增加本地计算 |

### FiQA

这是 BEIR FiQA 的 648 道 test query。

| 指标 | Before | After | 变化 |
| --- | ---: | ---: | ---: |
| Hit@1 | 34.26% | 39.51% | +5.25 pp |
| Recall@10 | 41.50% | 45.94% | +4.44 pp |
| nDCG@10 | 0.35756 | 0.39377 | +0.03621 |
| query-paired nDCG 95% CI | — | — | [0.02075, 0.05168] |
| 改对 / 改错 | — | — | 71 / 37 |
| p50 / p95 | 332.1 / 690.5 ms | 734.2 / 1117.7 ms | 增加本地计算 |

两套数据集均为 0 次 reranker fallback。RAG 指标只评估文档排序和覆盖，不等价于最终生成答案的事实准确率。

## 消融和保护性验证

- Ecom 上只启用第一阶段候选和 source 去重，Hit@1 不变。加入 cross-encoder 后 Hit@1 达到 48.9%。
- FiQA 上 source 去重使 Recall@10 从 41.50% 到 42.53%，完整重排后达到 45.94%。
- 内置 FAQ 在 ngram 和 MiniLM 两种配置的 473 道 scope 题上保持原结果。强制关闭校准后，重排会在 regression 集出现错误，说明校准保护不是装饰逻辑。
- 真实扩展 /chat 36 题配对实验中，旧方案 33/36，新方案 36/36。旧方案有 2 个 provider failure，新方案没有 failure。由于该实验存在网关波动，不能把 3 题净增全部归因于 reranker。新方案远端 rank 阶段调用从 15 次降为 0 次，总模型请求从 107 降为 93。
- 意图、RAG、服务归档和资产下载专项测试全部通过。全量 pytest 通过 1,365 项，覆盖率 88.81%。

## 配置与回退

安装基础依赖后，重排和公开语料评测是可选依赖。

    .venv-rank/Scripts/python.exe -m pip install -r requirements-reranker.txt
    .venv-rank/Scripts/python.exe -m pip install -r requirements-retrieval-bench.txt

服务配置使用：

    ECHOMIND_INTENT_STRATEGY=retrieval
    ECHOMIND_INTENT_SUPPORT_PATH=./data/models/intent-support-v1.npz
    ECHOMIND_KNOWLEDGE_RERANKER_DIR=./data/models/bge-reranker-v2-m3
    ECHOMIND_KNOWLEDGE_RERANKER_DEVICE=cuda

不设置这两个可选路径即可回到原有意图和 RAG 路径。ECHOMIND_MODE=demo 不允许 BGE Live 知识索引配置。生产环境应先导出并重建独立知识索引，再通过 docker-compose.bge.yml 只读挂载。

重建公开索引和验证文件时，第二条导出命令须在单独安装 [requirements-bge-export.txt](../requirements-bge-export.txt) 的 Python 3.11 环境中运行。导出后回到检索环境。服务端 Transformers 4.46.3 导出的图与历史对照哈希不同，复现细节见 [V4 报告](INTENT_RAG_V4.md)。

    python -m scripts.prepare_retrieval_assets bitext ecom fiqa reranker encoder
    python -m scripts.export_knowledge_encoder data/models/bge-small-zh-v1.5 data/benchmarks/rank-v3/bge-zh
    python -m scripts.retrieval_corpus ecom --neural --bge-dir data/benchmarks/rank-v3/bge-zh
    python -m evaluation.cross_retrieval --dataset ecom --bge-dir data/benchmarks/rank-v3/bge-zh --reranker-dir data/models/bge-reranker-v2-m3 --device cuda --output logs/rank-v3/ecom-new.json

prepare_retrieval_assets 默认只校验本地文件。增加 --fetch 才允许下载，且下载完成并通过 SHA-256 后才原子发布。已有文件永远不会被覆盖。

## 复现与 CI

脱敏归档不含原始用户文本、模型回复或密钥。以下命令不访问网络：

    python -m evaluation.intent_consensus
    python -m evaluation.cross_retrieval
    python -m scripts.check_policy_scope
    python -m scripts.benchmark_service_revision policy --expanded
    python -m pytest -q tests/test_intent_support.py tests/test_cross_retrieval.py tests/test_intent_rag_archives.py

GitHub Actions 已加入意图归档、RAG 归档、scope audit 和扩展服务报告的离线校验。Live 评测仍需显式使用 --live，不会在 CI 中自动产生费用。

## 复现限制

- 意图主结果来自一次 Live 配对运行。它反映当前模型、网关和提示词版本，不能直接当成模型普适能力。
- Bitext transfer 是稳定哈希抽样的 270 题，训练集和测试题去重过，但仍属于迁移观察，不是盲测。
- Ecom 是 MTEB dev，FiQA 是 BEIR test。两者均是公开数据。
- reranker 延迟受 GPU、CUDA、批次和 Chroma 冷热缓存影响。最终报告保留 p50/p95，不用一次机器时间推断所有部署延迟。
- 公开 retrieval 指标不能替代最终回答评分。面试中应说明二阶段重排改善了证据排序，但生成答案还需要独立事实性评测。

