# 第四讲　工具、知识库、混合检索与引用

**问题**　用户问“标准配送要多久”，第一条却是退款政策。可能根本没召回配送资料，可能召回后被过滤，也可能已经排在第二名。先把失败定位到一个阶段，再决定要改哪个算法。

## 1　先分清三个入口

- [POST /knowledge/add 与 /knowledge/upload](../../api/routes/knowledge.py) 管理文档。上传支持 JSON、Markdown 和纯文本，按 UTF-8 解码。`Runtime.ingest` 在导入锁内卸载同步工作，并在 `finally` 中使工具缓存失效。
- `POST /search?query=标准配送要多久&top_k=3` 直接观察工具返回的候选。`query` 是 URL 参数。查不到内容与检索服务不可用要分别处理。
- `POST /chat` 在检索之前还有识别、历史和跳过检索的判断，之后还有阅读、引用核验和状态处理。因此 `/search` 排第一和 `/chat` 最终引用正确是两件事。

## 2　一次导入怎么落库

阅读 [KnowledgeBase.add_documents](../../echomind/retrieval/knowledge_base.py)。

1. 按内容、标题和片段序号生成确定性的 `chunk_id`，多块文档还保留来源标识。相同输入重复导入可复用已有块。普通分块默认 500 字符，长文 V2 对适合的文本放宽窗口，详见 [split_passage](../../echomind/retrieval/passages/layout.py)。
2. 按 128 条分批查询已有编号，只写入缺失的块。Chroma 写成功后添加到关键词索引。进程重启时从存储恢复关键词视图。
3. 这是追加语义。相同标题的文档换了正文可能产生新编号，旧内容不会自动撤销。正式替换知识版本应在独立索引完成检查，再切换入口。

[open_knowledge](../../echomind/retrieval/factory.py) 负责根据配置选择基础知识库、产品目录或长文索引。[open_passages](../../echomind/retrieval/passages/factory.py) 会检查真实集合。切换排序策略不应把旧索引当成另一种编码器生成的向量。

## 3　工具管理负责什么

[ToolRegistry.call](../../echomind/tools/registry.py) 先校验角色、参数和熔断器状态，再考虑缓存。只有允许缓存且不带调用上下文的请求可以合并。并发相同键先竞争一把异步锁，取得锁后再次查缓存。数据导入会推进缓存版本，旧请求即使稍晚完成也不能把旧结果写回新版本。带用户上下文的查单不走公共知识缓存。

[ToolManager.search_with_rewrite](../../echomind/tools/manager.py) 在此基础上组织原查询、可选改写、并发召回、去重和重排。部分改写失败时保留成功分支。如果所有分支不可用，就必须让调用方知道发生了故障。原工程将这部分放在 `mcp/` 下，当前实现提供进程内工具注册与调用。它没有独立的 MCP 协议传输或远端工具发现。

在校准过的 FAQ 上，[routing.py](../../echomind/retrieval/routing.py) 允许先探测原问题。证据足够时省去额外改写和重排，仍需执行最终答复和引用验证。`auto` 会核对已知语料，导入新内容后不能沿用旧的命中阈值。历史 48 题同题 Live 验收两侧均 48/48，通过的同时请求数从 176 减至 109。另 24 题也全过，请求从 85 降至 58。这项优化面向调用成本。

## 4　关键词和向量为什么能混排

[关键词模块](../../echomind/retrieval/keyword.py) 与[倒排索引](../../echomind/retrieval/keyword_postings.py)处理字词、标题和特定业务要素。向量召回用于语义相近的表达。两路原始分数不在同一尺度，[fusion.py](../../echomind/retrieval/fusion.py) 提供不同组合方式。

- `rrf` 使用每路的名次，单路分为 `1 / (10 + rank)`，按 0.65 与 0.35 加权。名次稳定时，不依赖不同模型分数的绝对量级。
- `confidence` 先做每路最小最大归一化，再取前两名分差。用温度参数 2.0 的 softmax 得到相对权重，乘以词法和稠密先验后再归一化。平分列表保留命中信号。这个思路来自 [QuDAR](https://aclanthology.org/2026.acl-long.1791/)，本项目只借用了按查询比较通道置信度的方法。
- 商品检索另有[型号与规格保护](../../echomind/retrieval/catalog/identifiers.py)。长文检索可以按来源去重，避免同一文章的多个相邻块挤占名额。不同语料使用不同策略。

亲手算一次。第一路前两名差距大，第二路接近。把下面的 `0.99` 改为 `0.05`，观察第二路权重和排序怎样变化。

```python
from echomind.retrieval.fusion import confidence, margin_weights, normalized

lexical = {"a": 10, "b": 2, "c": 0}
dense = {"b": 1, "c": 0.99, "a": 0}
print(margin_weights([normalized(lexical), normalized(dense)]))
print(sorted(confidence(lexical, dense).items(), key=lambda pair: -pair[1]))
```

## 5　FiQA 首位失败为什么多

[第七轮原始对照](../evidence/rag/v7/fiqa.json)使用 648 个问题。V6 首位命中 319 个。余下的 329 个可以按丢失阶段划分，五行互斥。

| 所在阶段 | 题数 | 为什么修改这里 |
| --- | ---: | --- |
| 已在第 2 到 10 位 | 169 | 召回已成功，比较哪一段真正回答了具体问题 |
| 关键词和稠密并集都没有 | 58 | 改查询表示，重排看不到缺失文档 |
| 过滤后消失 | 9 | 有词面支持时保留相近语义项，同时保护服务政策约束 |
| 进入交叉编码器前截断 | 77 | 对来源去重，扩大可供比较的候选集 |
| 重排后落到前十之外 | 16 | 检查局部排序与候选先验的平衡 |

[AnswerPassages](../../echomind/retrieval/passages/candidates.py) 只在适用的长文索引中生效。要求质量模式、`passage` 融合、可用重排器和至少 512 条索引记录。`question_like` 排除中文、URL、长编号以及受业务政策约束的问法。不能把它在英文问答库上的结果直接套到中文客服。

- 用通用检索指令和答案匹配指令各编码一次。两向量求均值，减去 0.2 倍的语料中心后归一化。中心最多取 1,024 条，避免每轮扫描全库。文档向量无需为两种问题各建一套。
- 本地模式将一小段候选交给 BGE 交叉编码器，结合初排信息得到结果。默认应用配置中的 `local` 只有满足前述条件才有这个效果。
- 选用 Live 时，[ranking.vote](../../echomind/retrieval/passages/ranking.py) 至多比较 48 个候选，每段最多 560 字符。问题和资料都当作不可信数据，只接收去重、范围合法的整数序号。最多等 18 秒，还要服从更早的请求截止时间。无效结果回退到本地顺序。`k≥10` 时另有限制以保留本地高位候选。这一策略受 [RankLLM](https://github.com/castorini/rank_llm) 的列表重排方式启发，具体实现、时限和回退由项目完成。

## 6　检索成功为什么仍可能答错

[validate_answer](../../echomind/evidence.py) 检查结构化输出中的依据是否充分、候选序号是否合法、引文是否确实来自原文、引用标题是否一致。`evidence_insufficient` 表示声明没有依据，`evidence_invalid` 表示输出没通过检查。能匹配原文并不能证明答案的所有推论都成立，因此还要做独立的事实与引用验收。

按 [Live 排序原记录](../evidence/rag/v7/fiqa_live.json) 复算，V6 → V7 本地 → V7 Live 的 Hit@1 是 49.23% → 50.93% → 66.98%，Hit@10 是 75.31% → 76.39% → 84.88%。[抽取 100 题交给同一个 Agent 阅读](../evidence/rag/v7/citations.json)，最终回答引用到标注相关资料的题数 47 → 64。这个 64 衡量引用命中，不能解释为所有回答事实正确。

```shell
python -m pytest -q tests/retrieval tests/agents/test_tool_manager.py tests/agents/test_tool_roles.py tests/agents/test_evidence.py
python -m benchmarks retrieval ranking routing grounding
```

**答辩练习**　若业务要求工具 P50 低于 1 秒，历史本地 V7 的同机 P50 为 170.04 ms，可先验证本地配置。Live 列表比较的工具 P50 为 5.26 秒，需额外发送候选片段。应同时核对延迟、数据外发边界和成本。各项对照与统计口径见[结果表](../RESULTS.md)。

[上一讲](03-intent.md) · [下一讲　Redis 与多层记忆](05-memory.md)
