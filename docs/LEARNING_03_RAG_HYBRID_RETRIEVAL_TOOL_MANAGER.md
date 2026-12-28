# EchoMind 第三讲 · 跟着一句退款追问读懂 RAG、混合检索与工具管理器

[第一讲 · 启动与请求链路](LEARNING_01_STARTUP_REQUEST_ORCHESTRATOR.md) · [第二讲 · 意图识别](LEARNING_02_INTENT_RECOGNIZER.md) · [本讲主入口](../api/service.py#L99)

用户先说“申请退款”，再问“那多久能到账？”。第二讲解释了为什么主意图是 `billing`。这一讲要追到答案里的 **5–7 个工作日** 究竟从哪一行代码、哪段资料来，途中哪些判断可能让系统答错。

先看内置 demo 的 [《退款政策》原文](../mcp/knowledge_base.py#L319)。第 323 行是“提交后 1–3 个工作日内审核”，第 324 行是“审核通过后 5–7 个工作日内退回原支付账户”。两个数字分别对应审核和到账。即使搜到了正确标题，把二者混为一谈仍会答错。

**第一次读**，跟着第 1–7 节走一次请求，先弄清资料从哪里来、为什么选中、如何进入回答。**第二次读**，运行实验 A 和 G，观察有历史、没证据、依赖故障三种情况。

| 我想弄懂 | 阅读位置 |
|---|---|
| 请求如何进入、知识怎样入库 | [1. 请求链路](#request) · [2. 启动与入库](#ingestion) |
| 工具何时实际执行，如何找出候选 | [3. 调用与缓存](#tools) · [4. 两路召回](#recall) |
| 如何从候选中选出资料并生成答案 | [5. 过滤与融合手算](#fusion) · [6. 去重与重排](#rerank) · [7. 回答与来源](#answer) |
| 依赖失败会怎样，怎样证明优化有效 | [8. 故障与熔断](#failure) · [9. 评测与对照](#evaluation) |
| 想先动手或进行面试演练 | [10. 七个实验](#labs) · [11. 调试与面试自测](#practice) |

<a id="request"></a>

## 1. 先看现象，再沿调用栈读代码

### 1.1 为什么同一句话会搜出两种结果

本讲在同一个进程内测试应用中调用了 `POST /search` 和 `POST /chat`。前两行的对话复用同一个 `conv_id`。其余行用新会话，故障行还先清空了工具缓存。知识库使用内置六篇文档，未访问真实模型。

| 输入或条件 | `/search` 单独搜原句 | `/chat` 得到的来源 | `knowledge_used` | `degraded` |
|---|---|---|---|---|
| 申请退款 | 200，退款政策、订单查询 | 退款政策、订单查询 | true | false |
| 那多久能到账？ | 200，空列表 | 退款政策、订单查询 | true | false |
| 怎么注销账户 | 200，空列表 | 空列表 | false | false |
| 模拟向量查询抛出异常，再问申请退款 | 503 | 200，空列表 | false | true |
| 解除异常，再问申请退款 | 200，退款政策、订单查询 | 退款政策、订单查询 | true | false |

区别从入口就开始了。[`/search`](../api/main.py#L204) 从 URL 查询参数读取 `query`，默认 `top_k=5`，直接调用工具管理器。它没有聊天历史。[`/chat`](../api/main.py#L150) 在服务层读取历史、识别意图，再由 `Pipeline.run` 决定是否检索。本次对比把 `/search` 的 `top_k` 也设为 3，便于排除返回条数的影响。

### 1.2 RAG 在项目里具体做了哪三件事

RAG 是检索增强生成（Retrieval-Augmented Generation）。在这个项目里，可以通过下面三个变量看清它的作用。

| 阶段 | 代码里的对象 | 本轮示例 |
|---|---|---|
| 检索 | `query` → `ToolResult.data` | 通过补全后的问题找出《退款政策》等片段 |
| 增强 | `req.knowledge` 和 `req.context` | 把检索文档与本轮允许使用的历史资料分别传给回答阶段 |
| 生成 | `BaseAgent._call_llm` | demo 选取原文组织回答，live 把资料和原问题交给模型 |

先打开 [`Pipeline.run`](../api/service.py#L94)。这是上一讲结束的地方。下面保留检索分支的实际判断。读 demo 追问时，`until` 为空、`adaptive` 为假，`shipping_workflow` 也为空。

~~~python
if not skip and req.urgency != UrgencyLevel.CRITICAL and "工单" not in req.message:
    query = req.message
    previous = follow_up_context(query, req.history)
    if req.intent not in {IntentCategory.TECHNICAL, IntentCategory.ACCOUNT}:
        req.shipping = shipping_guide(query, req.history)
    if req.shipping:
        query = f"{query} {req.shipping.keyword}"[:4000]
        req.trace.append("shipping_guidance")
    elif previous:
        query = (previous[:180] + " " + query).strip()
    if self.shipping_workflow:
        req.shipping_action = self.shipping_workflow.bind(req, pending)
    if req.shipping_action is None:
        options = {}
        if until is not None:
            options["optional_until"] = until
        if adaptive and req.provider_failed and not recognition.budget_expired:
            # The same provider serves intent, rewrite and rerank. Keep the
            # required knowledge lookup and answer, omit optional generation.
            options["allow_generation"] = False
            req.trace.append("retrieval_provider_fallback")
        elif adaptive and not previous and self.orch.can_probe_retrieval(req):
            options["probe_original"] = True
        result = await self.tools.search_with_rewrite(
            "knowledge_search", query, top_k=3, **options
        )
        retrieval_failed = not result.success
        req.knowledge = result.data or []
        if result.direct:
            req.trace.append("retrieval_direct")
        if result.budget_stage:
            req.trace.append("retrieval_budget_" + result.budget_stage)
            retrieval_failed = True
        req.trace.append("knowledge_search" if result.success else "knowledge_unavailable")
        if result.reranked:
            req.trace.append("rerank")
~~~

`skip` 包括问候、明确转人工和正面反馈。最高紧急度、含“工单”的消息也不走这里。对于这次退款追问，调用 `search_with_rewrite` 时可以同时看到三个值。

~~~text
req.message   = "那多久能到账？"
previous      = "申请退款"
query         = "申请退款 那多久能到账？"
~~~

保留 `req.message` 的好处是后续生成和会话记录都能看到用户原话。补全后的 `query` 专供检索使用。这里做了基于历史的确定性补全，稍后还会看到可选的模型查询改写。

### 1.3 接下来应该在哪些函数里单步执行

~~~text
Pipeline.run                                      api/service.py
  └─ MCPToolManager.search_with_rewrite            mcp/tool_manager.py
       ├─ 可选的原查询检索 → 满足条件即返回候选，继续回答和核验
       ├─ rewrite_query                           构造原查询和可选子查询
       ├─ asyncio.gather
       │    └─ 每个子查询调用 call
       │         ├─ 参数校验、同键锁、缓存读取
       │         └─ 未命中时 _execute → _invoke
       │              └─ KnowledgeBase.search_handler
       │                   └─ asyncio.to_thread → KnowledgeBase.search
       │                        ├─ Chroma.query → 向量排名
       │                        ├─ KeywordIndex.search → FTS5 排名
       │                        ├─ Chroma.get → 补取仅关键词命中的片段
       │                        └─ 过滤、融合打分、返回单路候选
       ├─ 过滤分支结果、复核原问题、合并去重
       └─ _rerank → 最终 Top-K
Pipeline.run → req.knowledge → AgentOrchestrator.run → BaseAgent._call_llm
ChatService._turn → 打包 response、sources、trace、degraded
~~~

**看清并发边界。** `asyncio.gather` 调度的是不同子查询。一次 `KnowledgeBase.search` 内部先查 Chroma，再查 FTS5。两张候选表是独立召回的，但当前实现按顺序执行。这个顺序会决定第 8 节中的故障表现。

<a id="ingestion"></a>

## 2. 启动和入库时，搜索所需的数据从哪里来

### 2.1 先找到 knowledge_search 对应的函数

请求里只传了字符串 `"knowledge_search"`。回到 [`Runtime.open`](../api/service.py#L327)，查看启动时怎样创建 `KnowledgeBase`。接着看 [注册知识工具](../api/service.py#L375)。

~~~python
runtime.tools = MCPToolManager(**config)
runtime.tools.register(knowledge_tool(runtime.kb))
orch = AgentOrchestrator(**config, skill_manager=runtime.skills)
~~~

[`knowledge_tool(kb)`](../api/service.py#L29) 把一个 Python 方法封装成 [`Tool`](../mcp/tool_manager.py#L127)。管理器将它放进 `self._tools` 字典，此后按名字取回工具。

| 工具配置 | 当前值 | 运行含义 |
|---|---|---|
| `name` / `handler` | `knowledge_search` / `kb.search_handler` | 通过工具名找到这个知识库实例的异步方法 |
| `schema` | `query` 必填、最长 4000，`top_k` 为 1–20 的整数 | 禁止额外参数，参数错误在执行前返回 |
| `cache_ttl` | 300 秒 | 符合条件的单个子查询结果可在进程内复用 |
| `timeout_s` | 5 秒 | 限制一次工具处理函数的等待时间 |
| `supports_rerank` | `True` | 允许在直接调用工具时申请重排，聊天路径统一在候选合并后重排 |
| `accept_result` | 用改写前的检索词再次检查业务操作 | 防止改写时把用户问的具体操作丢掉 |
| `fallback` | 默认 `None` | 知识检索失败时没有预填的“替代知识” |

项目中的 [`MCPToolManager`](../mcp/tool_manager.py#L1) 是进程内注册与调度组件。这里没有远程 MCP 工具发现、协议握手或 MCP 服务端，详见 [MCP 能力边界](MCP.md)。在这条链上，`Pipeline` 主动决定检索时机，模型可以辅助改写和重排。

### 2.2 Chroma 放在哪里，与使用哪种向量是两个选择

看 [`connect_chroma` 和 `collection`](../mcp/knowledge_base.py#L50)。

| 选择 | 源码判断 | 结果 |
|---|---|---|
| 存储连接 | `chroma_host` 有值 | 通过 `HttpClient` 访问 Chroma 服务，例如 Compose 中的 chromadb |
| 存储连接 | `chroma_host` 为空 | `PersistentClient` 使用本机目录 |
| 向量与集合 | `local=True`，应用 demo 模式 | `knowledge_base_ngram_v1`，使用 1024 维本地哈希向量，距离方式为 cosine |
| 向量与集合 | `local=False`，应用 live 模式 | `knowledge_base`，使用 Chroma 的默认嵌入配置 |

因此 demo 也可以连接独立的 Chroma 服务。检索评测还会显式传入 `EphemeralClient`，让本次数据只存在于实验进程。不要把第二讲识别意图用的 256 维字符向量和这里的 1024 维知识向量混用。

[`KnowledgeBase.__init__`](../mcp/knowledge_base.py#L142) 建立集合后，创建一个 [`KeywordIndex`](../mcp/knowledge_base.py#L81)。它使用 SQLite 的 `:memory:` 数据库，与工单使用的 `tickets.sqlite3` 分开。

- **集合为空**时，`_load_default_docs()` 直接从 [源码中的六篇文档](../mcp/knowledge_base.py#L315) 建库。`data/demo_docs/` 里的文件可用于额外导入。
- **已有片段**时，`_load_keywords()` 每批从 Chroma 读取 2,048 条正文和元数据，重建当前实例的 FTS5 索引。

这解释了为什么应用重建知识库对象后，仍能按标题命中。代价是启动时需要扫描已有数据。多个 worker 共享远端 Chroma 时，每个 worker 的 FTS5 和结果缓存仍各自独立。

### 2.3 新知识怎样入库，重复导入会发生什么

先看 [`/knowledge/add` 和 `/knowledge/upload`](../api/main.py#L228)。两者都经过管理员依赖，最终交给 [`Runtime.ingest`](../api/service.py#L426)。批量 JSON 接口使用 `{"documents": [{"title": "...", "content": "..."}]}`，上传 JSON 文件则使用文档数组。上传 Markdown 或纯文本时，文件名去掉扩展名作为标题。

[`BatchDocInput`](../api/schemas.py#L61) 约束每批 1–100 篇，每篇正文最多 20 万字符，整批正文最多 50 万字符。上传文件单独限制在 10 MiB 以内。

~~~python
async with self.import_lock:
    try:
        added = await asyncio.to_thread(self.kb.add_documents, documents)
        return {
            "added_chunks": added,
            "total_chunks": await asyncio.to_thread(lambda: self.kb.doc_count),
        }
    finally:
        self.tools.invalidate()
~~~

继续进入 [`add_documents`](../mcp/knowledge_base.py#L188)，按实际执行顺序读。

1. 标题和正文去掉首尾空白，正文交给 [`_chunk_text`](../mcp/knowledge_base.py#L298)。默认窗口为 500 **个字符**。只要后面还剩正文，就在窗口后半段寻找最后一个句号、换行、感叹号或问号，具体分隔符是 `。`、换行、`！`、`？`。找不到就硬切。相邻块没有重叠。
2. 用标题、从 0 开始的块序号、片段正文共同计算 ID。字典 `rows` 先去掉同一批里的重复块。
3. 在实例锁内，每 128 个 ID 向 Chroma 查询一次已有记录，只写未出现的 ID。先 `upsert` 到 Chroma，再向 FTS5 增加对应记录。
4. 返回新增片段数量。`Runtime.ingest` 的 `finally` 会令本进程的工具缓存失效，即使本次全部重复或中途抛出异常也会执行。

~~~python
key = hashlib.sha256(
    json.dumps([title, i, chunk], ensure_ascii=False).encode()
).hexdigest()
rows[key] = (chunk, {"title": title, "chunk_index": i, "total_chunks": len(chunks)})
~~~

**设计取舍**　完全相同的文档重复入库会得到相同 ID。同名政策修改正文后，变更的块通常会获得新 ID，原有块不会自动删除。新旧条款可能同时参与检索。两个存储的写入也没有跨库事务，若 Chroma 写入成功而 FTS5 更新失败，仅靠重试相同文档可能跳过已存在的 ID。当前可通过重新构建知识库实例重建关键词索引。生产场景还需版本生效规则和索引同步机制。

<a id="tools"></a>

## 3. 回到请求，工具管理器如何发起检索

### 3.1 原查询怎样变成子查询

先看 [`can_probe_retrieval`](../agents/agent_orchestrator.py#L631)，再跟进 [`search_with_rewrite`](../mcp/tool_manager.py#L368)。在 Live 模式下，已校准的知识库可以先用用户原话查一次。低置信度、历史追问、多 Agent、个人物流、工单、紧急请求等不会走这条捷径。本讲的“那多久能到账？”带有历史，仍走原来的追问路径。

原查询已有结果时，[支持度函数](../core/retrieval_routing.py#L23) 先检查关键词、操作约束和前两名的相对差距。第二名达到第一名分数的 80% 就放弃直取。通过检查后，用 `min(第一名分数, 1) × (1 + 相对差距) / 2` 计算支持度。完整流程的参考分为 1，允许差距 0.35。假设首两项得分为 0.9 和 0.3，其他条件均满足，则支持度为 0.75，超过 0.65，可以省下改写和重排。这个阈值来自当前样例库的校准，不能直接套给其他知识库。详见[对照实验和跨库检查](RAG_ROUTING.md)。

留意下面的分支和失败处理。

- 原查询通过时，`trace` 出现 `retrieval_direct`。Agent 仍要生成回答，并通过证据核验。
- demo 没有模型客户端，直接返回 `[query]`。所以本轮只有“申请退款 那多久能到账？”这一条检索请求。
- 需要改写时，[模型改写](../mcp/tool_manager.py#L321) 默认请求 3 条子查询。解析 JSON 数组，剔除空值、非字符串和超过 500 个字符的改写，再保留原查询并按出现顺序去重。若原查询已完成且索引版本仍有效，后续只调度其余子查询。
- 模型调用失败、输出无法解析时，保留原查询继续搜。仅凭 `degraded=false` 看不出改写是否成功。

- 意图模型已失败时，设置 `allow_generation=False`，直接以原问题查库。它仍会过滤不支持请求操作的候选。即使拿到回复和引用，本轮仍计为降级，下一轮正常请求可以重新调用模型。

下面是合并分支的关键代码，省略了原查询试搜和截止时间判断。每条查询仍按同一个 `recall_k` 查库。

~~~python
recall_k = max(top_k, 5)

async def recall(text):
    return await self.call(
        tool_name, {"query": text, "top_k": recall_k}, context, use_cache=True
    )

results = await asyncio.gather(*(recall(q) for q in sub_queries), return_exceptions=True)
recalls = [*initial, *results]
candidates = self._merge_hits(tool_name, query, recalls)
~~~

`return_exceptions=True` 让编排层可以逐项检查各分支的返回值。某一条改写执行失败，其余分支仍有机会提供证据。`gather` 仍要等待这些分支完成，不能把它描述为“第一条命中就返回”。

### 3.2 为什么单次对话会看到 3、5、15 三个数字

| 观察位置 | 计算 | 只有 6 个块的内置库 | 有 1000 个块的库 |
|---|---|---:|---:|
| `Pipeline.run` 最终希望提供的条数 | `top_k=3` | 至多 3 | 至多 3 |
| `search_with_rewrite` 每个子查询的返回上限 | `recall_k=max(3,5)` | 至多 5 | 至多 5 |
| `KnowledgeBase.search` 单个索引的候选深度 | `depth=min(count,max(10,k*3))` | 6 | 15 |

第三行的 `k` 是传给知识库的子查询上限，还会受数据量和 20 条上限约束。取更多候选是为了给操作过滤、合并、去重与重排留下空间。最终只剩两个合格片段时就返回两个。`top_k` 是上限。

### 3.3 call 先确认工具权限，再验参数和查缓存

[`call`](../mcp/tool_manager.py#L210) 先按工具名取 `Tool`。检查 [`allowed_roles`](../mcp/tool_manager.py#L225) 后才调用 [`_validate_params`](../mcp/tool_manager.py#L587)。这里手动实现了项目用到的一组 Schema 约束，包括必填、未知字段、类型、数值范围和字符串长度。比如 `top_k=True` 在 Python 中容易被当作整数，校验器专门排除了这种情况。无效参数直接返回失败的 `ToolResult`，不会增加后端的连续失败次数。

跟着一次物流改址调用走一遍。

1. [注册工具](../core/shipping_state.py#L72)时，将授权范围设为 `frozenset({"shipping_workflow"})`。旧的公开知识检索没有这项限制。空集合不允许任何调用方。
2. [物流工作流](../core/shipping_state.py#L140)用独立关键字参数 `caller_role` 表明身份。调度器不从用户输入、模型参数或 `context` 读取权限。没有授权时立即返回，缓存、降级函数和熔断器都不会参与。[带改写的检索入口](../mcp/tool_manager.py#L382)也先拒绝受限工具。
3. 受限工具通过授权后仍须检查参数。它的结果不会进入共享缓存或传给模型重排。状态机还会复核归属、发货状态及对同一地址的一次性确认。角色本身无法完成改址。
4. 在 [`test_tool_roles.py`](../tests/test_tool_roles.py) 跟踪预热、并发和冒用参数三种情况。这里的防线在进程内，受信调用方用代码指定角色。注册新工具时必须单独决定是否对所有调用方公开。

再看普通知识检索的缓存条件。

~~~python
cacheable = use_cache and tool.cache_ttl > 0 and context is None
version = self._generation
k = rerank_top_k if rerank_top_k > 0 and tool.supports_rerank else 0
if not cacheable:
    return await self._execute(tool, params, context, k)
~~~

这里的 `context` 是 `call` 的额外工具上下文，和 Agent 使用的 `req.context` 是两个变量。聊天主链没有给检索工具传额外上下文，追问已经补全进了 `params["query"]`。即便传的是空字典 `{}`，也会跳过共享缓存。

还要注意一个同名变量。这里的 `k` 控制是否要求**单个工具调用**立即重排。`search_with_rewrite` 调用 `call` 时没传 `rerank_top_k`，所以这里的 `k=0`。真正控制子查询文档数量的是 `params["top_k"]=5`。

### 3.4 相同查询同时到达时，为什么只执行一次

[`_cache_key`](../mcp/tool_manager.py#L536) 用工具名、序列化参数和单次调用的重排上限构造缓存键。锁键还包含当前缓存版本。看 [缓存的二次检查](../mcp/tool_manager.py#L242)。

~~~python
key = f"{version}:{self._cache_key(name, params, k)}"
lock = self._locks.setdefault(key, asyncio.Lock())
async with lock:
    if (cached := self._get_cache(name, params, k)) is not None:
        tool.stats.cache_hits += 1
        return ToolResult(True, deepcopy(cached[0]), name, cached=True, reranked=cached[1])
    result = await self._execute(tool, params, context, k)
    if result.success and not result.error and version == self._generation:
        self._set_cache(
            name, params, deepcopy(result.data), tool.cache_ttl, k, result.reranked
        )
    return result
~~~

把十个并发请求缩成两个来看。两个输入满足缓存条件，并且第一个请求成功。

~~~text
请求 A    获得锁 → 查不到缓存 → 执行检索 → 写入结果 → 释放锁
请求 B    等待同一把锁                              → 获得锁 → 再查缓存 → 取副本
~~~

关键在 **拿到锁之后再查缓存**。等待者看到第一个请求刚写入的结果，就可以跳过实际查询。第一次失败时不会缓存失败结果，后续等待者可能逐个重试。熔断器用来限制后续真实失败的次数。锁放在 `WeakValueDictionary`，没有其他引用后可以释放。

| 容易混淆的地方 | 代码中的行为 |
|---|---|
| 是否缓存整条对话 | 这里只缓存可复用的单次工具结果。live 查询改写仍可先发起，合并后的模型重排也可能再次发生。 |
| 返回的是不是同一份列表 | 缓存写入和命中时都使用深拷贝，调用者改动结果不会污染缓存。 |
| 容量到了怎么办 | [`_set_cache`](../mcp/tool_manager.py#L557) 达到 5000 项时按字典顺序清掉前 1250 项。命中不会移到尾部，与第二讲的 LRU 策略不同。 |
| 多个服务实例能否共享 | 缓存、锁和熔断器属于进程内对象，不跨 worker 共享。 |

**一个很适合面试的竞态问题。** A 正在查旧知识，管理员刚导入新政策，B 随后查同一句话。如果只清空字典，A 迟到的结果还可能把旧值写回。这里 [`invalidate()`](../mcp/tool_manager.py#L197) 同时递增 `_generation` 并清缓存。B 会用新版本的锁，A 完成时版本不符，不能回填当前缓存。A 自己仍可能拿到旧结果。见 [并发失效测试](../tests/test_tool_manager.py#L92)。

### 3.5 未命中缓存时怎样跨入知识库

[`_execute`](../mcp/tool_manager.py#L255) 检查熔断器，再用 `asyncio.wait_for` 限制工具处理函数。`_invoke` 可以调用同步或异步函数。这里注册的是 [`KnowledgeBase.search_handler`](../mcp/knowledge_base.py#L294)。

~~~python
async def search_handler(self, params, context):
    return await asyncio.to_thread(self.search, params["query"], params.get("top_k", 5))
~~~

`search` 调用同步的 Chroma 和 SQLite 接口。`to_thread` 将这段工作移到线程中，事件循环可以继续处理其他协程。等待超时后，已经开始运行的同步函数仍可能在后台完成。工具的 5 秒超时也没有覆盖等锁、模型改写、合并重排和生成回答。外层 [`ChatService.answer`](../api/service.py#L194) 还有默认 45 秒的整轮预算。

<a id="recall"></a>

## 4. KnowledgeBase.search 怎样得到两份候选

### 4.1 把中文问题拆成可检索的词

打开 [`core/lexicon.py`](../core/lexicon.py#L64)。文档入库、向量编码和查询各自使用哪些词，决定了上线时是否要重建索引。

| 函数 | 做什么 | 举例 |
|---|---|---|
| `terms` | 英文数字串整体保留，连续中文取相邻两字，单个中文字先保留 | “申请退款”得到“申请、请退、退款”，错误码 401 保留为整体 |
| `concepts` | 根据业务词表增加规范表达 | “退钱”补“退款”，“闪退”补“崩溃”，“口令”补“密码” |
| `lexical_terms` | 过滤孤立中文字，合并规范词，移除停用词 | 去掉“请问、怎么、需要”等常用词，返回一个集合 |
| [`query_terms`](../core/lexicon.py#L109) | 只处理查询，切掉客套话后再取二元词，用上下文消除歧义 | “退件快递费”补入“退货运费”，避免“快递”误命中配送标题 |

本轮问题的关键词集合排序后如下。

~~~text
原句      久能、到账、多久、能到、那多
补全以后  久能、到账、多久、申请、能到、请退、退款、那多
~~~

原文写的是“款项将在 5-7 个工作日内退回原支付账户”，没有直接写“多久到账”。加上“申请退款”后，才有“退款”这个与政策标题重合的词。

### 4.2 第一路调用 Chroma

[`KnowledgeBase.search`](../mcp/knowledge_base.py#L217) 去掉首尾空白。新版用 `query_terms` 得到关键词，回退模式 `rrf` 用原来的 `lexical_terms`。[`candidate_sets`](../mcp/knowledge_base.py#L223) 将请求数量限制在 1 到 20 之间，再按库中实际片段数取较小值。无关键词或库为空时跳过向量搜索。

~~~python
depth = min(count, max(10, k * 3))
results = self._collection.query(query_texts=[query], n_results=depth)
~~~

demo 中，[`LocalEmbedding`](../mcp/knowledge_base.py#L35) 把 `terms(text)` 得到的词映射到 1024 维向量，按哈希结果给相应维度加一或减一，再做归一化。这样可以离线运行。它主要反映字面重合，效果不能直接外推到神经嵌入模型。

知识入库时，`documents` 存片段正文，标题放在 `metadatas`。因此只存在于标题里的专有名词可能在正文向量排名里靠后。这里保留 `documents[id] = (正文, 元数据)` 和 `dense[id] = -distance`。Chroma 返回的距离越小，取负后的分数越高。传给向量模型的仍是完整的本次检索串。

### 4.3 第二路调用 SQLite FTS5

[`KeywordIndex.add`](../mcp/knowledge_base.py#L95) 预先把标题词、正文词和业务概念分别写成空格分隔的文本，解决中文原句缺少空格的问题。FTS5 表有四列。

~~~sql
CREATE VIRTUAL TABLE chunks USING fts5(id UNINDEXED, title, body, concepts)
~~~

[`KeywordIndex.search`](../mcp/knowledge_base.py#L108) 从排序后的查询词中最多取 64 个，每个用双引号包起来，以 `OR` 连接。实际 SQL 逻辑如下。

~~~sql
SELECT id, bm25(chunks, 0, 2, 1, 4) AS distance FROM chunks
WHERE chunks MATCH ? ORDER BY distance, id LIMIT ?
~~~

四个列权重分别对应 `id=0`、`title=2`、`body=1`、`concepts=4`。SQLite 按这里的 BM25 排序，再以 ID 处理并列。这里的 BM25 越小越靠前。Python 层取负，得到按分数降序的 `lexical[id]`，与向量分数方向一致。概念列的权重提高了规范业务词的影响。因为写入的是去重词集合，正文中重复同一词不会像原始全文那样不断增加这个词的词频。

### 4.4 只有关键词命中的片段怎样回来

[`_join_candidates`](../mcp/knowledge_base.py#L256) 负责把 FTS5 找到、向量列表遗漏的候选补回来。

~~~python
lexical = self._keywords.search(tokens, depth)
missing = [key for key in lexical if key not in documents]
~~~

当 `missing` 非空，程序会通过 `self._collection.get(ids=missing, ...)` 补取这些 ID 的正文和元数据。一个片段即使没进向量候选，也有机会参与融合。

假设标题是《高原雪豹》，正文只有“只在指定范围内提供服务”。用户搜索“雪豹”。实验 B 会把向量返回值模拟为空，观察 FTS5 仍然按标题找回它，再用同一客户端创建新的知识库实例复查。注意这里只有向量**列表**为空，Chroma 仍能提供正文。

<a id="fusion"></a>

## 5. 为什么近邻会被删掉，剩下的片段怎样计分

### 5.1 先过滤，后计算排名

[候选过滤](../mcp/knowledge_base.py#L270) 对每个候选做两道检查。

~~~python
source = title + " " + doc
if not supports_operation(operations, source):
    continue
if key not in lexical and not tokens.intersection(lexical_terms(source)):
    continue
~~~

**第一道检查用户要求的具体操作。** 例如“怎么注销账户”与《账户安全》都含“账户”，但后者只写了改密码、锁定账户和两步验证。查询提取到“注销”操作组，片段没有“注销、销户、删除账号、删除账户”中的任何一个词，于是被剔除。

[`required_operations` 与 `supports_operation`](../core/lexicon.py#L121) 有一个重要边界。没有匹配到操作组时此项放行。如果同一句命中多个组，当前实现用 `any`，满足任意一组就会通过。它只要求字面出现，也不能判断“支持”和“暂不支持”的区别。因此不能承诺单个片段已经回答了复合问题的全部诉求。

**第二道检查是否有词语依据。** 候选进了 FTS5 排名，或者查询词与标题、正文的 `lexical_terms` 有重合，满足任一条件即可。只靠向量接近且找不到词语依据的片段会被剔除。这有助于库外问题返回空，但也可能漏掉用词完全不同的正确答案。

### 5.2 从两路原始分数算出退款政策的排序分

[`Candidates.rank`](../mcp/knowledge_base.py#L132) 调用[融合函数](../core/retrieval_fusion.py)，再给标题重合的片段加 `0.15`。检索配置通过 [`Runtime.open`](../api/service.py#L358) 传入。下面用实验 A 的“申请退款 那多久能到账？”走一遍 `confidence` 分支。

1. 每一路独立做 min-max 归一化。对每个分数减去本路最小值，再除以极差加 `1e-12`。原始列表保留了未通过操作检查的候选，归一化后只有通过检查的片段可以返回。
2. 看每一路前两名的分差。词项分差约为 `1`，向量分差约为 `0.416125`。温度为 2 的 softmax 得到约 `0.57247` 和 `0.42753`。单条或全同分的列表分差记为 0，随后把命中的贡献恢复为 1，保留仅凭标题就能找到的资料。
3. 乘以客服系统沿用的词项与向量先验 `0.65` 和 `0.35`，再除以两项之和，得到本题最终权重约 `0.71320` 和 `0.28680`。未召回的片段在该路贡献为 0。
4. 两路加权求和，标题重合时加一次 `0.15`。分数四舍五入到 6 位，按分数降序、ID 升序排列。

| 候选 | 词项归一分 | 向量归一分 | 标题奖励 | 计算过程 | 结果 |
|---|---:|---:|---|---|---:|
| 《退款政策》 | 1 | 1 | 0.15 | 0.71320 + 0.28680 + 0.15 | 1.15 |
| 《订单查询》 | 0 | 0.583875 | 0 | 0.28680 × 0.583875 | 约 0.167455 |

为什么《订单查询》也出现了？看 [这篇文档的正文](../mcp/knowledge_base.py#L333)，其中有“申请查件”，与问题里的“申请”重合。它可以进入候选，但它不提供退款到账时效。单看是否有检索结果，无法衡量回答是否正确。

**旧版为何更容易受标题影响？** 配置 `ECHOMIND_KNOWLEDGE_FUSION=rrf` 可切回[加权倒数排名融合](../core/retrieval_fusion.py#L45)。两路第一时，排名贡献最多为 `(0.35+0.65)/11≈0.090909`，小于标题奖励 `0.15`。旧分数为 `0.240909` 和 `0.083333`。新版归一化后两路贡献合计最高可达 1，正文证据有机会压过标题词重合。两版分数的数值不能直接比较。

这里的 `score` 只用于排序。第二讲的 `confidence=0.85` 来自意图识别，两者都不能解释为“用户有多大概率会成功退款”。

<a id="rerank"></a>

## 6. 从每个子查询返回，怎样合并与重排

### 6.1 合并前重新检查原问题

回到 [`search_with_rewrite`](../mcp/tool_manager.py#L459)。`results` 里每一项代表一个子查询的结果或异常。只有成功、没有错误且 `data` 为列表的 `ToolResult` 才被当作可用分支。它的列表可以为空。

~~~python
for item in r.data:
    if not isinstance(item, dict) or item.get("fallback") or not item.get("content"):
        continue
    if tool and tool.accept_result and not tool.accept_result(query, item):
        continue
    key = item.get("id") or (item.get("title"), item["content"])
    if key not in merged or item.get("score", 0) > merged[key].get("score", 0):
        merged[key] = item
~~~

这里有两个经常被忽略的细节。

- `accept_result(query, item)` 使用进入工具管理器时的原查询，也就是历史补全后的查询。假设“怎么注销账户”被模型改写成“账户安全”，子查询可能搜到密码文档。外层仍要求候选支持原问题中的注销操作。对照 [改写不能丢掉操作约束的测试](../tests/test_provider.py#L315)。
- 去重优先用片段 ID。缺少 ID 时才用“标题加正文”这个二元组。相同块多次出现只保留更高的 `score`。前一节在单个子查询内部融合向量和词项证据。这里合并多个子查询时采用最高分，不累加命中次数。

### 6.2 何时真的会有 rerank

[`_rerank`](../mcp/tool_manager.py#L487) 接收按 `score` 降序排列的候选。没有模型客户端或候选数不超过 `top_k` 时，直接截断并返回 `False`。因此本次退款追问的 demo 路径不会有 `"rerank"`。

当候选超过上限且有客户端时，程序把每个候选序列化，取前 200 个字符供模型判断。虽然提示词提到“打分”，解析器实际接受的是 **从 0 开始的候选索引列表**。

~~~python
for i in order:
    if type(i) is int and 0 <= i < len(items) and i not in seen:
        reranked.append(items[i])
        seen.add(i)
reranked.extend(item for i, item in enumerate(items) if i not in seen)
return reranked[:top_k], bool(seen)
~~~

用实验 E 的输入手动执行一遍。原始顺序是 `A(0.8)、B(0.7)、C(0.3)`，最终只取两条。模拟模型返回 `[true,1,1,-1,300]`。

1. `true` 是布尔值，不能当作候选编号。第一个整数 `1` 有效，选中 B。
2. 后一个 `1` 重复，`-1` 和 `300` 越界，全部跳过。
3. 漏掉的候选按原顺序补上 A、C。得到 B、A、C，截取前两项 B、A。

模型只改变顺序，返回分数仍是 B 的 0.7、A 的 0.8。因此重排后的第一个分数可能更低。`reranked=True` 表示至少接受了一个合法索引，即便顺序恰好未改变。异常或无法解析时回到原排序，仍可以返回可用证据。

**重排失败时怎样保住原问题？** 改写后的高分与原查询分数未必可比。共享预算生效时，若重排超时或没有返回有效排序，[回退逻辑](../mcp/tool_manager.py#L445) 先放原查询命中的文档，再补充改写得到的其他候选。预算耗尽会额外标记 `retrieval_budget_rewrite` 或 `retrieval_budget_rerank`，并返回 `degraded=true`。最后一次生成仍受整轮请求时限约束。可以用 [超时测试](../tests/test_retrieval_deadline.py) 检查异步取消、同键并发和原始文档顺序。

<a id="answer"></a>

## 7. 检索结果怎样进入回答

现在返回 [`Pipeline.run`](../api/service.py#L125)。工具结果的 `data` 进入 `req.knowledge`，然后编排器选择 Agent。对于贯穿本讲的追问，`billing` 会进入 `BillingAgent`。

### 7.1 demo 与 live 在这里分开

[demo 回答逻辑](../agents/agent_orchestrator.py#L189) 会按领域优先过滤标题。账单 Agent 优先找含“退款、账单、发票”的标题。普通退款追问会选首条对应文档，返回标题和最多 600 个字符的正文。扣款问题有单独的话术，不能把这条规则套到每个账单请求上。

[live 回答逻辑](../agents/agent_orchestrator.py#L217) 把会话记忆和检索资料打包，随后附上用户当前问题。

~~~python
background = json.dumps(
    {"memory": req.context, "documents": req.knowledge}, ensure_ascii=False
)
~~~

[`_build_system_prompt`](../agents/agent_orchestrator.py#L321) 把角色约束与匹配到的 Skills 加入系统提示词，要求把历史和检索资料作为参考数据，资料不足时明确说明。知识库提供政策事实，Skill 提供处理规范，用户是否已经到账仍需相应业务系统确认。
**检索成功后还可能没有来源。** 在适用证据核验的 Live 单 Agent 知识问答里，[回答检查](../agents/agent_orchestrator.py#L312) 会核对引文和候选。通过时记录 `evidence_supported`，只保留真正支持回答的来源。缺少资料时记为 `evidence_insufficient`，返回空来源。无效引文记为 `evidence_invalid` 并降级。demo、多 Agent 和带独立业务依据的操作路径有各自的规则，不能用同一条断言判断。参阅[证据充分性对照](RAG_EVIDENCE_SUFFICIENCY.md)。

### 7.2 接口里哪些字段能证明走过哪一步


[`ChatService._turn`](../api/service.py#L301) 最后组装响应。以下 JSON 只摘录示例中的部分字段，省略了正文、来源 ID 和耗时等信息。

~~~json
{
  "intent": "billing",
  "confidence": 0.85,
  "agent_type": "billing",
  "agents": ["billing"],
  "knowledge_used": true,
  "trace": ["intent", "knowledge_search"],
  "degraded": false
}
~~~

| 字段 | 能说明什么 | 仍需确认什么 |
|---|---|---|
| `trace` 中有 `knowledge_search` | 检索过程成功，可能得到空列表 | 有没有可用来源要看 `sources` |
| `knowledge_used` | 来自 `bool(req.visible_sources)`。核验开启时使用有效引用，其他路径通常取候选 | 无法证明回答的每个细节都正确 |
| `sources` | 每项保留 `id/title/score/chunk`，不包含正文 | 希望看到正文时用 `/search` 对照相同检索串 |
| `degraded` | 综合了分类、检索、Agent 和记忆的降级标记 | 不能据此定位每一次可选改写或重排故障 |
| `trace` 中有 `rerank` | 重排阶段接受了合法索引 | 无法据此证明相关性已经改善 |

对这次例子，`sources` 有两项，demo 的账单回复选中了《退款政策》。要判断回答质量，还应核对它有没有保留“审核通过后”这个条件。

<a id="failure"></a>

## 8. 故障路径与熔断器

### 8.1 区分没搜到、搜不了、没有搜索

这是排查 `knowledge_used=false` 的第一步。

| 场景 | 检索层结果 | 聊天路径 | 建议先查 |
|---|---|---|---|
| 问候、转人工、工单查询等跳过检索 | 没调用工具 | 没有两种检索标记 | `skip`、紧急度、原话 |
| 查询成功但无证据 | `success=True, data=[]` | `knowledge_search`，这一步不触发降级 | 查询补全、词表、文档覆盖、操作过滤 |
| 个别子查询失败，仍有可用分支 | 可返回成功，列表也可能为空 | 仍可能是 `knowledge_search` | 工具统计与失败日志 |
| 全部分支不可用 | `success=False, data=[]` | `knowledge_unavailable`，本轮标记降级 | 参数、Chroma、超时、熔断状态 |
| 模型改写或重排出错 | 回到原查询或原顺序 | 仍可能正常返回 | 改写和重排的告警日志 |

**向量返回空列表和向量查询抛异常有什么区别？** 第 4 节的补取流程依赖 `query` 正常返回，且后续还能从 Chroma 读取正文。本次用测试替身让 `_collection.query` 抛出异常，分别调用 `/search` 和 `/chat`，观察到 2 次向量调用、0 次 FTS5 调用。前者返回 503，后者在 demo 下返回 200 并标记降级。不能把“混合召回”讲成“Chroma 宕机后能完全切到 SQLite”。

### 8.2 熔断器怎样防止连续失败

[`CircuitBreaker`](../mcp/tool_manager.py#L73) 挂在每个 `Tool` 上，默认连续失败 5 次打开，冷却时间 60 秒。未命中缓存、准备实际调用工具时，`_execute` 才检查 `allow()`。

~~~text
CLOSED    允许执行。成功清零，连续失败达到阈值后进入 OPEN。
OPEN      暂时拒绝实际调用，增加 circuit_rejections。
          冷却时间满足后，由下一次请求进入 HALF_OPEN。
HALF_OPEN 放行一个探测请求，其他未命中缓存的调用暂时拒绝。
          探测成功回 CLOSED，失败或探测被取消则回 OPEN。
~~~

这里没有单独的定时器每隔一分钟探测。只要没有新调用，就没有恢复探测。有效缓存命中也可以直接返回，不会被当作一次探测。

[`_execute`](../mcp/tool_manager.py#L255) 还记录 `tool.breaker.generation`，避免一个早先启动、较迟成功的请求直接重置后来已经打开的熔断器。这个编号与第 3 节工具管理器的缓存版本 `self._generation` 各自独立。

### 8.3 为什么 fallback 不能进入知识证据

[`_fallback_result`](../mcp/tool_manager.py#L295) 允许其他工具定义备用处理函数。备用处理成功时，普通 `call` 可能返回 `success=True`，同时保留 `error`。如果把“请稍后再试”当作知识片段送进模型，就混淆了系统状态与政策事实。

所以 `search_with_rewrite` 会跳过带 `error` 的分支，也过滤带 `fallback` 标记的单项。内置 `knowledge_search` 本身没有配置备用函数。可对照 [降级内容不能作为证据的测试](../tests/test_resilience.py#L58)。

### 8.4 监控时如何理解调用次数

在 [`/monitor`](../api/main.py#L257) 的 `tool_stats.knowledge_search` 中查看 [`get_stats()`](../mcp/tool_manager.py#L636)。

- `total` 统计进入执行并记录成功或失败的处理函数调用。缓存命中、参数错误和熔断拒绝不计入这个数字。
- `cache_hits` 单独计数，`circuit_rejections` 记录熔断拒绝。`consecutive_fails` 与 `circuit_state` 用于定位连续故障。
- `avg_latency_ms` 主要覆盖实际处理函数执行耗时，不能当作 `/chat` 的端到端延迟。一次聊天可能产生多个子查询，也可能跳过检索。
- 判断缓存是否命中应看 `call` 返回值或计数变化。外层 `search_with_rewrite` 会重新构造 `ToolResult`，没有逐个向上传递子查询的 `cached` 标志。

<a id="evaluation"></a>

## 9. 怎样证明优化有效

本节 9.2 到 9.4 保留原版 `rrf` 的历史实验，便于理解为什么需要配对对照。当前实现、公开数据集和 `/chat` 引用指标见[混合检索改造与评测](RAG_HYBRID_OPTIMIZATION.md)。运行 `python -m evaluation.hybrid_benchmark` 可在同一批向量候选上计算五种方案。

### 9.1 先确认评测测的是哪一层

从项目根目录在 PowerShell 执行以下命令。三条命令都使用 [临时 Chroma 集合](../evaluation/retrieval.py#L113) 和本地嵌入，不读取正在演示的知识库。运行后会打印汇总及未排到第一位的明细。

~~~powershell
.\.venv-win\Scripts\python.exe -X utf8 -m evaluation.retrieval
.\.venv-win\Scripts\python.exe -X utf8 -m evaluation.retrieval --challenge
.\.venv-win\Scripts\python.exe -X utf8 -m evaluation.retrieval --benchmark
~~~

[`evaluate`](../evaluation/retrieval.py#L68) 直接调用 `kb.search(question, top_k=3)`，对照期望的文档标题。它跳过聊天历史、工具缓存、模型改写、模型重排和最终回答。因此这些成绩只描述这个检索器在指定样例上的排序表现。即使同标题下存在不同版本的片段，这套评测也不会判断命中的块是否包含正确条款。

[版本化数据集](../evaluation/datasets/retrieval_regression.json) 由 [生成脚本](../scripts/generate_eval_dataset.py#L120) 组合而成。六类主题各有 10 个基础问法，搭配 5 种前缀生成 300 条有答案样例。另有 8 个库外基础问法搭配相同前缀，生成 40 条库外样例。它们是合成回归数据，相关模板之间存在重复的语言结构。

### 9.2 用一次真实运行手算三个指标

每个有答案问题只标了一个期望标题。项目中的 Recall@3 表示前 3 个片段中出现该标题的样例占比。某次独立运行中，300 条有答案样例的正确标题排位如下。

| 排位 | 第 1 位 | 第 2 位 | 第 3 位 | 前 3 未出现 |
|---|---:|---:|---:|---:|
| 样例数 | 276 | 12 | 7 | 5 |

| 指标 | 手算方法 | 结果 |
|---|---|---:|
| Hit@1 | 276 / 300 | 0.9200 |
| Recall@3 | (276 + 12 + 7) / 300 | 0.9833 |
| MRR@3 | (276 + 12/2 + 7/3 + 5×0) / 300 | 0.9478 |
| 库外空结果数 | 40 个库外样例中返回空列表的数量 | 40/40 |

未命中的题仍在 MRR 的分母里。库外题单独统计。`misses_or_rank_below_first` 也包含排第二、第三的样例，这些样例不能全算作召回失败。

### 9.3 重复运行为什么有小幅波动

本次使用 Windows Python 3.11 和 demo 索引复跑。下表最后一行汇总 5 次独立进程复测，给出了观察范围。

| 数据集 | 有答案 / 库外 | Hit@1 | Recall@3 | MRR@3 | 库外返回空 |
|---|---:|---:|---:|---:|---:|
| 标准集 | 19 / 4 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 困难集 | 10 / 4 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 合成回归集 | 300 / 40 | 0.9167–0.9233 | 0.9833 | 0.9461–0.9494 | 40/40 |

观察到的一个原因是向量等距候选的返回次序有变化。例如“想了解一下登录一直报401怎么办”中，多个候选距离同为 1.0，不同进程里《账户安全》的向量名次会改变，而 FTS5 名次相同。加权 RRF 使用向量名次，因此可能改变最后的排序。最后一步按 ID 处理同分，只能处理融合得分相同的情况。

**怎样定位一条失败样例？** “请问程序报错需要提供哪些信息”期望《技术故障排查》。这次观察中它进了向量候选，但 FTS5 返回的是《订单查询》和《退款政策》，《技术故障排查》没有通过词语依据检查。原文也没有清楚列出“报错时应提交的信息”。应先复核文档覆盖和标注，再评估是否补充表达词表。仅增加重排模型无法取回已经被过滤的块。

### 9.4 固定候选，只改变标题奖励

实验 F 用同一批候选回放两套排序。内置库只有 6 个块，所以这里让 `kb.search` 最多返回 6 个，保留所有通过过滤的候选。取 3 或取 6 时，两路初选深度在这个小库里都等于 6。随后只在对照组扣除命中的 `0.15`，以相同规则重排并评测前 3。

| 本轮同批候选 | 首位命中 | 前 3 命中 | MRR@3 | 库外返回空 |
|---|---:|---:|---:|---:|
| 去掉标题奖励 | 271/300 | 295/300 | 0.9394 | 40/40 |
| 保留当前奖励 | 276/300 | 295/300 | 0.9478 | 40/40 |

本次首位增加 5 条，即约 **1.67 个百分点**。进一步比较样例，这 5 条都是“订单异常需要提供什么”配上不同前缀。《订单查询》原来已在前 3，标题加分使它排到第一，所以 Recall@3 没变。这是一次同候选排序对照，不能当作历史版本对比或真实用户满意度提升。更大的知识库还要额外验证泛化、不同标题质量以及候选深度变化。

**如果继续改进**，先把同一基础句的不同前缀放在同一数据分组中，另外准备未参与调参的真实脱敏问法。对“注销账户、海外配送、转赠会员权益”这类近领域负例单列误召回率，再分别比较标题权重、操作过滤和重排。一次只改一个因素，保留问题级的前后排名。

<a id="labs"></a>

## 10. 七个能复制运行的离线实验

[A 退款追问](#lab-a) · [B 切块与重建](#lab-b) · [C 缓存](#lab-c) · [D 熔断](#lab-d) · [E 重排](#lab-e) · [F 标题加分](#lab-f) · [G 接口故障](#lab-g)

在项目根目录使用 PowerShell 和现有的 `.venv-win`。每个代码块独立启动一个 Python 进程。实验 A、B、F、G 使用临时 Chroma 集合，C、D、E 使用模拟工具或模拟模型。无需启动 Docker、Redis 或外部模型。实验 G 借用仓库的 HTTP 测试夹具，需要已安装开发依赖。

先跑 A 和 G，可以看到整条链路。想验证数据库设计时跑 B，学并发和稳定性时跑 C、D，重排和评测用 E、F。带下划线的属性仅在这里用于观察中间状态与模拟故障。

<a id="lab-a"></a>

### 实验 A · 追问为什么检索到《退款政策》

<details>
<summary>展开 PowerShell 代码与实际输出</summary>

直接调用项目中的 `Pipeline`，手工提供上一条历史，跳过 HTTP 层。最后再次读取两份排名，逐项对照第 5 节的公式。

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
from agents.agent_orchestrator import AgentOrchestrator, Request
from api.service import Pipeline, knowledge_tool
from core.lexicon import lexical_terms, query_terms
from mcp.tool_manager import MCPToolManager
import chromadb
from mcp.knowledge_base import KnowledgeBase

client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
kb = KnowledgeBase(client=client, local=True)

async def main():
    tools = MCPToolManager(api_key="")
    tools.register(knowledge_tool(kb))
    pipeline = Pipeline(AgentOrchestrator(api_key=""), tools)
    msg = "那多久能到账？"
    query = "申请退款 " + msg
    print("原句", kb.search(msg, 5))
    req = Request(msg, "student", "lesson3",
                  history=[{"role": "user", "content": "申请退款"}])
    answer = await pipeline.run(req)
    print("意图和执行路径", req.intent.value, req.trace, answer.agents)
    print("来源", [(d["title"], d["score"]) for d in req.knowledge])
    print("回复包含到账时效", "5-7" in answer.response)
    dense = kb._collection.query(query_texts=[query], n_results=min(kb.doc_count, 15))
    fts = kb._keywords.search(query_terms(query), min(kb.doc_count, 15))
    for d in req.knowledge:
        key = d["id"]
        ranks = [ids.index(key) + 1 if key in ids else None for ids in (dense["ids"][0], list(fts))]
        print(d["title"], ranks, sorted(lexical_terms(query) & lexical_terms(d["title"])))
    print("注销账户", kb.search("怎么注销账户", 3))

try:
    asyncio.run(main())
finally:
    kb.close()
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

本次输出如下。方括号中的两个数字依次是向量名次和关键词名次。

~~~text
原句 []
意图和执行路径 billing ['intent', 'knowledge_search'] ['billing']
来源 [('退款政策', 1.15), ('订单查询', 0.167455)]
回复包含到账时效 True
退款政策 [1, 1] ['退款']
订单查询 [2, 2] []
注销账户 []
~~~

现在把 `history` 改成空列表，再观察 `req.intent`、`req.knowledge` 和 `answer.response`。脚本里的 `query` 变量用于事后查看两路排名，若改变历史，也要把它改成对应的实际检索词。

</details>

<a id="lab-b"></a>

### 实验 B · 切块、重复导入、向量漏召回与重建

<details>
<summary>展开 PowerShell 代码与实际输出</summary>

用 `patch.object` 让向量查询正常返回空候选。FTS5 仍然应该独立命中标题，并从集合读回正文。重建阶段复用同一个 Chroma 客户端，只重建知识库对象。

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
from unittest.mock import patch
import chromadb
from mcp.knowledge_base import KnowledgeBase

client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
kb = KnowledgeBase(client=client, local=True)
doc = {"title": "高原雪豹", "content": "只在指定范围内提供服务"}
empty = {"ids": [[]], "documents": [[]], "metadatas": [[]]}
try:
    print("切块", [len(x) for x in kb._chunk_text("甲" * 1200)])
    print("两次写入", kb.add_documents([doc, doc]), kb.add_documents([doc]))
    with patch.object(kb._collection, "query", return_value=empty):
        print("向量候选为空", kb.search("雪豹", 1)[0]["title"])
    again = KnowledgeBase(client=client, local=True)
    try:
        with patch.object(again._collection, "query", return_value=empty):
            print("重建关键词索引", again.search("雪豹", 1)[0]["title"])
    finally:
        again.close()
finally:
    kb.close()
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

~~~text
切块 [500, 500, 200]
两次写入 1 0
向量候选为空 高原雪豹
重建关键词索引 高原雪豹
~~~

第一批有两个相同输入，只新增一个块。第二次导入同一文档，新增数为 0。这里没有重启操作系统或 Chroma 服务。

</details>

<a id="lab-c"></a>

### 实验 C · 十个并发请求，实际执行几次

<details>
<summary>展开 PowerShell 代码与实际输出</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
from mcp.tool_manager import MCPToolManager, Tool

async def main():
    manager = MCPToolManager("")
    tool_calls = 0

    async def search(params, context):
        nonlocal tool_calls
        tool_calls += 1
        await asyncio.sleep(0)
        return [{"content": "第%d次执行" % tool_calls}]

    manager.register(Tool("kb", "演示", search, {}, cache_ttl=300))
    args = {"query": "申请退款", "top_k": 5}
    batch = await asyncio.gather(*(manager.call("kb", args) for _ in range(10)))
    print("执行与命中", tool_calls, sum(r.cached for r in batch))
    batch[0].data.clear()
    print("副本隔离", (await manager.call("kb", args)).data)
    await manager.call("kb", args, context={"user": "demo"})
    print("带上下文后", tool_calls)
    manager.invalidate()
    fresh = await manager.call("kb", args)
    print("失效后", tool_calls, fresh.cached)

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

~~~text
执行与命中 1 9
副本隔离 [{'content': '第1次执行'}]
带上下文后 2
失效后 3 False
~~~

十个调用中，首次执行成功，另外九个复用缓存。清空第一个结果的列表没有破坏下一次读取。带上下文的调用会绕开缓存，执行 `invalidate()` 后也会重新查询。这是调用次数验证，不能把它直接换算成生产吞吐量提升倍数。

</details>

<a id="lab-d"></a>

### 实验 D · 超时、熔断拒绝与半开探测

<details>
<summary>展开 PowerShell 代码与实际输出</summary>

本实验将失败阈值临时设为 1，超时设为 0.02 秒。观察到拒绝后，把冷却时间改为 0 以便立即探测。只修改实验对象。

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
from mcp.tool_manager import CircuitBreaker, MCPToolManager, Tool

async def main():
    mgr = MCPToolManager("")
    async def slow(params, context):
        await asyncio.sleep(1)

    tool = Tool("kb", "演示", slow, {}, timeout_s=0.02)
    tool.breaker = CircuitBreaker(failure_threshold=1, recovery_s=60)
    mgr.register(tool)
    first = await mgr.call("kb", {})
    print(first.error, tool.breaker.state.value)
    blocked = await mgr.call("kb", {})
    print(blocked.error, tool.stats.total, tool.stats.circuit_rejections)

    async def healthy(params, context):
        print("探测中", tool.breaker.state.value)
        return []

    tool.breaker.recovery_s = 0
    tool.handler = healthy
    result = await mgr.search_with_rewrite("kb", "怎么注销账户")
    print("恢复后", tool.breaker.state.value, result.success, result.data)

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

除预期的超时与熔断警告外，输出如下。

~~~text
执行超时 open
工具熔断中 1 1
探测中 half_open
恢复后 closed True []
~~~

第二次调用直接被拒绝，所以后端执行次数仍为 1。恢复探测成功返回空列表，表示工具可用但没有文档。

</details>

<a id="lab-e"></a>

### 实验 E · 改写去重、跨分支合并与异常索引

<details>
<summary>展开 PowerShell 代码与实际输出</summary>

模型的两次响应分别对应改写和重排。两次都用本地模拟结果，可以准确控制错误输入。

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from mcp.tool_manager import MCPToolManager, Tool

async def main():
    responses = ['["退款流程","退费","退费","",1]', '[true,1,1,-1,300]']
    create = AsyncMock(side_effect=[SimpleNamespace(content=[v]) for v in responses])
    mgr = MCPToolManager("", client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    seen = []

    async def search(params, context):
        q = params["query"]
        seen.append((q, params["top_k"]))
        return [
            {"id": "A", "content": "审核", "score": 0.8 if q == "退费" else 0.1},
            {"id": "B", "content": "时效", "score": 0.7},
            {"id": "C", "content": "流程", "score": 0.3},
        ]

    mgr.register(Tool("kb", "演示", search, {}))
    result = await mgr.search_with_rewrite("kb", "退款流程", top_k=2)
    print("子查询", sorted(seen))
    print("结果", [(v["id"], v["score"]) for v in result.data])
    print("重排标记与模型调用数", result.reranked, create.await_count)

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

~~~text
子查询 [('退款流程', 5), ('退费', 5)]
结果 [('B', 0.7), ('A', 0.8)]
重排标记与模型调用数 True 2
~~~

A 在两条分支上的分数分别是 0.1 和 0.8，去重保留 0.8。之后重排模型把索引 1 对应的 B 放在前面。这里没有让模型重新定义原始得分。

</details>

<a id="lab-f"></a>

### 实验 F · 同一批候选，去掉标题加分再评测

<details>
<summary>展开 PowerShell 代码与本次对照输出</summary>

这段代码只在实验进程中回放排序。`assert` 明确限制为内置六个块，以保证两组都能看到所有通过过滤的候选。

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
from core.lexicon import lexical_terms
from evaluation.retrieval import evaluate, load_dataset
import chromadb
from mcp.knowledge_base import KnowledgeBase

client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
kb = KnowledgeBase(client=client, local=True)

class Replay:
    def __init__(self, rows, bonus):
        self.rows, self.bonus = rows, bonus

    def search(self, query, top_k):
        tokens = lexical_terms(query)
        def order(d):
            hit = bool(tokens & lexical_terms(d["title"]))
            score = d["score"] - (0.15 if hit and not self.bonus else 0)
            return -round(score, 6), d["id"]
        return sorted(self.rows[query], key=order)[:top_k]

try:
    assert kb.doc_count == 6
    cases = load_dataset()
    rows = {q: kb.search(q, top_k=6) for q, _ in cases}
    for bonus in (False, True):
        result = evaluate(Replay(rows, bonus), cases)
        print("标题加分", bonus, *(result[key] for key in
              ("hit@1", "recall@3", "mrr@3", "empty_on_out_of_scope")))
finally:
    kb.close()
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

本次对照按 Hit@1、Recall@3、MRR@3、库外空结果数打印。

~~~text
标题加分 False 0.9033 0.9833 0.9394 40
标题加分 True 0.92 0.9833 0.9478 40
~~~

复跑时若等距候选顺序不同，数字可能轻微变化。应该比较同一次运行里两行的差异。该对照只能衡量当前小知识库的标题奖励，不能说明“混合检索相对纯向量提升了多少”。

</details>

<a id="lab-g"></a>

### 实验 G · 在 HTTP 层区分空结果、故障和恢复

<details>
<summary>展开 PowerShell 代码与实际输出</summary>

用 [测试夹具](../tests/conftest.py#L17) 启动隔离应用，工单放在临时目录。故障注入只替换当前测试对象的向量查询方法。先调用 `invalidate()`，以免缓存命中掩盖模拟故障。

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import chromadb
from core.settings import Settings

sys.path.insert(0, str(Path("tests").resolve()))
from conftest import session

async def main():
    client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    with tempfile.TemporaryDirectory(prefix="lesson3-") as tmp:
        with patch("mcp.knowledge_base.connect_chroma", return_value=client):
            async with session(Settings(data_dir=Path(tmp))) as (http, rt):
                async def pair(q, conv):
                    s = await http.post("/search", params={"query": q, "top_k": 3})
                    c = await http.post("/chat", json={"message": q, "conv_id": conv})
                    data = c.json()
                    n = len(s.json()["results"]) if s.status_code == 200 else "-"
                    print(q, s.status_code, n, c.status_code,
                          data["knowledge_used"], data["degraded"], data["trace"][-1])

                await pair("申请退款", "a")
                await pair("那多久能到账？", "a")
                await pair("怎么注销账户", "b")
                rt.tools.invalidate()
                with patch.object(rt.kb._collection, "query", side_effect=RuntimeError("demo")):
                    await pair("申请退款", "c")
                await pair("申请退款", "d")

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

除两条预期的工具失败警告外，依次打印用户问题、`/search` 状态码、检索数量、`/chat` 状态码、`knowledge_used`、`degraded` 和最后一个跟踪标记。

~~~text
申请退款 200 2 200 True False knowledge_search
那多久能到账？ 200 0 200 True False knowledge_search
怎么注销账户 200 0 200 False False knowledge_search
申请退款 503 - 200 False True knowledge_unavailable
申请退款 200 2 200 True False knowledge_search
~~~

第二行的差异来自历史补全。第四行模拟工具故障。两次失败没有达到默认连续 5 次的熔断阈值，所以解除模拟后下一次请求就可以重新执行。

</details>

<a id="practice"></a>

## 11. 用断点、测试和面试题检查掌握程度

### 11.1 在 IDE 里跟一次调用

调试 [`test_end_to_end_retrieval_and_metrics`](../tests/test_api_models.py#L102)。测试依次发送问候、申请退款和追问。第一处断点设条件 `req.message == "那多久能到账？"`，后面进入工具层时看带有“到账”的查询。

| 文件与位置 | 重点观察 | 看到什么才算理解 |
|---|---|---|
| [api/service.py 第 122 行](../api/service.py#L122) | `req.message`、`previous`、`query` | 原句保留，检索词补全 |
| [mcp/tool_manager.py 第 429 行](../mcp/tool_manager.py#L429) | `sub_queries`、`top_k`、`recall_k` | demo 一条分支，最终取 3，每路取 5 |
| [mcp/tool_manager.py 第 242 行](../mcp/tool_manager.py#L242) | `params`、`context`、`version` | 哪个查询可缓存，导入后为什么旧值写不回 |
| [候选深度](../mcp/knowledge_base.py#L236) | `token_sets`、`operations`、`count`、`depth` | 六个块限制了候选深度 |
| [补取遗漏](../mcp/knowledge_base.py#L258) | `dense`、`lexical`、`missing` | 向量和关键词各提供哪些候选 |
| [融合打分](../mcp/knowledge_base.py#L132) | `scores`、`title_hits`、`value` | 单步算出两路贡献和标题奖励 |
| [mcp/tool_manager.py 第 438 行](../mcp/tool_manager.py#L438) | `candidates`、`top_k`、`self._client` | 判断本次会不会真的调用重排模型 |
| [agents/agent_orchestrator.py 第 204 行](../agents/agent_orchestrator.py#L204) | `docs`、`req.knowledge` | 观察账单 Agent 如何选中退款条款 |
| [api/service.py 第 315 行](../api/service.py#L315) | `req.knowledge`、`req.trace` | 为什么返回两条来源，回答只引用其中一篇 |

如果断点没有进 `KnowledgeBase.search`，先检查 `skip` 和 `call` 是否命中缓存。`search` 在工作线程执行，调试时也要允许进入线程。需要仔细看融合逻辑时，直接在实验 A 的同步 `kb.search` 上断点可以避开聊天超时。

### 11.2 本讲的 17 项专项测试

~~~powershell
$tests = @(
  'tests/test_retrieval.py'
  'tests/test_tool_manager.py'
  'tests/test_skill_and_knowledge.py::test_knowledge_chunk_splits_long_single_sentence'
  'tests/test_resilience.py::test_rewrite_dedup_and_partial_rerank'
  'tests/test_resilience.py::test_fallback_is_never_evidence'
  'tests/test_resilience.py::test_invalid_input_does_not_trip_and_half_open_cancellation'
  'tests/test_resilience.py::test_cache_excludes_context_and_invalidates_inflight'
  'tests/test_api_models.py::test_end_to_end_retrieval_and_metrics'
  'tests/test_api_models.py::test_ingestion_cache_idempotency_and_upload'
  'tests/test_provider.py::test_live_pipeline_includes_skill_history_and_rag'
  'tests/test_provider.py::test_rewrites_cannot_discard_operation_requested_by_user'
)
.\.venv-win\Scripts\python.exe -m pytest -q --tb=short -W default @tests
~~~

| 问题 | 先看哪几个断言 |
|---|---|
| 超长单句、重复导入、写入后是否能查到 | [切块边界](../tests/test_skill_and_knowledge.py#L21)、[上传与缓存失效](../tests/test_api_models.py#L132) |
| 向量遗漏标题时能否召回 | [标题独立命中与重建](../tests/test_retrieval.py#L13) |
| 无结果是否计入分母，数据集构成是否正常 | [排名与未命中](../tests/test_retrieval.py#L34)、[样例分布](../tests/test_retrieval.py#L44) |
| 同键合并、等待者取消、旧查询迟到 | [并发合并](../tests/test_tool_manager.py#L64)、[缓存失效竞态](../tests/test_tool_manager.py#L92) |
| 模型输出重复索引，降级文案会不会污染证据 | [重排与去重](../tests/test_resilience.py#L35)、[备用结果过滤](../tests/test_resilience.py#L58) |
| 半开时只允许一个请求，探测取消能否恢复 | [单探测](../tests/test_tool_manager.py#L53)、[探测取消](../tests/test_resilience.py#L73) |
| 模型改写能否绕过原操作要求 | [原始意图约束](../tests/test_provider.py#L315) |
| 退款追问和知识是否进入生成阶段 | [demo 请求](../tests/test_api_models.py#L102)、[模拟模型请求](../tests/test_provider.py#L193) |

专项测试验证具体行为。第 9 节的 340 条评测需要另外运行，数据集规模断言本身不会检查全部 340 条的排序。模拟模型使用确定性返回，不证明真实供应商的回答质量。

### 11.3 面试时能在一分钟内说清的版本

> 这个客服系统先识别意图，把“那多久能到账”这类短追问补上前一轮的退款主题。知识库按片段写入 Chroma，同时维护 SQLite FTS5。检索时向量和关键词各给一份候选，再补回只在标题里命中的资料。我们先检查操作约束和词语依据，再融合归一化后的两路分数，合并多个查询后按需重排。工具管理器统一处理参数、缓存、同键并发、超时和熔断。我们用 300 条有答案和 40 条库外合成样例做回归，新旧方案的前 3 名分别命中了 300 条和 295 条有答案问题。这个指标测到的是文档标题的召回，最终回答是否正确还要检查具体条款。

介绍个人贡献时，请结合自己实际承担的工作。面试官追问效果时，可以演示实验 F，主动说明同一模板的五种前缀对数字的影响。

### 11.4 闭卷自测

<details>
<summary>1. 为什么没有“退款”两个字的追问还能命中退款政策？</summary>

`Pipeline` 用 `follow_up_context` 取上一条用户消息，构造“申请退款 那多久能到账？”。意图分类的上文继承和检索词补全是两个调用点，排查时两个都要看。

</details>

<details>
<summary>2. 只有 FTS5 排第一、标题也命中的片段能得到多少分？</summary>

`0.65/11 + 0.15 ≈ 0.209091`。该片段还需通过操作和词语依据过滤，并从 Chroma 成功取回正文。若后续重排改变顺序，得分保持不变。

</details>

<details>
<summary>3. 为什么给所有子查询加缓存，仍有模型费用？</summary>

缓存位于 `call` 内部。模型改写发生在调用前，模型重排发生在合并后，回答生成位于另一个模块。这些调用不会被该缓存直接消除。

</details>

<details>
<summary>4. 检索超时 5 秒，为什么整条请求可能超过 5 秒？</summary>

5 秒限制一次工具 handler 的等待时间。之前还有历史读取、意图识别、改写和等锁，之后还有合并、重排、生成和记忆写入。聊天服务另有整轮超时。线程中的同步任务也未必能被立即停止。

</details>

<details>
<summary>5. 旧政策已经修订，为什么可能仍然搜到旧内容？</summary>

缓存失效解决旧结果复用。片段 ID 包含正文，改写会产生新块，原有块仍可能保留。要解决版本冲突，需要文档级标识、生效时间或显式替换，并同步各实例的索引与缓存。

</details>

<details>
<summary>6. 如何证明是召回不足，还是重排出了问题？</summary>

记录期望片段在两路原始候选、过滤后候选、合并候选和重排后 Top-K 的位置。原始候选里没有就先查入库、分块和查询词，有候选但未入合并列表就看过滤和去重，重排前正确而重排后消失再查模型索引。已有正确资料但回答错误，则回到生成与引用核对。

</details>

## 扩展实验 · 第一篇提到的人在哪里出生

给同一套混合检索换一个公开语料库。第一篇介绍一部电影，写了导演的名字。问题问导演出生地。第二篇人物简介写了出生地，但问题里没有导演姓名。两路召回即使都把电影介绍排在第一位，也不一定排得到人物简介。

1. 在 [KnowledgeBase.candidate_sets](../mcp/knowledge_base.py) 找到向量与 FTS5 的候选。原查询和融合权重保持不变。
2. 在 [RelatedSources._anchors](../mcp/related_sources.py) 看它如何从问题选主语。在 `_neighbors` 中，沿电影简介中提到的人名或者作者提供的实体分组查找第二篇。原文名称和命题分组可以分别关闭。
3. 在 `select` 中看五个片段的位置怎样分配，再对照 [outcomes](../scripts/evaluate_sirerag.py) 的 `all5` 和 `sentences`。前者只核对标题，后者逐句核对，跨块的句子必须把所需连续块全部拿到。
4. 执行 `python -m scripts.verify_sirerag --case 98d94a62a849a0d3839f`。输出里的位置是从 0 开始的文章序号和块序号。这里第一条就找对了人，最后漏掉父亲的文章，原检索反倒找齐了。思考同名人物、普通名词和电影标题可能怎样争抢五个位置。

[评测报告](RELATED_RETRIEVAL.md)对比六组检索结果，并使用真实 API 单独检验阅读效果。这个扩展需要明确指定一份固定公共语料。日常退款问答仍在本讲原流程中执行。

**接着读 [第四讲 · Redis、多层记忆与上下文管理](LEARNING_04_REDIS_MEMORY_CONTEXT.md)**　回到 [`ChatService._turn` 第 252 行](../api/service.py#L252)，沿 [`MemoryManager.get_context`](../memory/conversation_memory.py#L518) 找出“申请退款”这条历史消息从哪里读出，再跟踪 [`add_turn`](../memory/conversation_memory.py#L239) 怎样把本轮问答写回工作记忆。
