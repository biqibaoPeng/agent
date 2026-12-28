# EchoMind 第二讲 · 跟着一句追问读懂 IntentRecognizer

[上一讲 · 启动与请求链路](LEARNING_01_STARTUP_REQUEST_ORCHESTRATOR.md) · [打开意图识别源码](../core/intent_recognizer.py#L331) · [对照回归测试](../tests/test_intent_recognizer.py#L61) · [意图识别三组实测](INTENT_DYNAMIC_EVALUATION.md)

用户先说“申请退款”，接着问“那多久能到账？”。第二句没有“退款”两个字，为什么请求仍然进了 `BillingAgent`？如果接下来问“那配送要多久？”，系统又是在哪一行换了话题？

读完这讲，你应该能在调试器里指出三个不同的值，分别是用户原话 `req.message`、分类结果 `req.intent` 和发给知识库的 `query`。再往下一层，你还要能判断一个请求会不会创建工单，以及为什么。

当前服务的默认分类策略是 [`retrieval`](../core/settings.py#L43)。每轮普通请求先用示例检索给出邻居，再由一次模型调用同时做分类和实体提取。同一批邻居还可用于本地投票。下面先用 demo 观察追问和规则，随后再读 Live 路径。两条路径的模型调用次数不同。

## 1. 先看一次真实的 demo 会话

下面六条 `POST /chat` 使用同一会话、独立临时存储和内置知识库。通过进程内 HTTP 客户端调用应用，在 `search_with_rewrite` 入口记录实际入参。第六条使用第五条刚生成的工单号。表中 `—` 表示没有调用知识检索。

| 顺序 | 用户消息 | 检索入参 `query` | `intent` / `urgency` | `agents` | `trace` 最后一项 |
|---|---|---|---|---|---|
| 1 | 申请退款 | 申请退款 | billing / low | billing | knowledge_search |
| 2 | 那多久能到账？ | 申请退款 那多久能到账？ | billing / low | billing | knowledge_search |
| 3 | 那配送要多久？ | 那配送要多久？ | query / low | general | knowledge_search |
| 4 | 登录报错且重复扣款 | 登录报错且重复扣款 | technical / low | technical、billing | knowledge_search |
| 5 | 紧急，转人工 | — | escalation / critical | 空列表 | create_ticket |
| 6 | 查询转人工的紧急工单〈编号〉 | — | query / low | general | ticket_status |

前三次请求中，排第一的知识来源依次是《退款政策》《退款政策》《配送说明》。第四次只有一个主意图，实际有两个 Agent 成功回答。第五次的 `agent_type` 是 `escalation`，`agents` 为空，工单由后端登记。第六次返回工单状态，响应中的 `ticket_id` 为 `null`，因为这个字段用来交付本次升级取得的工单号。

**先想一想**　第二行和第三行都以“那”开头，都有“多久”。如果只写“追问继承上文”，第三行就会错误地继续查退款。下面沿着调用栈找出处理这个区别的代码。

## 2. 从第一讲的两个调用点进入

从 [`ChatService._turn`](../api/service.py#L244) 看起，再跳到 [`Pipeline.run`](../api/service.py#L63)。文件里 `Pipeline` 定义在前面，运行时先进入 `_turn`。

~~~text
ChatService._turn
  ├─ priority_intent(message)              决定是否需要读历史
  ├─ 普通请求调用 memory.get_context       准备 history 与 context
  ├─ 绑定 req.ticket_lookup               把当前用户固定在查询函数里
  └─ Pipeline.run
       ├─ recognize(message, history)       产生 IntentResult
       │    ├─ 缓存命中 → 直接返回
       │    ├─ 优先规则命中 → 跳过三路分类
       │    └─ 普通请求 → 规则与追问 → 可选模型 → 字符向量 → 合并
       ├─ 按条件补全 query 并检索
       ├─ AgentOrchestrator.run            决定谁回答、是否建议升级
       └─ 合并降级标志，检查用户拒绝转人工的表达
ChatService._turn
  └─ 按最终结果建单或复用活动工单，写入本轮对话
~~~

### 2.1 为什么会两次看到 priority_intent

[第一处](../api/service.py#L249) 在读取历史之前。这里的局部变量 `priority` 只决定能否跳过读取上下文等操作。

~~~python
priority = self.pipeline.orch.recognizer.priority_intent(req.message)
ctx = None
if priority is None:
    ctx = await self.memory.get_context(user, conv, query=req.message)
    self._attach_history(req, ctx)
~~~

[第二处](../core/intent_recognizer.py#L352) 在 `recognize` 内部，缓存未命中才执行。这里的 `priority` 决定本轮的正式分类结果。两处使用同一套本地规则，前一处没有把分类结果写进 `req.intent`，也没有调用大模型。这样独立运行识别器或评测器时也能得到同样的优先级判断。

[`_attach_history`](../api/service.py#L224) 先取最近 6 条消息作为候选。demo 沿用这 6 条。Live 用 [`scoped_history`](../core/privacy.py#L82) 判断是否需要承接上文，最多保留一条经过筛选的用户问题。识别器和追问辅助函数只读收到的 `history` 的最后 3 条，通常实际可见 0 条或 1 条。`context` 单独给回答阶段，分类入口只接收 `message` 和 `history`。

### 2.2 返回给谁，返回什么

[`IntentResult`](../core/intent_recognizer.py#L59) 是一次分类的结构化结果。[`Pipeline.run`](../api/service.py#L63) 把这些值写回第一讲的内部 `Request`。

~~~python
until = req.optional_retrieval_until if adaptive else None
recognition = await self.orch.recognizer.recognize(
    req.message, req.history, model_until=until
)
req.intent, req.urgency = recognition.intent, recognition.urgency
req.confidence = recognition.confidence
req.entities = recognition.entities
req.provider_failed = recognition.provider_failed
req.trace.append("intent")
if until is not None and recognition.budget_expired:
    req.trace.append("retrieval_budget_intent")
~~~

| 字段 | 在这条链路中怎么用 |
|---|---|
| `intent` | 10 个枚举值中选一个主意图。影响是否检索及默认 Agent。 |
| `urgency` | `low / medium / high / critical`。最高级会触发编排层的优先升级。 |
| `confidence` | 本次分类使用的分数。不同分支的来源不同，不能直接解释为正确概率。 |
| `entities` | 模型输出经筛选后的结构化信息。demo 和优先分支通常为空字典。 |
| `provider_failed` | 本次模型分类是否失败，随后并入 `degraded`。 |
| `budget_expired` | 可选模型步骤是否已耗尽共享时间。与请求达到总超时报 504 分开统计。 |
| `latency_ms`、`reasoning` | 分类阶段耗时和模型返回的简短说明。HTTP 的 `latency_ms` 由 `ChatService.answer` 单独计时，`reasoning` 不进入 `ChatResponse`。 |

[`AgentOrchestrator.run`](../agents/agent_orchestrator.py#L468) 只在 `req.intent is None` 时自行补做识别。正常的 `/chat` 路径已经由 `Pipeline` 填好意图，所以不会再次调用分类模型。

这里的 `until` 来自 [`Pipeline.run`](../api/service.py#L66)。它只在启用自适应检索且通过知识库检查时取到本轮的绝对截止时间。[`_timed_prediction`](../core/intent_recognizer.py#L431) 在超时后标记分类失败，继续用规则与示例投票，并且不会把临时故障写进分类缓存。用户明确转人工、紧急求助和工单查询仍优先走本地分支。

如果意图模型提前报错，且本轮本来就能用自适应检索，`retrieval_provider_fallback` 表示省去同一服务上的改写和重排。查库和最后一次回答仍会尝试。这个事件和 `retrieval_budget_intent` 区分了两种情况，前者是模型分类失败，后者是共享时间用完。

## 3. recognize 的第一步是查缓存

打开 [`recognize`](../core/intent_recognizer.py#L343)，再看 [`_cache_key`](../core/intent_recognizer.py#L935)。

~~~python
key = self._cache_key(message, history)
if key in self._cache:
    self._cache.move_to_end(key)
    self.cache_hits += 1
    return self._cache[key]
self.cache_misses += 1
~~~

缓存键来自清洗后的当前消息和最近三条历史的 `role`、`content`。这些字段序列化为确定的 JSON 后取 SHA-256 摘要。下面两个输入的当前消息相同，历史不同，因此不会互相复用识别结果。

| 最近一条用户消息 | 当前消息 | demo 主意图 |
|---|---|---|
| 申请退款 | 那还要等多久 | billing |
| 修改邮箱 | 那还要等多久 | account |

有三个容易答错的细节。

1. **缓存范围**　每个 `IntentRecognizer` 实例有自己的 `OrderedDict`，上限 1000 项。命中项移到尾部，写满时先淘汰最久未使用的一项。这里没有 TTL，也没有用 Redis。
2. **命中条件**　键里没有 `user_id` 和 `conv_id`。只要输入文本与所取历史一致，就可能复用。连续发两条一样的 HTTP 消息通常会改变历史，所以实验用固定历史直接调用识别器。
3. **命中效果**　命中直接返回已存的 `IntentResult`，连分类耗时也是上次计算的值。后续检索、Agent 执行与工单逻辑仍会按本轮执行。分类缓存无法承担工单去重。

## 4. 先判断工单与转人工的优先级

看 [`priority_intent`](../core/intent_recognizer.py#L315)。按表格自上而下判断，第一条命中的分支立即返回。

| 顺序 | 命中条件 | 返回结果 | 例子 |
|---|---|---|---|
| 1 | 包含“工单”，同时有完整编号，或含“查、进度、状态、进展、结单”之一 | `QUERY` | 查询转人工的紧急工单〈编号〉 |
| 2 | 规则识别为明确升级，或紧急度达到 `CRITICAL` | `ESCALATION` | 创建工单、紧急，转人工 |
| 3 | 仍包含“工单” | `QUERY` | 我的工单呢 |
| 4 | 都没有命中 | `None` | 申请退款、你好 |

优先规则命中后，分类分数直接取 `1.0`。优先查询强制使用 `LOW`，所以“查询转人工的紧急工单”虽然有“紧急”和“转人工”，仍会进入 [`_ticket_query`](../agents/agent_orchestrator.py#L544)。查不到合适的编号时会请用户补充，查询分支不创建新工单。

优先分类跳过意图模型和知识检索。[回执里的固定指令](../core/handoff.py#L6)直接用当前用户身份查库。Live 下带完整编号的自然语言查询仍可能通过 [`ticket_status` 工具](../agents/agent_orchestrator.py#L254)让模型组织回答。工具调用失败时，后端会尝试直接查状态。明确转人工则可以直接进入建单流程。两条路径最后都可以写本轮记忆。

### 4.1 三个看似相近的词，后果不同

[`_NEGATED`](../core/intent_recognizer.py#L152) 处理已列出的否定表达，[`_urgency`](../core/intent_recognizer.py#L922) 在匹配紧急词前也会去掉这些片段。

| 消息 | demo 意图与紧急度 | 决定性条件 |
|---|---|---|
| 不用转人工，想查退款进度 | `billing / low` | 去掉“不用转人工”后，保留“退款” |
| 马上帮我退款 | `billing / high` | “马上”匹配 high，单凭 high 不会强制升级 |
| 立刻帮我退款 | `escalation / critical` | “立刻”匹配 critical，优先升级 |
| 不紧急，如何修改密码 | `account / low` | “不紧急”被移除，密码命中账户规则 |
| 请转接人工 | `escalation / high` | 明确转接请求触发升级，即使等级没有到 critical |

优先级取决于代码中的词表和分支顺序。否定正则只覆盖已列出的表达，不能据此承诺能理解所有反问、双重否定或混合诉求。

## 5. 普通消息怎样识别出主意图

从 [`recognize`](../core/intent_recognizer.py#L360) 继续。源代码先处理规则和历史，再按条件等待模型，然后计算字符向量，最后融合。这里没有让三路并发竞争。第一讲里的 `asyncio.gather` 用于后续的多 Agent 并发回答，检索模块也会单独并发处理子查询。

### 5.1 规则先匹配哪个类别

[`_pattern_recognize`](../core/intent_recognizer.py#L651) 先将文本转成小写，剔除工单编号和已知的否定表达，再按字典插入顺序逐类检查。

~~~python
for category, keywords in patterns.items():
    if any(word in msg for word in keywords):
        return {"intent": category, "confidence": 0.85}
~~~

顺序是 `escalation → technical → billing → account → complaint → request → feedback → query`。都没命中才检查完整问候语，问候命中为 `0.95`，否则是 `other / 0.0`。

拿“登录报错且重复扣款”做一次单步调试。扫描到技术类时，“报错”命中，函数立即返回 `technical`。账单词仍保留在用户原话中。[`_collaboration_targets`](../agents/agent_orchestrator.py#L660) 后面还会检查原话，所以最终两个 Agent 都能参与。这里要分清 **一个主意图** 与 **多个参与回答的 Agent**。

### 5.2 追问用两次上文，作用各不相同

[`follow_up_context`](../core/intent_recognizer.py#L235) 的输入是当前消息和历史。它只在下面条件满足时返回一条历史用户消息。

1. 有历史，去掉两端空白后正文最多 18 个字符。
2. 以“那、它、多久、什么时候、怎么办”等规定表达开头。
3. 当前句没有“订单、工单、积分、会员”或 [SHIPPING_TOPIC](../core/shipping.py#L24) 中的物流主题词。地址变更后的发货状态、查件后的单号由独立的[物流上下文规则](../core/shipping.py#L152)处理。
4. 从最近三条历史消息倒序找到了 `role == "user"` 的记录。找不到就返回空字符串。

**第一次用于分类。** 只有当前规则结果为 `OTHER` 或 `QUERY`，且上一条用户消息的规则类别是 `BILLING`、`TECHNICAL`、`ACCOUNT` 之一时，才用上一句的规则结果替换 `pat`。这一步只改变规则这一票。

~~~python
previous = follow_up_context(message, history)
if previous and pat["intent"] in {IntentCategory.OTHER, IntentCategory.QUERY}:
    topic = self._pattern_recognize(previous)
    if topic["intent"] in {
        IntentCategory.BILLING,
        IntentCategory.TECHNICAL,
        IntentCategory.ACCOUNT,
    }:
        pat = topic
~~~

**第二次用于检索。** [`Pipeline.run`](../api/service.py#L100) 再调用一次辅助函数，优先为物流请求补入规则关键词。其余追问有上文时，把上一句的前 180 个字符拼到本轮检索词前。`req.message` 保持原样。

~~~python
query = req.message
previous = follow_up_context(query, req.history)
if req.intent not in {IntentCategory.TECHNICAL, IntentCategory.ACCOUNT}:
    req.shipping = shipping_guide(query, req.history)
if req.shipping:
    query = f"{query} {req.shipping.keyword}"[:4000]
    req.trace.append("shipping_guidance")
elif previous:
    query = (previous[:180] + " " + query).strip()
result = await self.tools.search_with_rewrite("knowledge_search", query, top_k=3)
~~~

把“那多久能到账？”放在断点上，逐行观察下面这组值。

| 停在哪一步 | 局部变量 | 为什么 |
|---|---|---|
| 本轮规则完成 | `pat = query / 0.85` | “多久”命中查询类 |
| 取上文 | `previous = "申请退款"` | 跳过最近的助手回复，找到用户原话 |
| 话题继承完成 | `pat = billing / 0.85` | 当前是 query，上一句是 billing |
| demo 分类完成 | `req.intent = BILLING` | 规则达到阈值，采用规则结果 |
| 即将检索 | `query = "申请退款 那多久能到账？"` | 检索器需要具体主题 |
| 交给编排器 | `req.message = "那多久能到账？"` | 保留用户原话供回答与记录 |

把第二句换成“那配送要多久？”，“配送”直接令辅助函数返回空字符串，两处都不补上文。

**边界案例**　假设上一句仍是“申请退款”，当前问“那密码怎么改”。本轮规则已命中 `account`，分类不会被覆盖。但“密码”没有列在话题排除表里，检索仍可能拼出“申请退款 那密码怎么改”。因此排查“分类对了但搜错了”时，要同时打印测试数据中的 `pat`、`previous`、`query`，分别验证两处条件。真实用户数据应避免原文写日志。

### 5.3 模型分类与实体提取共用一次请求

看 [`_llm_recognize`](../core/intent_recognizer.py#L478) 和 [`extract_text_content`](../core/llm_utils.py#L33)。默认的 `retrieval` 使用本轮挑出的相似示例，连同最后三条历史和当前问题一起交给模型。切换成 `static` 时才直接使用每个已配置类别的第一条模板。两条路径都要求返回 JSON。

~~~python
resp = await self.client.messages.create(
    model=self.model,
    max_tokens=256,
    temperature=0.1,
    messages=[{"role": "user", "content": prompt}],
)
~~~

代码提取文本块后尝试解析 JSON，并校验枚举和字段。下方示例对照 [模拟供应商测试](../tests/test_provider.py#L298)。

~~~json
{
  "intent": "billing",
  "confidence": 0.99,
  "entities": {"order_id": ["123"], "amount": "bad", "unknown": 42}
}
~~~

- `intent` 必须能转换成 `IntentCategory`。`confidence` 只接受范围在 0 到 1 的 JSON 数值。无效 JSON、非法类别或越界分数会让这次模型分类失败。
- 实体只保留 `order_id`、`product`、`date`、`amount`、`error_code` 中值为列表的字段。每个列表只检查前 8 个元素，取非空字符串，每个最多 128 个字符。
- 示例里的 `amount` 类型不符，`unknown` 不在允许字段中，最终保留 `{"order_id": ["123"]}`。这只能说明抽取到了一个编号，系统没有据此验证订单的真实状态。

这里的“一次调用”限于**意图分类和实体抽取**。同一条 live 对话还可能发生查询改写、重排和生成回答等模型调用。

用 `ECHOMIND_INTENT_STRATEGY` 切换策略。跟进 [`_classify_with_examples`](../core/intent_recognizer.py#L438)，先[检索相似示例](../core/intent_recognizer.py#L559)，再选出加入提示词的样本。`dynamic` 在存在歧义时才额外尝试[动态标签细化](../core/intent_recognizer.py#L570)。临时名称在投票前映射回稳定的业务标签。细化失败仍保留已选示例，临时故障结果不写缓存。无模型的 demo 跳过这些调用。可对照[意图实测](INTENT_LIVE_BENCHMARK.md)、[分类调用测试](../tests/test_provider.py#L139)和[动态策略对照](../tests/test_provider.py#L252)。

### 5.4 字符向量如何工作

[`_local_embedding`](../core/intent_recognizer.py#L904) 计算 256 维字符哈希向量，随后 [`_embedding_recognize`](../core/intent_recognizer.py#L613) 把它与本地模板做余弦相似度比较。这个步骤不访问 Chroma，也不需要远程向量接口。

以“申请退款”为例，先生成以下去重后的连续片段。

~~~text
1 个字符    申、请、退、款
2 个字符    申请、请退、退款
3 个字符    申请退、请退款
~~~

每个片段通过稳定哈希选一个向量下标并累加 `+1` 或 `-1`。这样相似的字面表达可能共享维度。对每个意图取最相似的一条模板，再在各类别间取最高分。模板向量按需构建，`_embedding_lock` 保护首次加载和后续缺失类别的补算。

两个实验特别适合面试时解释这个取舍。

- “申请退款”就是一条账单模板，向量相似度为 `1.0`。demo 返回的最终分数仍然是 `0.85`，因为先看达标的规则。
- “申请退”没有完整的“退款”关键词，本次本地实验中规则返回 `other`，向量分支仍找到了 `billing`。这能补充部分用词不完整的输入。对于字面完全不同的同义表达，效果需要额外评测。

## 6. 动手计算一次投票

打开 [`_vote_with_confidence`](../core/intent_recognizer.py#L830)。默认阈值 `0.5` 在 [构造函数](../core/intent_recognizer.py#L262) 设置。旧接口 `_vote` 只保留类别，主流程直接调用同时返回类别和分数的 `_vote_with_confidence`。

### 6.1 有效模型结果走按类别加权

~~~python
weights = [(llm, 0.7), (emb, 0.2), (pat, 0.1)]
scores: Dict[IntentCategory, float] = {}
for result, w in weights:
    cat = result.get("intent", IntentCategory.OTHER)
    conf = self._clamp_confidence(result.get("confidence", 0.0))
    scores[cat] = scores.get(cat, 0.0) + w * conf
~~~

同类分数累加，异类各自竞争。得分最高的类别达到阈值才采用。下面前两行用于手算，实验 B 会复现第一行。

| 模型 | 字符向量 | 规则 | 各类别得分 | 函数返回 |
|---|---|---|---|---|
| billing 0.90 | billing 1.00 | billing 0.85 | billing = 0.630 + 0.200 + 0.085 | billing，0.915 |
| query 0.60 | billing 1.00 | billing 0.85 | query = 0.420，billing = 0.285 | other，0.420 |
| query 0.90 | billing 1.00 | billing 0.85 | query = 0.630，billing = 0.285 | query，0.630 |

**为什么第二行两个本地信号一致仍然没选 billing？** 在这条分支里，两路本地信号的总权重上限是 `0.3`，单独无法达到 `0.5`。模型调用成功但把票给其他类别时，本地两路无法独自把 billing 推过线。此时低于阈值会返回 `OTHER`，同时保留最高分。模型分类失败则使用下一节的规则。

### 6.2 demo 和模型失败走顺序回退

~~~python
if llm.get("failed"):
    for candidate in (pat, emb):
        score = self._clamp_confidence(candidate.get("confidence", 0))
        if candidate.get("intent") != IntentCategory.OTHER and score >= self.threshold:
            return candidate["intent"], score
    return IntentCategory.OTHER, 0.0
~~~

在进入这段代码前，普通消息的向量结果已经算完。“先规则再向量”说的是选择顺序。下面几种状态可能返回同一个意图，监控含义却不一样。

| 状态 | 选择方式 | `provider_failed` | 是否允许写分类缓存 |
|---|---|---|---|
| 命中优先规则 | 直接指定类别，分数 1.0 | false | 是 |
| demo，无模型客户端 | 规则达标优先，其次看向量 | false | 是 |
| 模型返回合法结果 | 分类别加权并检查阈值 | false | 是 |
| 模型异常或返回非法结果 | 规则达标优先，其次看向量 | true | 否 |

[`Pipeline.run` 第 136 行](../api/service.py#L136) 用 `result.degraded |= retrieval_failed or req.provider_failed or req.shipping_degraded` 合并故障。即使模型失败时规则仍判断正确，本轮 HTTP 响应也会标明降级。demo 主动关闭模型本身不会触发这一标志。

## 7. 为什么分类不能直接决定创建工单

需要结合三处代码回答这个问题。

**第一处，识别器限制自动升级。** 普通分支加权或回退后，如果最终类别为 `ESCALATION`，代码会重新取本轮规则结论，见 [禁止隐式升级的分支](../core/intent_recognizer.py#L388)。

~~~python
if intent == IntentCategory.ESCALATION:
    intent, fused_confidence = pat["intent"], pat["confidence"]
~~~

“我要投诉！”恰好是升级类的一条相似度模板，向量最高分为 `1.0`。本地关键词“投诉”命中 `complaint`，demo 最终得到 `complaint / medium / 0.85`。如果用户说“我要投诉，转人工！”，则在前面的优先级判断就会命中升级。

**第二处，编排器产生升级建议。** [`AgentOrchestrator.run`](../agents/agent_orchestrator.py#L483) 会处理明确升级和紧急请求，也会检查回答建议、执行失败等情况。因此 `intent != escalation` 的请求仍可能产生 `escalated=True`。工单查询走独立的只读分支。

**第三处，业务层检查并执行。** [`Pipeline.run`](../api/service.py#L140) 对用户明确拒绝人工、且升级原因不属于 `urgent` 或 `requested` 的情况撤销自动升级。最后由 [`ChatService._turn`](../api/service.py#L274) 调用 [`TicketStore.register`](../tools/tickets.py#L75)。数据库可以返回已有的活动工单号。`trace` 中的 `create_ticket` 表示调用了建单逻辑，并不保证新插入一行，更不代表已有人工坐席接听。

**跟一次网关中断。** 如果启用了自适应检索，且没有绑定订单工作流，全部回答尝试失败时，业务层会撤销由失败触发的自动建单。此时 `trace` 中出现 `answer_unavailable`，`degraded=true`，`ticket_id` 为空，候选文档也不会展示。请用户稍后重试，用户主动要求转人工后才能进入对应的快速通道。拒绝转人工时不会再次提示。紧急请求、部分协作成功、模型主动建议升级等分支另行处理。旧的 `full` 模式仍可在全部失败时自动建单。用 [503 对照测试](../tests/test_retrieval_deadline.py) 同时核对响应和 SQLite。

| 情况 | 应该去哪里确认 |
|---|---|
| 只想知道用户被分成哪类 | `IntentResult.intent` |
| 想知道为什么一个技术问题交给了两个 Agent | `_collaboration_targets` 和响应里的 `agents` |
| 想知道模型失败后有没有转人工 | HTTP 响应里的 `degraded`、`escalated`、`ticket_id` |
| 想确认工单是否存在、当前状态如何 | 工单查询结果和 SQLite 中的工单记录 |

## 8. 三个可以直接运行的离线实验

在项目根目录打开 PowerShell，使用项目已有的 `.venv-win`。每个代码块可以独立复制运行。实验不需要启动 Uvicorn、Redis 或 Chroma，也不用填写 API Key。`-X utf8` 和 `$OutputEncoding` 用于在 Windows 管道里正确传入中文。

### 实验 A · 一句话换上下文，缓存会命中吗

先猜一下，第二行会命中缓存，第三行换成“修改邮箱”后会发生什么？

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
from core.intent_recognizer import IntentRecognizer, follow_up_context

async def main():
    rec = IntentRecognizer(api_key="")
    cases = [
        ("申请退款", "那多久能到账？"),
        ("申请退款", "那多久能到账？"),
        ("修改邮箱", "那多久能到账？"),
        ("申请退款", "那配送要多久？"),
        ("转人工", "那还要等多久"),
        ("", "不用转人工，想查退款进度"),
        ("", "紧急，转人工"),
        ("", "查询转人工的紧急工单 " + "401" + "a" * 29),
    ]
    for prior, text in cases:
        history = [{"role": "user", "content": prior}] if prior else []
        before = rec.cache_stats["hits"]
        result = await rec.recognize(text, history)
        previous = follow_up_context(text, history)
        print(previous or "-", result.intent.value, result.urgency.name.lower(),
              round(result.confidence, 3), "hit" if rec.cache_stats["hits"] > before else "miss")
    print(rec.cache_stats)

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

本机结果各列依次是辅助函数选出的上文、最终意图、紧急度、分数和缓存状态。

~~~text
申请退款 billing low 0.85 miss
申请退款 billing low 0.85 hit
修改邮箱 account low 0.85 miss
- query low 0.85 miss
转人工 query low 0.85 miss
- billing low 0.85 miss
- escalation critical 1.0 miss
- query low 1.0 miss
{'size': 7, 'hits': 1, 'misses': 7, 'hit_rate': 0.125}
~~~

第三行刻意制造了“改邮箱后问到账”的不自然组合。它展示了一条规则的局限，短追问可能沿用已经不适用的话题。第五行同样找到了上文“转人工”，但它不属于允许继承的三个类别，因此仍为 `query`。第八行的工单号含 `401`，最终也没有送到技术 Agent。实验只执行识别器，不会实际查询或创建工单。

### 实验 B · 第一次模型返回坏数据，第二次恢复

用 `AsyncMock` 代替模型客户端的 `messages.create`。前两次模拟返回依次是非法字符串分数和合法的账单结果。第三次不配置新返回值，用调用计数验证是否直接复用缓存。

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from core.intent_recognizer import IntentRecognizer

async def main():
    bad = '{"intent":"query","confidence":"NaN"}'
    good = '{"intent":"billing","confidence":0.9,"entities":{"order_id":["123"],"extra":["x"]}}'
    create = AsyncMock(side_effect=[SimpleNamespace(content=[s]) for s in (bad, good)])
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    rec = IntentRecognizer(api_key="", client=client)
    for _ in range(3):
        result = await rec.recognize("申请退款")
        print(result.intent.value, round(result.confidence, 3), result.provider_failed,
              result.entities, rec.cache_stats["size"], create.await_count)
    print(rec.cache_stats)

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

可看到一条预期的 `LLM 识别失败 ValueError` 警告。随后各列是意图、分数、是否遇到模型故障、实体、缓存大小和模型累计调用次数。

~~~text
billing 0.85 True {} 0 1
billing 0.915 False {'order_id': ['123']} 1 2
billing 0.915 False {'order_id': ['123']} 1 2
{'size': 1, 'hits': 1, 'misses': 2, 'hit_rate': 0.3333333333333333}
~~~

- 第一次仍能回答分类问题，故障结果不入缓存。
- 第二次同一输入重新发起分类，得到 `0.7 × 0.9 + 0.2 × 1.0 + 0.1 × 0.85 = 0.915`。额外实体字段 `extra` 被过滤。
- 第三次命中缓存，累计调用仍为 2。这里测的是本地控制流程和输出解析，无法据此推算真实模型的准确率或费用。

### 实验 C · 运行内置意图评测

从 [默认意图样例](../evaluation/evaluator.py#L551) 和 [`IntentEvaluator.evaluate`](../evaluation/evaluator.py#L190) 看评测口径。

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
from core.intent_recognizer import IntentRecognizer
from evaluation.evaluator import DEFAULT_INTENT_CASES, IntentEvaluator

async def main():
    evaluator = IntentEvaluator(IntentRecognizer(api_key=""))
    report = await evaluator.evaluate(DEFAULT_INTENT_CASES)
    print({k: report[k] for k in ("total", "correct", "accuracy", "macro_f1")})
    for case in report["cases"]:
        if case["expected"] != case["predicted"]:
            print(case)

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

本机 demo 输出如下。

~~~text
{'total': 8, 'correct': 8, 'accuracy': 1.0, 'macro_f1': 1.0}
~~~

`accuracy` 是预测正确的样例数除以总样例数。`macro_f1` 对真实标签和预测标签的并集逐类计算 F1，再取等权平均。默认集只有 8 条，部分表达与模板重合，无法代表线上准确率。它也没有直接衡量紧急度、是否误建单和召回文档是否正确。

若要扩充评测，先给同一句追问配两种上文，再补“询问已有紧急工单”“明确拒绝人工”“投诉与转人工”成对样例。分类测试断言 `intent`，接口测试同时断言 `escalated`、`ticket_id` 和实际工单数。

## 9. 用自动化测试验证链路

以下命令使用第一讲相同的 Python 环境。模拟模型相关测试使用进程内 HTTP 传输，走真实 SDK 的请求与解析代码。

~~~powershell
.\.venv-win\Scripts\python.exe -m pytest -q --tb=short --disable-warnings tests/test_intent_recognizer.py tests/test_resilience.py::test_model_malformed_output_does_not_poison_cache tests/test_provider.py tests/test_api_models.py::test_end_to_end_retrieval_and_metrics tests/test_api_models.py::test_escalation_is_persistent_and_versioned tests/test_orchestrator.py
~~~

本次本地验证共 **24 项通过**。下表列出建议优先读的断言。定位测试时，先看测试构造的输入，再看最终断言，中间的依赖替换解释了它为何不需要真实供应商。

| 测试位置 | 可以验证什么 |
|---|---|
| [缓存和分数](../tests/test_intent_recognizer.py#L13) | 相同输入命中，改变历史后重新分类，分数在合法区间 |
| [追问、否定与工单号](../tests/test_intent_recognizer.py#L61) | 延续退款话题、切到配送、拒绝人工、工单编号含 401 |
| [异常输出不入缓存](../tests/test_resilience.py#L130) | 无效模型分数回退到规则，缓存保持为空 |
| [分类和实体提取](../tests/test_provider.py#L298) | 默认策略只调用一次模型，过滤不合法实体 |
| [拒绝人工时生成失败](../tests/test_provider.py#L305) | 系统标记降级，没有误建工单 |
| [长会话优先升级](../tests/test_provider.py#L322) | 多次紧急转人工复用工单，跳过模型和普通历史读取 |
| [HTTP 退款追问和复合问题](../tests/test_api_models.py#L102) | 确认知识来源、Agent、响应与指标 |
| [工单状态与隔离](../tests/test_api_models.py#L165) | 并发建单复用活动工单，查询不会额外建单 |

### 在 IDE 里跟一次真实调用

调试 [`test_end_to_end_retrieval_and_metrics`](../tests/test_api_models.py#L102)，它先发送问候，再复用 `conv_id` 发送“申请退款”和“那多久能到账？”。在识别器中把断点条件设成 `message == "那多久能到账？"`，只跟这一轮。

| 断点 | 建议查看的值 |
|---|---|
| [api/service.py 第 249 行](../api/service.py#L249) | 在这里用 `req.message` 设条件，单步观察 `priority` 和 `req.history` |
| [core/intent_recognizer.py 第 343 行](../core/intent_recognizer.py#L343) | `history[-3:]`、`self.cache_stats`、生成的 `key` 是否命中 |
| [core/intent_recognizer.py 第 361 行](../core/intent_recognizer.py#L361) | 观察 `pat` 从 query 变成 billing 的具体条件 |
| [core/intent_recognizer.py 第 386 行](../core/intent_recognizer.py#L386) | `llm`、`emb`、`pat` 以及选择的分支 |
| [api/service.py 第 122 行](../api/service.py#L122) | 同时展开 `req.message`、`query`、`req.intent` |
| [agents/agent_orchestrator.py 第 519 行](../agents/agent_orchestrator.py#L519) | 单步进入 `_route`，确认 billing 是如何选中的 |

## 10. 面试复述与自测

> 我们先用本地规则处理工单查询和明确升级，避免历史上下文把一次只读查询变成新工单。普通消息结合筛选后的追问主题、领域规则、字符模板相似度和可选模型。模型结果有效时按类别加权，模型异常时优先用达标的规则，再看字符向量。临时故障不会写入分类缓存。对退款追问，我们既补全分类话题，也补全检索词，原始消息保留不变。最后由编排器选择 Agent，业务层根据最终升级结果管理工单。

下面五题可以先口头作答，再展开参考答案。

<details>
<summary>1. 两条本地信号都选 billing，模型选 query 且置信度为 0.6，最终一定是 billing 吗？</summary>

模型给 query 贡献 0.42，本地两路合计至多给 billing 贡献 0.3。最高得分 0.42 未达阈值，普通加权分支返回 other 和 0.42。

</details>

<details>
<summary>2. demo 和模型故障都返回 billing、0.85，如何区分？</summary>

检查 `provider_failed`。demo 未配置客户端，标志为 false，可写缓存。实际调用失败会标为 true，跳过缓存写入，Pipeline 将这一故障并入 degraded。仅靠最终类别和分数看不出来。

</details>

<details>
<summary>3. 上一句是转人工，这次问“那还要等多久”，为什么不会直接再建单？</summary>

追问仅允许继承账单、技术和账户规则。历史里的升级意图不会被复制。后续回答若失败可能有独立的升级逻辑，应继续查看最终结果。

</details>

<details>
<summary>4. 如果调用 learn 增加一条纠正样本，会发生什么？</summary>

[`learn`](../core/intent_recognizer.py#L412) 把新样本追加到当前实例的类别模板中，使这个类别的向量缓存失效，并清空分类结果缓存。下次按需补算。这里没有训练模型参数，也没有持久化到数据库。`static` 只把每类第一条模板放进提示词，追加样例主要影响字符匹配。`retrieval`、`dynamic` 还可能把新样例选进分类提示词。

</details>

<details>
<summary>5. 为什么不能把 8/8 写成简历上的“意图识别准确率 100%”？</summary>

样本数量太少，且与开发模板有重叠。可以写“实现可复现的离线意图评测和故障回归，覆盖多轮追问、误升级和模型恢复”。若要声称泛化准确率，需要独立、脱敏、人工标注的测试集和分场景结果。

</details>

继续阅读 [第三讲 · RAG 知识库、混合检索与工具管理器](LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md)。沿着 [`Pipeline.run` 的第 122 行](../api/service.py#L122) 进入 [`MCPToolManager.search_with_rewrite`](../mcp/tool_manager.py#L368)，跟踪“申请退款 那多久能到账？”如何变成检索子查询、候选文档和最终的 `sources`。
