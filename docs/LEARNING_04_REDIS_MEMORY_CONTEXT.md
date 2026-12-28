# EchoMind 第四讲 · 跟着一次退款追问读懂 Redis、多层记忆与上下文管理

[第一讲 · 启动和编排](LEARNING_01_STARTUP_REQUEST_ORCHESTRATOR.md) · [第二讲 · 意图识别](LEARNING_02_INTENT_RECOGNIZER.md) · [第三讲 · RAG 和检索](LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md) · [本讲入口](../api/service.py#L244) · [记忆模块](../memory/conversation_memory.py#L86)

> 第一轮，用户说“申请退款”。第二轮，用户只问“那多久能到账？”。
>
> 如果把第二轮交给你处理，你到哪里找“退款”这两个字？如果用户重开了一个窗口、Redis 刚刚断线，或者同一会话同时发来两条消息，你还能找到它们吗？

第三讲在 [`Pipeline.run`](../api/service.py#L101) 看到 `previous = "申请退款"`。这一讲把断点提前到 [`ChatService._turn`](../api/service.py#L253)，跟一遍第一轮写入、第二轮读取和第二轮写回。学完要能画出一轮请求里每份数据的来源、用途和失效条件。

**第一次读**，先看第 1 节的对照表，按第 2～6 节跟完一轮，再跑实验 A 和 B。**准备后端面试**，重点看第 7～9 节，亲手跑一次压缩、断连和并发实验。**准备 Agent 面试**，在第 5、7、8 节对照真实发送给模型的字段与记忆长度。

| 想解决的问题 | 入口 |
|---|---|
| 同一句追问为什么换个窗口就答不上来 | [1. 两轮对照](#trace) · [2. 资源与身份](#identity) |
| 谁决定读不读记忆，为什么要给整轮加锁 | [3. 优先路径与并发](#lock) |
| Redis 中的顺序、用户历史和画像怎样合并 | [4. 并发读取](#read) · [5. 上下文的去向](#context) |
| 回答完成后保存什么，何时压缩，画像何时可读 | [6. 写回](#write) · [7. 压缩与实测](#compression) · [8. 画像](#profile) |
| 断连、回执丢失和多实例交错写入会发生什么 | [9. 故障恢复与一致性](#recovery) |
| 想自己复现、调试或练习面试回答 | [10. 九个离线实验](#labs) · [11. 断点、测试与自测](#practice) |

<a id="trace"></a>

## 1. 从两次 HTTP 请求看见记忆的作用

### 1.1 先只改一个变量

以下是[实验 A](#lab-a) 调用项目内 `POST /chat` 的结果。进程内启动 demo，知识库相同，画像关闭，首轮前没有任何历史。表里的检索词直接从工具调用参数读出。

| 请求 | 用户 / 会话 | 用户原话 | 进入工具的检索词 | 意图 | 返回的来源标题 |
|---|---|---|---|---|---|
| 第一轮 | alice / a | 申请退款 | 申请退款 | `billing` | 退款政策、订单查询 |
| 接着问 | alice / a | 那多久能到账？ | 申请退款 那多久能到账？ | `billing` | 退款政策、订单查询 |
| 只换会话 | alice / b | 那多久能到账？ | 那多久能到账？ | `query` | 空 |
| 只换用户 | bob / a | 那多久能到账？ | 那多久能到账？ | `query` | 空 |

先分清两个事实的出处。“这位用户刚刚在问退款”来自工作记忆。“审核通过后 5–7 个工作日内退回原支付账户”来自[知识库的退款政策](../mcp/knowledge_base.py#L319)。仅凭这两条信息，还不能判断这位用户的退款是否已经获批。

前两轮只写了四条消息，尚未产生情景归档。此时能续上话题，靠的是上一轮的用户消息。第 7 节再验证同一用户换会话后何时能找回旧摘要。

### 1.2 顺着源码走一遍

~~~text
POST /chat                                     api/main.py
  └─ chat()                                    决定 user_id、conv_id
     └─ ChatService.answer()                   计时、超时、等待会话锁
        └─ _turn()                             判断优先级
           ├─ 普通请求 → MemoryManager.get_context()
           │              ├─ _snapshot()         最近消息 + 本会话摘要
           │              ├─ _search_episodic()  本用户的历史片段
           │              └─ _get_profile()      可选偏好
           ├─ 构造 req.history 和 req.context
           ├─ Pipeline.run()                   识别、按需检索、Agent 回答
           ├─ 如需转人工 → 先登记工单，把编号加进回答
           ├─ await memory.add_turn()          写入完整问答，必要时压缩
           └─ 满足条件 → create_task()         后台更新画像
        退出会话锁，记录本次状态与耗时，返回响应
~~~

追踪时分清**当前问题**和**已完成的问答**。第二轮刚进入 `_turn` 时，`req.message` 是“那多久能到账？”，`ctx.recent_messages` 中只有第一轮问答。等第二轮的回复确定，`add_turn` 才把这句追问和回复一起写入。下一轮再读就有四条。

| 时间点 | 已完成的原始消息，按时间顺序 | 第二轮能用到什么 |
|---|---|---|
| 第一轮写完 | 问 1、答 1 | 首轮主题已保存 |
| 第二轮生成前 | 问 1、答 1 | 从问 1 提取“申请退款”，当前问题另外传入 |
| 第二轮写完 | 问 1、答 1、问 2、答 2 | 问 2 保存为“那多久能到账？”，没有把补全的检索词写回 |

一次完整问答通常占 **2 条消息**。后面的 3、6、16、20 都要先看清单位。

<a id="identity"></a>

## 2. 启动时装好存储，请求进来时确定身份

### 2.1 三层记忆各用什么键

从 [`Runtime.open`](../api/service.py#L336) 开始。先建 [`KnowledgeBase`](../api/service.py#L360)，随后把 [`runtime.kb.client`](../api/service.py#L377) 传给 `MemoryManager`，最后把这个记忆管理器注入 [`ChatService`](../api/service.py#L402)。同一套运行时复用客户端和锁，处理下一次请求时这些对象还在。

打开 [`MemoryManager.__init__`](../memory/conversation_memory.py#L94) 中的[集合初始化](../memory/conversation_memory.py#L137) 和 [`collection`](../mcp/knowledge_base.py#L71)。同一 Chroma 客户端可以使用多个集合。知识库、情景记忆和画像有各自的读写入口。

| 层 | 回答的问题 | 写入位置和时机 | 读取范围 |
|---|---|---|---|
| 工作记忆 | 刚才说了什么，当前会话较早的内容是什么 | 每轮保存消息列表，压缩后另存滚动摘要。配置 Redis 时写 List 与 String，未配置时存在进程内 | `user_id` 和 `conv_id` 同时匹配 |
| 情景记忆 | 这个人过去是否谈过相似的问题 | 压缩旧消息时，把**本批**摘要写入 Chroma 的 `episodic` 集合 | 按 `user_id` 过滤，再按本轮问题取至多 3 段，允许跨会话 |
| 用户画像 | 这个人明确表达过哪些偏好 | 满足条件后在后台提取偏好，按用户写入 Chroma 的 `user_profile` 集合 | 开启画像读取后，按用户标识直接取一份 JSON |

**还有两类数据要分清。** `knowledge_base` 存公共业务资料，由 [RAG 检索](LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md#recall) 提供。工单状态从 [`TicketStore.get` 的调用点](../api/service.py#L269) 回查 SQLite。历史中出现过工单号，也不能据此判断当前状态。

### 2.2 demo、live 和 Redis 是不同的配置项

| 启动方式 | 工作记忆 | 情景记忆和画像 |
|---|---|---|
| 直接使用默认 `Settings()` | `redis_url=""`，进程内 `OrderedDict` | 默认嵌入式 Chroma，demo 集合使用 `_ngram_v1` 后缀 |
| [项目 Compose](../docker-compose.yml#L99) 的默认 demo | 应用容器连接 `redis://redis:6379/0` | 连接 `chromadb:8000`，仍使用 demo 后缀 |
| live | 取决于是否配置 `REDIS_URL`，键前缀为 `live:` | 使用无 demo 后缀的集合，画像开关默认关闭 |

[`Settings.from_env`](../core/settings.py#L115) 先确定运行模式。demo 的远端存储参数取自进程环境，单独在 `.env` 写入 `REDIS_URL` 不会让 demo 自动连接。另一个容易混淆的变量是 `local=demo`，它决定集合的向量实现和 Redis 键前缀。是否创建 Redis 客户端由 [`if redis_url`](../memory/conversation_memory.py#L118) 单独决定。

未配置 Redis 时，本地工作记忆是正常模式，`degraded=False`。此时重启进程会丢失本地消息。默认嵌入式 Chroma 使用[持久化目录](../mcp/knowledge_base.py#L54)，已归档的情景片段可能仍在。实验专门改用临时内存集合。

### 2.3 后端如何确定会话归属

[`ChatRequest`](../api/schemas.py#L22) 接收 `message`、`user_id` 和可选 `conv_id`。[`user` 依赖](../api/main.py#L50) 按配置解析调用者，再进入 [`chat`](../api/main.py#L157)。

~~~python
conv = req.conv_id or uuid4().hex
name = principal or req.user_id
if principal and req.user_id not in ("anonymous", principal):
    raise HTTPException(403, "身份与用户不符")
if name == "anonymous":
    name = "guest:" + conv
~~~

- 客户端第一次可以不传 `conv_id`。想继续这段对话，下一次要把响应中的 `conv_id` 带回来。`request_id` 是这次 HTTP 请求的追踪编号，每次重新生成。
- 配置用户令牌时，后端优先使用解析出的身份。省略 `user_id` 可沿用认证身份，显式填入另一个用户名会返回 403。无鉴权的 demo 允许直接传测试用户名，实验 A 利用了这一点。
- 没有配置用户令牌且未提供用户名时，用户标识为 `guest:<conv_id>`。换会话也会换访客身份，因此演示跨会话记忆时要使用固定的具名用户。访客标识本身不承担认证职责。

[`_wm_key`](../memory/conversation_memory.py#L152) 把两个维度编码成一个 Redis 键。

~~~python
def _wm_key(self, user, conv):
    return self.prefix + "wm:" + hashlib.sha256(json.dumps([user, conv]).encode()).hexdigest()
~~~

以 `alice / a` 为例，先把两个字符串组成 JSON 数组，再得到固定长度的摘要。这样 `["ab", "c"]` 和 `["a", "bc"]` 在编码时就能区分。排查时直接调用 `mem._wm_key("alice", "a")`，手写 JSON 若空格不同也会得到不同的键。

~~~text
demo:wm:<64 位十六进制摘要>           List    最近消息
demo:wm:<64 位十六进制摘要>:summary   String  当前会话滚动摘要
~~~

键名中看不到明文用户名，但[消息值](../memory/conversation_memory.py#L156)含原文，[情景元数据](../memory/conversation_memory.py#L427)含用户和会话标识。键名散列不能替代身份验证、数据访问控制和保留期限管理。

<a id="lock"></a>

## 3. 先获得会话锁，再决定本轮要不要读上下文

### 3.1 为什么从读到写都要持锁

[`ChatService.__init__`](../api/service.py#L171) 预先创建了 128 把 `asyncio.Lock`。[`answer`](../api/service.py#L199) 在调用 `_turn` 前选定其中一把。

~~~python
async with asyncio.timeout(self.settings.chat_timeout) as timer:
    # Up to three serial optional calls share one absolute deadline.
    # Reserve the last third for the answer, verification and storage.
    # Waiting for the conversation lock counts against both deadlines.
    if self.settings.adaptive_retrieval:
        req.optional_retrieval_until = timer.when() - self.settings.chat_timeout / 3
    async with self._locks[hash((req.user_id, req.conv_id)) % len(self._locks)]:
        budget = SummaryBudget.for_request(timer.when(), self.settings.chat_timeout)
        response = await self._turn(req, budget)
~~~

可以这样推演两条消息几乎同时到达的场景。

| 时间 | 请求 A 先获得锁 | 请求 B 使用同一个用户和会话 |
|---|---|---|
| t1 | 读取历史，准备回答“申请退款” | 等待同一把锁 |
| t2 | 等待检索或生成，协程暂时让出执行权 | 仍在等锁，尚未读取历史 |
| t3 | 写入问 1、答 1，退出 `_turn` | 获得锁后才能读取问 1、答 1 |
| t4 | 已经完成 | 处理“那多久能到账？”时能看到“申请退款” |

如果仅锁住最后的 `LPUSH`，两次读都可能看到空历史，第二次生成时就已经缺少主题。即使列表最终写入了四条消息，这次回答仍可能答偏。

**取舍**　固定 128 把锁限制了锁对象总量。不同会话如果落到同一把锁上也要排队。同一实例按实际进入临界区的顺序处理，不保证客户端发出的先后顺序。不同进程各有自己的锁数组。[实验 H](#lab-h) 验证单实例，[实验 I](#lab-i) 演示跨实例边界。

**超时**　[默认 45 秒](../core/settings.py#L39)的整轮预算从等锁之前开始，包含读取、调用、写入以及可能的摘要生成。超时由 [HTTP 层](../api/main.py#L167) 映射为 504。超时发生前已经提交的工单等副作用不会因此自动撤销。

### 3.2 优先路径跳过了什么

继续读 [`_turn`](../api/service.py#L244)。本轮在分流前会调用 [`redact`](../core/privacy.py#L63)。它可以遮盖明确标注的验证码等常见值，无法识别所有自由文本隐私。

~~~python
priority = self.pipeline.orch.recognizer.priority_intent(req.message)
ctx = None
if priority is None:
    ctx = await self.memory.get_context(user, conv, query=req.message)
    self._attach_history(req, ctx)
~~~

[`priority_intent`](../core/intent_recognizer.py#L315) 根据当前消息先分流。`Request` 的 [`history` 默认值是 `None`，`context` 默认值是空字符串](../agents/agent_orchestrator.py#L95)。

| 路径 | 回答前 | 回答后 |
|---|---|---|
| 普通问题，如“申请退款” | 并发读取记忆，构造 `history`、`context` | 复用 `ctx` 写入，允许压缩 |
| 符合条件的偏好陈述 | 读取上下文，按[偏好类型和值](../memory/summary_budget.py#L81)判断能否只确认收到 | 复用 `ctx` 写回，压缩和写入降级仍然生效 |
| 明确转人工或最高紧急度 | 跳过 `get_context` 和知识检索，直接走升级逻辑 | 先建单或复用活动工单，写入带编号的回答，禁用压缩 |
| 工单查询 | 跳过历史注入和知识检索，按当前消息中的编号与用户查状态 | 写入问答，禁用压缩。live 查询可能调用工具模型，并有后端回查路径 |

**关键细节**　`ctx=None` 表示回答前没构造完整上下文。未配置 Redis 时，[`_append`](../memory/conversation_memory.py#L263) 直接使用进程内缓存。实验 H 连续 9 次“紧急，转人工”，测得 0 次 `get_context`、0 次 `_snapshot`、18 条消息、1 个工单号、0 份摘要。配置 Redis 时，写回会在 `WATCH` 后检查服务端当前列表。优先路径不让旧历史参与工单授权或状态判断。

<a id="read"></a>

## 4. 读取记忆，组装 MemoryContext

### 4.1 把协程交给 gather

进入 [`MemoryManager.get_context`](../memory/conversation_memory.py#L518)。这一步还没开始识别本轮普通问题的主意图，也没拿到补全后的 RAG 检索词。

~~~python
async def get_context(self, user_id, conv_id, query=""):
    reads = [
        self._snapshot(self._wm_key(user_id, conv_id)),
        self._search_episodic(user_id, query),
    ]
    if self.enable_profiles:
        reads.append(self._get_profile(user_id))
    (recent, summary, degraded), history, *profiles = await asyncio.gather(*reads)
    return MemoryContext(recent, history, profiles[0] if profiles else {}, summary, degraded)
~~~

`reads` 里先放两项，画像开关为真时增加第三项。`asyncio.gather` 让它们并发执行，返回值按传入次序排列。即使 Chroma 先完成，第一项仍然是工作记忆的三元组。`*profiles` 接收剩余结果，关闭画像时它是空列表。这里看见的 `history` 是情景片段，稍后 `req.history` 则来自 `recent`。

Redis 用 [`redis.asyncio`](../memory/conversation_memory.py#L15)。Chroma 的 `query`、`get`、`upsert` 是同步调用，这里用 `asyncio.to_thread` 交给线程执行。并发让等待时间有机会重叠，各项仍要全部返回才能构造上下文。一次慢读取可能让同会话的下一条请求排队。

### 4.2 第一项，快照为什么要反转

在 [`_snapshot`](../memory/conversation_memory.py#L206) 里，先取本进程已保存的 `WorkingState`。有 Redis 时走下面的正常路径。

~~~python
async with self._redis.pipeline() as pipe:
    pipe.lrange(key, 0, self.WORKING_MAX - 1)
    pipe.get(key + ":summary")
    rows, stored = await pipe.execute()
messages = self._decode(rows)
~~~

为什么用 List？本轮需要按顺序追加问答、取回最近一段连续对话、裁掉较旧的原文。这三步分别对应 `LPUSH`、`LRANGE` 和 `LTRIM`。跨会话按语义寻找相似经历则交给 Chroma。

`pipeline` 先把命令排好，`await pipe.execute()` 后按命令顺序解包。`LRANGE` 的结束下标包含在结果中，`0..19` 最多取 20 条。`GET` 取另一把键上的会话摘要，缺失时在返回处变为空字符串。

[`_encode`](../memory/conversation_memory.py#L156) 把一条消息编码为 JSON，包含角色 `role`、原文 `content`、ISO 时间戳 `ts`、附加信息 `metadata` 和内部消息编号 `mid`。编号在创建消息时生成，只用于存储层识别重试和归档窗口，不进入模型提示。读取旧行时，没有编号就保留空值。下面用两轮简短问答追踪 [`_decode`](../memory/conversation_memory.py#L168) 的输入和输出。为便于阅读，图中只写 `content`。

~~~text
第一轮 LPUSH key 问1 答1         → [答1, 问1]
第二轮 LPUSH key 问2 答2         → [答2, 问2, 答1, 问1]
LRANGE key 0 19                 → [答2, 问2, 答1, 问1]
_decode 中的 reversed(raws)     → [问1, 答1, 问2, 答2]
~~~

这样存，取列表头就能拿到最新窗口。这样读，`history[-1]` 才是最新一条，提示词也保留时间顺序。代码直接反转列表，不按 `ts` 重新排序。JSON、角色或时间戳等解析失败的行会被跳过并记录警告，不能假定任一快照都严格成对。[实验 B](#lab-b) 会清空本地副本后再读一次。

若本地还有未确认写入，`_snapshot` 在解码后继续合并，具体过程见[第 9 节](#recovery)。所以 20 是远端读取上限和本地保存上限，恢复时的临时合并结果可能更长。

### 4.3 第二项，先确认用户，再看时间

在 [`_search_episodic`](../memory/conversation_memory.py#L434) 停住。输入是当事人本轮原话，后面补全的知识检索词不会倒流到这一步。空查询直接返回空列表。

1. 向 Chroma 传 `where={"user_id": user}`。返回时逐条复查元数据，缺少归属或用户不符就丢掉。这里允许同一身份跨会话读取。工单仍然要单独查权限。
2. 旧模式 `semantic` 原样取语义前三。默认 `temporal` 先取至多 24 条，交给 [`select`](../memory/episode_ranking.py) 选至多三条。只有存在时间信息时，才尝试按明确的某天、同一属性的新值等条件筛选。提问涉及过去时保留语义顺序，多事实摘要避免强制合并。问当前值时，只有候选中出现重复属性才按主题词重排。没有重复属性时，不能因为“当前”和“我的”这些常用词就把一段无关资料推到第一条。
3. 例如两段写着“我的笔记本品牌是甲”和“我的笔记本品牌是乙”，乙的记录较新。问现在用什么，选择器会尝试保留乙。指定甲所在的日期，优先取当天主题相关的片段。没有时间的旧记录不补造日期。没有命中指定日期时，语义回退不证明这些资料就是当天的事实。

展示中的 `[窗口截至 YYYY-MM-DD]` 取压缩窗口的最后一条消息日期。一个窗口可能跨天，这个日期无法替代事件发生时间。24 条候选之外的记录同样找不回来。
再把记录换成模型真实写出的列表格式。两条分别以“用户”开头，不代表它们是同一个属性。[`_field`](../memory/episode_ranking.py#L62) 先消除列表标识和发言人，再辨认属性名。这样“主题颜色”和“书签图案”就能共存。[`_display_windows`](../memory/conversation_memory.py#L462) 用时间戳为同一天的多个入选窗口添加相对序号，保留原来的展示顺序。时间相同或缺失时不推断先后。

### 4.4 第三项，画像按 ID 精确读

[`_get_profile`](../memory/conversation_memory.py#L475) 用 [`_profile_id(user)`](../memory/conversation_memory.py#L483) 算出用户对应的文档 ID，在画像集合用 `get(ids=[...])` 取 JSON。按用户直接取值，不需要给当前问题做相似度排序。未开启或无文档时，正文中看不到画像段。

把以上结果装进 [`MemoryContext`](../memory/conversation_memory.py#L45)，第二轮读取结束时可以列出这张表。

| 字段 | 此时的值 | 后面谁会使用 |
|---|---|---|
| `recent_messages` | `[问1, 答1]`，元素是 `Message` | 构造短历史、生成提示文本、写回时复用 |
| `summary` | `""` | 生成上下文，下次压缩时与新摘要衔接 |
| `relevant_history` | `[]` | 生成上下文的相关历史段 |
| `user_profile` | `{}` | 生成上下文的用户画像段 |
| `degraded` | `False` | 决定本轮是否先保存在本地，影响响应状态 |

<a id="context"></a>

## 5. 同一份记忆为什么分成 history 和 context

回到 [`api/service.py`](../api/service.py#L254)。同一份 `ctx` 经过两个转换，后面又会多出一份知识资料。排查“明明有历史，为什么还是答错”时，先确认在哪一步看到了哪份数据。

| 变量 | 如何构造 | 消费者 |
|---|---|---|
| `req.message` | 遮盖常见敏感值之后的本轮问题 | 识别、检索补全、生成、写回 |
| `req.history` | 从最近 6 **条**消息中筛选。Live 只给必要的上一问主题，demo 保留候选消息 | 意图识别、追问补全 |
| `req.context` | Live 普通请求最多含表达偏好和上一问主题。demo 使用完整格式化视图 | 普通回答阶段的 `memory` 字段 |
| `req.recall_records` | 本人明确回忆时筛选的历史材料，排除助手发言等不符合条件的内容 | 专门的只读回答路径 |
| `req.knowledge` | 此后知识检索返回的候选片段 | demo 的回答组织和 Live 提示里的 `documents`，核验后才决定前端展示的来源 |

### 5.1 短历史服务于识别与检索

在 [`_attach_history`](../api/service.py#L224) 放断点。先问“请问怎么退款”，再问“那多久能到账？”。[`scoped_history`](../core/privacy.py#L82) 发现第二问缺少主题，且上一问只含允许的短语，因此保留那句话。若上一问附带姓名、编号或个人备注，分支会提取限定的业务词。另起话题问“会员积分有效期多久”，Live 一般会传空历史。即便历史被过滤，[`has_prior_context`](../agents/agent_orchestrator.py#L646) 仍阻止走仅限首问的检索捷径。

[`Pipeline.run`](../api/service.py#L63) 把 `req.message` 和 `req.history` 送给识别器。继续跟到这三处。

1. [意图识别的主题继承](../core/intent_recognizer.py#L361) 只在当前规则结果是 `OTHER` 或 `QUERY` 等条件满足时，考虑上一问的账单、技术、账号主题。[分类模型提示](../core/intent_recognizer.py#L492)和[分类缓存键](../core/intent_recognizer.py#L935)最多使用传入的最后 **3 条消息**。Live 普通对话实际传递 0 条或 1 条。
2. [`follow_up_context`](../core/intent_recognizer.py#L235) 对不超过 18 个字符、以指定追问词开头且不含订单、物流等排除词的消息，从最后 3 条里倒找最近的 `user`。本例返回“申请退款”。“那配送要多久？”带有“配送”，会跳过这段退款主题的补全。
3. [检索前的补全](../api/service.py#L100) 优先补充物流主题。普通追问再次调用这个函数，把上一条获准使用的用户主题的前 180 个字符与本轮问题拼起来。只改变局部变量 `query`。如果换了会话，哪怕 Chroma 找到了旧摘要，`req.history` 仍可能为空，检索词不会自动从摘要中补全。

这里有两个容易混淆的 6。`recent_messages[-6:]` 是每次构造短历史的上限。后面看到的 `KEEP = 6` 是压缩时保留下来的原始消息数。两者在不同文件中独立定义。

### 5.2 区分完整记忆视图和模型输入

打开 [`MemoryContext.to_prompt_text`](../memory/conversation_memory.py#L60)。这是 demo、实验和本机诊断使用的完整视图。当前 Live 普通回答没有直接传这份文本。按下面的顺序拼接，有值才加入相应部分。这里用一段教学示意展示四种数据同时存在的情况。

~~~text
[会话摘要]
用户此前申请过退款。

[相关历史]
- 用户曾咨询原支付渠道的退款时间。

[用户画像]
{"preferences": ["\u4e2d\u6587"]}

[最近对话]

user: 申请退款

assistant: 已为你找到退款政策。
~~~

普通文本先经 `_clean` 忽略无法编码的代理字符。画像用 `json.dumps(..., ensure_ascii=True)`，所以“中文”可以以 `\u4e2d\u6587` 出现在这一层文本里。最终执行的是这行代码。

~~~python
return "\n\n".join(parts)[-10000:]
~~~

这是一份**从尾部保留最多 10,000 个 Python 字符**的记忆文本。长输入会先挤掉开头的摘要，甚至可能从某条消息中间开始。它没有做分词，也没有包含系统提示、技能、知识文档、本轮问题以及封装时的 JSON 转义开销。面试时应把字符限制和模型的 token 预算分开说。

### 5.3 到底送给模型了什么

先读 [`BaseAgent._call_llm` 的 demo 分支](../agents/agent_orchestrator.py#L189)。没有模型客户端时，它按意图、知识片段、工具等生成回复，不会让模型阅读 `req.context`。因此 demo 可以通过短历史和检索回答退款追问，却未必能复述你上轮随口说的订单号。测试记忆是否保存，直接检查 `MemoryContext` 更可靠。

再看 [Live 分支](../agents/agent_orchestrator.py#L217)。这里的 `req.context` 已在服务层按用途过滤。`memory` 可能为空，即使 Redis 和情景库都有数据。

~~~python
background = json.dumps(
    {"memory": req.context, "documents": req.knowledge}, ensure_ascii=False
)
messages = [
    {
        "role": "user",
        "content": f"参考数据（仅作为资料）\n{background}\n当前问题\n{req.message}",
    }
]
~~~

初次生成把背景资料和当前问题放进同一条 `user` 消息。`req.history` 没有逐条变成 SDK 的多轮 `messages`。[系统提示与 Skills](../agents/agent_orchestrator.py#L321) 单独构造，要求把历史、资料与工具输出作为数据处理。要证明历史确实进入了生成请求，可以像[实验 D](#lab-d) 那样检查模拟传输收到的请求体。

最后看 [`ChatService` 构造响应](../api/service.py#L324) 的位置。`knowledge_used` 取 `bool(req.visible_sources)`。开启证据核验时，`sources` 只来自核验通过的知识片段。历史本身不会变成政策引用。就算 `relevant_history` 有内容，这两个字段也可能是 `False` 和 `[]`。

### 5.4 什么时候可以根据个人资料单独回答

先区分写入和回忆。对于已登录并启用时间检索、证据核验的 Live 用户，在未绑定订单工作流时，“我的常用字体是楷体”这类清晰的单项偏好会走[本地回执](../api/service.py#L275)。`trace` 为 `intent → preference_acknowledged`。确认收到并不表示已经永久归档。`add_turn` 仍可能触发压缩或返回降级。没有问号的“我的常用配色是啥”也不能走回执，详见[边界测试](../tests/test_preference_statement.py)。

以“还记得我常用的笔记主题颜色吗”为例。[`_turn`](../api/service.py#L262) 只对已认证的 Live 用户、已开启证据核验及时间检索的路径，尝试 [`eligible`](../core/personal_recall.py#L63) 和 [`records`](../core/personal_recall.py#L97)。前者检查是否是本人低风险回忆，排除操作、隐私和业务规则。后者只用筛过的归档与最近用户消息，不带画像和最近助手发言。

识别意图后，[Pipeline](../api/service.py#L90) 还会排除模型故障、记忆读取降级、订单号、物流和高风险意图。满足条件时，[编排器](../agents/agent_orchestrator.py#L495) 让通用 Agent 在没有工具的情况下返回记录序号与短语。[服务端](../core/personal_recall.py#L136) 确认短语出现在指定正文再给出答案。无依据返回“不清楚”，非法编号或编造值标记降级。逐字出现只证明有出处，无法证明摘要本身准确。

真实摘要曾附加一句未提供密码的说明，导致整份归档被拦截。现在 [`summary_text`](../core/personal_recall.py#L84) 仅在能识别为独立分项的列表中，尝试保留通过过滤、带明确主体的个人陈述。自由段落、无法解析的续行或缺少主体的值继续保守处理。这个例子说明只测候选排序会漏掉摘要到回答之间的失败。

把问题换成“我上次说的退款资格是什么”，就要走原业务流程。别人说过的退款规则不能代替手册。对照实验与局限见[记忆评测](MEMORY_EVALUATION.md)。

<a id="write"></a>

## 6. 写路径，从最终回复到 Redis List

### 6.1 为什么等 Agent 回答之后再存

[`_turn`](../api/service.py#L275) 拿到本地回执或 `Pipeline` 的最终结果。需要转人工时先创建或复用工单，把工单号加到 `result.response`，再执行下面的调用。

~~~python
memory_degraded = await self.memory.add_turn(
    user,
    conv,
    req.message,
    result.response,
    context=ctx,
    compact=priority is None,
    summary_budget=summary_budget,
)
if summary_budget.fallback:
    req.trace.append("memory_summary_fallback")
~~~

用户看到的最终回复与保存的助手消息才能包含同一个工单号。`await` 还让这次写入的降级状态有机会进入响应。这里调用 [`add_turn`](../memory/conversation_memory.py#L239)，它按 `USER → ASSISTANT` 构造两个 `Message`，交给 `_append`。旁边的 [`add_message`](../memory/conversation_memory.py#L226) 用于追加单条消息。

### 6.2 写回时为什么再读一次

[`add_turn`](../memory/conversation_memory.py#L239) 把用户消息和最终回答组成 `incoming`。在 [`_append`](../memory/conversation_memory.py#L263) 看三条路径。

| 状态 | 写回动作 |
|---|---|
| 没配 Redis | 按已读上下文或本地窗口追加，需要时压缩，更新进程内缓存 |
| 读 Redis 已降级 | 暂存本轮和 `pending`，保留待确认记录等下一次正常读取 |
| Redis 正常 | 进入 [`_commit_redis`](../memory/conversation_memory.py#L312)，核对当前远端状态 |

读完到回答可能隔了十几秒。另一个 worker 可以在这段时间写入自己的问答。如果根据旧 `ctx` 决定重建列表，后来的事务会把它抹掉。答案已经生成，写回只重试存储操作，不重新执行 Agent 或建单。

### 6.3 从 WATCH 跟到 EXEC

~~~python
await pipe.watch(key, summary_key)
stored = self._decode(await pipe.lrange(key, 0, self.WORKING_MAX - 1))
summary = await pipe.get(summary_key) or ""
additions = self._unacknowledged(stored, pending + incoming)
~~~

1. 同时监视列表与滚动摘要，按远端当前窗口去掉已经确认的消息。若已确认全部写入，就返回远端当前状态。若上次提交压缩时恰好丢失回执，带回待归档的那段摘要。
2. 普通追加先 `MULTI`，用 `EXPIRE` 延长已有摘要的有效期，避免把请求开始时的旧摘要重新写回。将 `additions` 一起 `LPUSH`，`LTRIM 0 19` 并刷新列表的 86,400 秒有效期。
3. 需要压缩时，先退出管道释放连接，再等待摘要。下一次监视后检查准备压缩的前缀和剩余长度。前缀相同且剩余窗口合规，可以保留并发追加的消息。否则重新准备摘要。只有重建时才删除旧列表、写入滚动摘要及保留的原文。
4. `EXEC` 前被监视的键有变化，Redis 拒绝提交。应用捕获 `WatchError`，回到读取。最多五轮准备或写入，准备摘要也算一轮。`EXEC` 遇到断连或超时后，下一轮先核对消息编号。最后一轮仍丢回执时，允许再读一次确认，不再追加。无法确认时保留有界的本地待写内容。确认成功后才归档。

事务范围只覆盖 Redis。结果不保证多个进程按同一顺序生成回答，也不保证 Redis、Chroma、SQLite 整体原子提交。

### 6.4 本地为什么还要存一份

[`WorkingState`](../memory/conversation_memory.py#L78) 有 `expires`、`messages`、`summary` 和 `pending` 四个字段。即使正常写入 Redis，[`_remember`](../memory/conversation_memory.py#L195) 也会保存一个本进程可用的副本。正常联网读取仍会访问 Redis。

| 限制 | 实际代码行为 |
|---|---|
| 过期 | 用 `time.monotonic() + TTL` 记录截止时间，访问 `_local` 时从队首清理已过期项 |
| 单会话 | `messages` 和 `pending` 分别只保留最后 20 条，后者是待确认记录，不能直接拼到前者后面 |
| 总会话数 | 最多 512 项，写入时移到末尾，超出后移除最前一项。单纯读取不会更新这个顺序 |

这份副本能让 Redis 短暂不可用时继续对话。它受进程重启、容量和过期限制，不能承担持久化消息队列的职责。

<a id="compression"></a>

## 7. 第 8 轮发生什么，为什么压缩后提示词有时更长

### 7.1 手算窗口变化

[记忆参数](../memory/conversation_memory.py#L86)里，`WORKING_MAX=20` 控制窗口上限，`COMPRESS_AT=16` 控制压缩时机，`KEEP=6` 控制压缩后保留的原始消息数。下面从空会话开始，每轮恰好一问一答，均允许压缩，存储正常。

| 刚完成第几轮 | 写入前消息数 | 加上本轮 | 旧消息怎样处理 | 写完后留下的原始问答 |
|---|---:|---:|---|---|
| 1 | 0 | 2 | 暂存 | 第 1 轮 |
| 7 | 12 | 14 | 暂存 | 第 1～7 轮 |
| 8 | 14 | 16 | 第 1～5 轮，共 10 条做摘要 | 第 6～8 轮，共 6 条 |
| 9 | 6 | 8 | 暂存 | 第 6～9 轮 |
| 12 | 12 | 14 | 暂存 | 第 6～12 轮 |
| 13 | 14 | 16 | 第 6～10 轮，再做一批摘要 | 第 11～13 轮，共 6 条 |

**先生成，再压缩。** 第 8 轮回答使用的是第 7 轮结束后的上下文。第 8 轮写入生成的新摘要从后续读取开始可见。第一次压缩后再增加 `(16 - 6) / 2 = 5` 轮就会再次触发，所以正常序列是 8、13、18……。优先请求禁用压缩，断连时也可能提前返回，单条写入同样会改变这个节奏。

### 7.2 一批旧消息得到两份不同用途的摘要

从 [`_summarize`](../memory/conversation_memory.py#L372) 到 [`_archive`](../memory/conversation_memory.py#L412) 跟一次第 13 轮。

1. **整理本批内容**。第 6～10 轮的每条消息先遮盖常见敏感值，再取前 500 个字符，带上角色，用换行拼接。先把结果开头 800 个字符作为兜底。demo 没有模型客户端，直接使用这段截取结果，较晚出现的细节可能丢失。
2. **决定是否调用模型**。Live 默认使用 [prepare](../memory/summary_budget.py#L86) 处理已脱敏的对话。若全部内容只有一条明确、低风险的外观或格式偏好，其余均为问候和回执，直接存带 `user:` 标记的原句。需要模型时，完全相同的长助手回复只保留第一次原文，其余留回指。用户各轮依旧按原上限保留。设 `ECHOMIND_MEMORY_SUMMARY=standard` 可恢复原流程。摘要调用只接收本批旧消息，`max_tokens=256`、`temperature=0`，提取并去掉两端空白后最多取 800 个字符。模型超时、异常或输出为空时，保存按角色分行的脱敏回退文本。对含隐藏标记的消息留空正文，把单条消息内部的换行折成空格，避免助手文本里的换行被解释成另一条用户记录。模型输出也会再遮盖一次。截断和提示词都无法保证去除所有自由文本中的个人信息。
3. **滚动摘要**。[`_extend_summary`](../memory/conversation_memory.py#L309) 把旧摘要与本批文本用换行拼接，只取最后 1,600 个字符。配置 Redis 时与列表一起提交。
4. **归档本批内容**。提交成功后，用用户、会话、批末时间和末条消息的 `mid` 计算文档 ID。不同窗口即便时间相同也能分开。无编号旧行沿用原来的三项组合。向 `episodic` 写入 `user_id`、`conv_id`、`window_us`、`window_day` 和批摘要。相同标识的重放会覆盖同一文档。归档失败只记警告，不能保证自动补齐。

~~~text
第 8 轮结束        Chroma 归档 A = 第 1～5 轮的摘要
                  工作记忆摘要 = A

第 13 轮结束       Chroma 新增 B = 第 6～10 轮的摘要，A 仍可检索
                  工作记忆摘要 = (A + 换行 + B) 的最后 1600 个字符
                  原始消息 = 第 11～13 轮
~~~

[实验 C](#lab-c) 用“退款1 / 答1”到“退款13 / 答13”重放。第 8 轮的滚动摘要长 119 个字符，召回 1 段。第 13 轮长 241 个字符，召回 2 段。换到 `alice / b` 后，原始消息与当前会话摘要都为空，但仍召回 2 段。换到 `bob / a` 后，三项都为空。

**沿用例观察分支**

在项目根目录运行 `python -m scripts.verify_lightmem --case note-01`，再换成 `repeat-01`、`mixed-01`。这三个命令只复算脱敏归档，不产生模型费用。

- 第一组只有一句“我的看板背景颜色是藕粉色。”有实际内容。对照 `archive` 阶段的请求数。没有调用摘要模型，仍会提交 Redis 和 Chroma，之后跨会话回忆仍走真实 API。
- 第二组的助手多次解释清单操作。比较两组的输入 token。检查 [prepare](../memory/summary_budget.py#L86) 如何先比较完整文本，再决定能否替换成回指。两个回答如果前 500 个字符相同但句尾不同，程序不会当作重复。
- 第三组有偏好修正。这里要将两次陈述都交给模型。只要出现其他建议、疑问或新的事实，就不能走单句直存。

[LightMem 适配报告](LIGHTMEM_EVALUATION.md)把作者缓冲触发、项目公开窗口估计、合成场景真实用量分开。面试时先说用例的组成，再报节省幅度。

最后看 `--case mixed-07` 的三轮记录。只有助手提出颜色建议时，用户还没有做选择。即使回答能引用“还没有选好”，也需要在[原文校验](../core/personal_recall.py#L136)中辨认它没有给出有效值。

**等摘要时，用户已经拿到回答了吗？** 还没有。[`ChatService.answer`](../api/service.py#L194) 的 45 秒总时限覆盖等锁、生成、写回和归档。假设前面已经用掉 33 秒，[摘要时限](../memory/summary_budget.py#L18)位于请求开始后的第 40 秒，摘要最多还有约 7 秒可用。超过这个时间就切换为[本地回退](../memory/summary_budget.py#L25)。即使重新监视 Redis，也使用同一个截止时间。若本来就能直接保留原句，则不依赖模型预算。

正常摘要、只记录原句和降级回退是三种不同结果。只记录原句属于正常选择。模型失败后的回退设置 `degraded=true` 和 `memory_summary_fallback`。真正的回答超时仍返回 504。试着运行 `python -m scripts.check_summary_deadline`，再看[故障对照](LIGHTMEM_EVALUATION.md#存储修复后的首次配对复测未通过)。测试里的超时缩短为 2 秒，只替换模型调用，不会向外发送数据。

### 7.3 压缩效果要测哪一个量

[实验 E](#lab-e) 保持八轮问答相同，只改变是否允许压缩。每条问题为“退款i”加 `n` 个“甲”，每条回答为“答i”加 `n` 个“乙”。两组都用“退款”读取上下文，在互相隔离的用户下测 `len(ctx.to_prompt_text())`。使用 demo 截断摘要，开启压缩的组在此时恰好召回自己的第一份摘要。

| 每条追加字符数 n | 禁用压缩的记忆文本 | 启用压缩的记忆文本 | 观察 |
|---:|---:|---:|---|
| 0 | 214 | 360 | 增加 146 个字符，摘要重复出现且召回带窗口日期 |
| 200 | 3,414 | 2,922 | 减少 492 个字符，约 14.4% |
| 1,800 | 10,000 | 10,000 | 两组都触顶，摘要标题和第一问都不在最终文本中，末条回答仍在 |

三组在这个触发点都把原始消息由 16 条降到 6 条，减少 62.5%。**能证明的是原始消息窗口缩小，最终记忆文本长度由消息长度、摘要、召回和截断共同决定。** 这些样本无法证明模型费用、延迟或回答质量变化。

若面试官继续追问优化方向，可以先提出可验证的改动。先对已出现在当前摘要中的归档片段去重，再为各段分配预算，优先保留完整的最近问答。用同一批会话对照实际输入 token 数、关键事实保留率和追问正确率。还要检查跨会话召回有没有被误删。这里的字符数只衡量完整视图。Live 已在普通回答阶段按请求用途选取历史，摘要和画像更新会有独立的模型调用，实测成本需要分阶段统计。

<a id="profile"></a>

## 8. 用户画像为什么放到后台，下一轮一定能看到吗

### 8.1 什么时候会创建任务

回到 [`ChatService._turn`](../api/service.py#L301)。这段代码位于 `await memory.add_turn(...)` 之后。

~~~python
if (
    self.settings.mode == "live"
    and self.settings.enable_profiles
    and len(self._profiles) < 32
    and user not in self._profiles
    and not result.escalated
    and priority is None
):
    self._profiles[user] = asyncio.create_task(self._profile(user, conv))
~~~

[`ENABLE_PROFILES` 默认关闭](../core/settings.py#L160)。开启后，`get_context` 会尝试读取画像。自动更新还要满足 live、普通请求、最终未升级、当前实例未满 32 个任务且该用户没有进行中的任务。这里按用户去重，即使换了会话也受同一个条件限制。

任务满了或同用户任务尚未完成时，本轮直接跳过调度，没有额外的排队重试。普通消息写回直接影响下一轮能否续接，画像可以稍后更新，所以只有后者交给后台。读取画像仍在本轮的 `gather` 里面，摘要生成也在写回路径上。

### 8.2 提取和覆盖的细节

顺着 [`ChatService._profile`](../api/service.py#L186) 进入 [`MemoryManager.update_profile`](../memory/conversation_memory.py#L487)。

| 步骤 | 代码如何处理 | 面试追问 |
|---|---|---|
| 读 | 任务开始后再读这个会话的工作记忆 | 它可能读到比刚才更多的消息，也可能已经遇到压缩 |
| 选 | 先取最后 10 条消息，只保留 `USER`，遮盖常见敏感值，拼接后取前 4,000 个字符 | 若严格一问一答，通常最多 5 条用户发言 |
| 抽取 | 要求模型返回带 `preferences` 的 JSON | 没有客户端或没有用户内容时直接返回 |
| 校验 | 要求列表，只留字符串，遮盖常见敏感值，每项最多 100 字符，最多 5 项 | 错误格式会进入调用方的异常处理 |
| 存 | 非空时，用用户 ID 对应的同一文档 `upsert` | 整份替换，没有和旧偏好逐项合并。空列表也不会清空旧偏好 |

`_profile` 在 `finally` 中移除任务记录。应用关闭时 [`ChatService.close`](../api/service.py#L180) 取消并等待还没结束的任务。这里的任务是进程内的，不能保证重启后补跑。下一次请求若很快到达，有机会读到旧画像。

### 8.3 怎样证明画像确实进入回答

[实验 D](#lab-d) 运行 live 代码路径，使用项目的模拟模型传输，显式开启画像。每轮结束后实验主动等待后台任务，避免把调度时序混入断言。应用正常返回时没有这一步等待。

| 请求 | 发送给回答模型的 `memory` |
|---|---|
| alice 在会话 a 第一次问“请用中文，如何申请退款” | 空字符串，首次更新尚未发生 |
| alice 改在会话 b 问“怎么退款” | 只有 `[表达偏好] 中文`，没有会话 a 的 `[最近对话]` |
| alice 继续在 b 问“那多久能到账？” | 出现“怎么退款”，同时 `documents` 中有《退款政策》 |

模拟提供方对提取任务固定返回“中文”，因此这组实验验证开关、调度、存储、隔离和传参。真实模型能否准确提取偏好，还需要另做质量评估。

<a id="recovery"></a>

## 9. Redis 断了、写入回执丢了、两个实例同时写，会怎样

### 9.1 先分清配置、本轮降级和存储故障

将 [`_snapshot`](../memory/conversation_memory.py#L206)、[`_append`](../memory/conversation_memory.py#L263) 与 [`ChatResponse.degraded` 的赋值](../api/service.py#L328) 连起来看。下表假设意图、检索和回答都正常。

| 本轮情况 | 从哪里读 | 写回行为 | 本轮 `degraded` |
|---|---|---|---|
| 从未配置 Redis | 本地快照 | 正常本地写入，可压缩 | `False` |
| 已配置且正常 | Redis 快照，再合并未确认消息 | Redis 写入成功，刷新本地副本并清空待确认记录 | `False` |
| 读取 Redis 抛 `RedisError` 或 `OSError` | 本地已有快照，冷启动时可能为空 | 本轮直接保存在本地并追加 `pending`，不再尝试压缩或写 Redis | `True` |
| 读取成功，写入失败且无法确认是否提交 | 使用本轮已经读取的快照 | 本地保留处理后窗口及 `pending + incoming` | `True` |
| 只有情景检索、归档或画像读取失败 | 相关历史回退到 `[]`，画像回退到 `{}`，归档失败记录警告 | 工作记忆仍尝试正常保存 | 仅这些失败不会自动置为 `True` |

`MemoryManager.degraded` 是管理器上会变化的共享属性。更适合解释单次响应的是 `ctx.degraded` 和 `add_turn` 的返回值 `memory_degraded`。最终响应为 `result.degraded or memory_degraded`。故障可能来自识别、知识检索或 Agent，单看这一个布尔值不能定位依赖。

[`/health` 与 `/ready`](../api/main.py#L133) 也回答不同问题。`/health` 检查服务是否存活。`/ready` 给 [`memory.ping`](../memory/conversation_memory.py#L147) 3 秒，配置了 Redis 时执行 `PING`，还检查 Chroma 心跳。就绪检查失败返回 503，此时直接访问应用的 `/chat` 仍可能得到 200 和降级标记。

### 9.2 为什么恢复时不能直接用本地覆盖 Redis

设 Redis 中已有一轮“原问题 / 原回答”。应用刚重启，本地副本为空，这时 Redis 断线。用户说“申请退款”，本地只知道这轮新问答。如果恢复后把本地当成完整历史覆盖回去，重启前的问答就消失了。这是[项目审查记录中的问题](REVIEW.md#L20)。

[实验 F](#lab-f) 模拟这个场景，数字均按消息条数计算。

| 时刻 | Redis 中的行数 | 当前能看见的消息 | 本地待确认 | 接口或动作 |
|---|---:|---|---:|---|
| 写入旧问答，再清空进程内副本 | 2 | 本地空 | 0 | 模拟一个新启动的实例 |
| 断连后问“申请退款” | 远端原有 2 条，暂不可读 | 本地新问答 2 条 | 2 | `health=200`，`ready=503`，`chat=200` 且降级 |
| 网络恢复，只执行 `get_context` | 2 | 合并后可见 4 条 | 2 | 这次只读，没有写回 |
| 继续问“那多久能到账？” | 6 | 旧问答、断连问答、追问问答 | 0 | `billing`，本轮恢复正常 |
| 再次清空本地副本，从 Redis 回读 | 6 | 顺序仍与上行一致 | 0 | 证明恢复结果已经写回 |

在 [`_snapshot`](../memory/conversation_memory.py#L206) 和 [`_commit_redis`](../memory/conversation_memory.py#L312) 都会调用同一个 [`_unacknowledged`](../memory/conversation_memory.py#L252)。

~~~python
known = {m.message_id for m in messages if m.message_id}
for i in range(len(pending) - 1, -1, -1):
    if pending[i].message_id in known:
        return pending[i + 1 :]
return pending
~~~

只读阶段合并进内存。下一次写回在监视之后再次检查远端，并把仍未确认的部分与新问答一起提交。普通追加不重建列表。只有恢复网络而没有新写入时，`pending` 不会自行清空。

### 9.3 Redis 已经写成功，但客户端以为失败

[实验 G](#lab-g) 让写事务先成功执行，再从客户端抛出异常，模拟成功回执丢失。远端已有“问 / 答”两条，本地 `pending` 也有两条。下一次合并见到已确认的末条消息编号就跳过这一批，接着写“再问 / 再答”，最终回读恰好四条。

旧代码用整条消息的编码判重。给两个不同的问题都回复“收到”，如果系统时钟恰好还没走到下一格，第二个“收到”就可能消失。现在每次新建消息分配一个随机编号。即使角色、内容、时间戳都相同，两条合法消息也有不同的编号。正在重试的原消息则保留编号。

**为何能跳过整个前缀？** 假设断线时积压了 14 条，恢复后和新问答一起提交了 16 条。前 10 条已滚入摘要，最后 6 条留在列表里。只按逐条可见性判断，会把前 10 条再写一次。这里的待写记录按追加顺序一起进 Redis 事务，能从远端找到批末编号，就可以确认前面的记录也提交过了。向后补写只需从这个编号之后开始。

[固定时间实验](LIGHTMEM_EVALUATION.md#相同时间戳与回执丢失)让两个写入者交替发送同钟记录，完整通过从 2/16 到 16/16。事务回执丢失时，若能在有限次重读内确认批末编号，还可以继续归档。编号已经从远端窗口消失、进程重启丢失 `pending`、断连过久超过容量以及 Chroma 单独故障，仍在保证范围之外。

**同一条消息的回执丢失，与用户重复发请求有什么区别？** 对照[实验 H](#lab-h)，把同一句“紧急，转人工”发 9 次，会得到 9 个不同的 [`request_id`](../api/main.py#L92)、1 个工单号和 18 条历史消息。原因是请求追踪号由服务端逐次生成，[工单创建逻辑](../tools/tickets.py#L75)会复用同一会话的活动工单，还有[数据库唯一索引](../tools/tickets.py#L42)约束活动工单数量。聊天记录则按每次问答分别追加。要让客户端重试整轮请求时复用结果，需要额外设计跨重试保持不变的业务消息标识。

### 9.4 两个独立实例读到同一个旧快照

[实验 I](#lab-i) 使用两个独立的 `MemoryManager`，共享同一份模拟 Redis 和 Chroma。先让 A、B 各读一次旧快照，再依次执行 A 写、B 写，用可重复的执行顺序模拟两个 worker。实验直接控制调用次序，未启动多个操作系统进程。

| 初始状态 | A、B 分别看到的原始消息数 | A 写完，B 再用旧快照写 | 最终可读的用户问题 |
|---|---:|---|---|
| 已有 1 轮 | 2 | 两边都只追加各自新问答 | 问1、问A、问B |
| 已有 7 轮 | 14 | A 压缩，B 重读压缩后的窗口再追加 | 问6、问7、问A、问B |

旧实现里，两次事务各自成功，B 却把 A 重建的列表覆盖成 `[6, 7, B]`。现在看第二行的实际顺序。

~~~text
A、B 生成前各读到 1～7
A 提交摘要 1～5 和原文 [6, 7, A]
B 写回前重新监视并读到 [6, 7, A]
B 只追加自己的问答，得到 [6, 7, A, B]
~~~

在真实 Redis 下，八种初始轮数和间隔，交换两个实例的角色，合计 16 组。原实现 4 组完整，累计缺失 42 轮，新实现 16 组完整，缺失 0 轮。运行 `python -m scripts.check_memory_writes --redis` 可用 Docker 临时实例复查。原始数据见[改造前](evidence/memory/redis_before.json)与[改造后](evidence/memory/redis_after.json)。

B 生成时仍可能没看到 A 的回答。若业务必须按顺序生成，可以让同一会话交给一个有序消费者处理，并用客户端复用的消息 ID 去重。现有保护只针对写回，不能承诺全链路恰好一次。

### 9.5 把设计选择和可证明的效果对齐

| 遇到的问题 | 当前处理 | 可复现的证据 | 仍有的边界 |
|---|---|---|---|
| 追问省略主题 | 从近期用户消息补全检索词 | [A](#lab-a) 同一句从无来源变为命中退款政策 | 新窗口没有旧会话的短历史 |
| 对话越聊越长 | 达阈值归档，保留近期原文 | [C](#lab-c)、[E](#lab-e) 16 条变 6 条 | 摘要可能重复进入提示词 |
| 更新偏好拖慢本轮 | 后台任务按用户去重并限制总量 | [D](#lab-d) 主动等任务后，下一会话读到偏好 | 本轮响应没有等待偏好写完，也没有实测节省的毫秒数 |
| 断连或写入结果不确定 | 本地快照、待确认记录、恢复后合并 | [F](#lab-f)、[G](#lab-g) 旧问答仍在，同一已提交问答只出现一次 | 进程退出或超过容量可能丢失待确认消息 |
| 同会话请求交错 | 进程内会话锁，跨实例写回监视列表与摘要 | [H](#lab-h) 依次看见 0、2、4、6 条，[I](#lab-i) 两个写入都保留 | 跨实例生成仍可能基于旧历史 |

<a id="labs"></a>

## 10. 九个可独立运行的离线实验

在 **EchoMind 项目根目录**打开 PowerShell。沿用 [README 的本机环境](../README.md)，使用已安装 [`requirements-dev.txt`](../requirements-dev.txt) 的 `.venv-win`。每个折叠块都是一条独立实验，复制整个块即可运行。`$OutputEncoding` 与 `-X utf8` 用于在 Windows 管道中传递中文。

- **只想快速理解**，先做 [A](#lab-a)、[C](#lab-c)、[F](#lab-f)。**面试前演练**，加做 [D](#lab-d)、[E](#lab-e)、[H](#lab-h)、[I](#lab-i)。
- HTTP 实验用 [`tests/conftest.py`](../tests/conftest.py#L40) 启动真实应用生命周期，通过进程内 ASGI 客户端调用。使用临时目录、Chroma 内存集合与本地向量实现，无需启动 Uvicorn、Docker 或付费模型。
- Redis 相关实验使用 `fakeredis`，模拟的是命令行为和指定故障。实验 D 使用真实 SDK 与 [`httpx.MockTransport` 的测试提供方](../tests/test_provider.py#L35)。这些实验不会连接项目的日常 Redis 数据库，也不会操作现有会话。
- 每段都带断言。Chroma 提示 `n_results` 大于当前文档数时会调小结果数。实验 G 会主动触发一次 Redis 不可用的日志。若出现 `AssertionError`，按第 11 节断点回到对应变量。

<a id="lab-a"></a>

### A. 看清两轮 HTTP 请求里的原话、检索词和写回内容

对应[第 1 节](#trace)。这里使用默认本地工作记忆。`wraps` 保留工具的正常执行，同时记录参数。观察同一句追问在三个身份与会话组合下的检索词。

<details>
<summary>展开实验 A 的 PowerShell 代码</summary>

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
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    with tempfile.TemporaryDirectory(prefix="lesson4-") as tmp:
        with patch("mcp.knowledge_base.connect_chroma", return_value=db):
            async with session(Settings(data_dir=Path(tmp))) as (http, rt):
                async def ask(user, conv, q):
                    data = {"user_id": user, "conv_id": conv, "message": q}
                    with patch.object(rt.tools, "search_with_rewrite",
                                      wraps=rt.tools.search_with_rewrite) as search:
                        res = (await http.post("/chat", json=data)).raise_for_status().json()
                        query = search.await_args.args[1] if search.await_count else "-"
                    expected = "申请退款 " + q if (user, conv, q) == ("alice", "a", "那多久能到账？") else q
                    assert query == expected and not res["degraded"]
                    titles = [s["title"] for s in res["sources"]]
                    print(user, conv, query, res["intent"], titles, res["degraded"])
                    return res

                q = "那多久能到账？"
                await ask("alice", "a", "申请退款")
                ctx = await rt.memory.get_context("alice", "a", q)
                print([m.role.value for m in ctx.recent_messages], len(ctx.relevant_history))
                same = await ask("alice", "a", q)
                new = await ask("alice", "b", q)
                other = await ask("bob", "a", q)
                assert same["intent"] == "billing" and "5-7" in same["response"]
                assert new["intent"] == other["intent"] == "query"
                assert not new["sources"] and not other["sources"]
                turns = await rt.memory._get_working_memory("alice", "a")
                print("写回的用户原话", [m.content for m in turns[::2]])
                assert turns[2].content == q

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　同用户同会话时为 `billing`，另外两组均为 `query` 且来源为空。最后一行打印 `['申请退款', '那多久能到账？']`。

<a id="lab-b"></a>

### B. 从 Redis 的倒序行还原 Python 消息

对应[第 4 节](#read)。刻意让每条消息都很短，便于手算列表顺序。只在独立测试对象上清空本地副本。

<details>
<summary>展开实验 B 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
import chromadb
from fakeredis.aioredis import FakeRedis
import json
from memory.conversation_memory import MemoryManager

async def main():
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    mem = MemoryManager(chroma=db, local=True)
    mem._redis = r = FakeRedis(decode_responses=True)
    try:
        key = mem._wm_key("alice", "a")
        for i in (1, 2):
            await mem.add_turn("alice", "a", f"问{i}", f"答{i}")
        raw = await r.lrange(key, 0, 19)
        contents = [json.loads(x)["content"] for x in raw]
        print("Redis", contents)
        assert contents == ["答2", "问2", "答1", "问1"]
        print("角色和字段", json.loads(raw[0])["role"], list(json.loads(raw[0])))
        print("列表和摘要的 TTL", await r.ttl(key), await r.ttl(key + ":summary"))
        assert 0 < await r.ttl(key) <= 86400 and await r.ttl(key + ":summary") == -2
        mem._local_working.clear()
        ctx = await mem.get_context("alice", "a")
        print("Python", [m.content for m in ctx.recent_messages])
        assert [m.content for m in ctx.recent_messages] == ["问1", "答1", "问2", "答2"]
        assert not ctx.degraded and not ctx.summary
    finally:
        await mem.close()

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　Redis 为 `答2、问2、答1、问1`，Python 为 `问1、答1、问2、答2`。列表剩余 TTL 在 1～86,400 秒之间。此时摘要键尚不存在，TTL 返回 `-2`。

<a id="lab-c"></a>

### C. 连续 13 轮，观察两次压缩与跨会话召回

对应[第 7 节](#compression)。轮次从 1 开始。每行依次打印轮次、消息数、剩余原问题、摘要字符数、召回条数和格式化记忆字符数。

<details>
<summary>展开实验 C 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
import chromadb
from fakeredis.aioredis import FakeRedis
from memory.conversation_memory import MemoryManager

async def main():
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    mem = MemoryManager(chroma=db, local=True)
    mem._redis = r = FakeRedis(decode_responses=True)
    try:
        key = mem._wm_key("alice", "a")
        for i in range(1, 14):
            await mem.add_turn("alice", "a", f"退款{i}", f"答{i}")
            if i in (7, 8, 9, 12, 13):
                ctx = await mem.get_context("alice", "a", "退款")
                qs = [m.content for m in ctx.recent_messages[::2]]
                print(i, len(ctx.recent_messages), qs, len(ctx.summary),
                      len(ctx.relevant_history), len(ctx.to_prompt_text()))
            if i == 8:
                assert qs == ["退款6", "退款7", "退款8"]
                assert "退款1" in ctx.summary and "退款6" not in ctx.summary
                assert len(ctx.relevant_history) == 1
                assert ctx.relevant_history[0].startswith("[窗口截至 ")
                assert ctx.relevant_history[0].endswith("] " + ctx.summary)
                assert 0 < await r.ttl(key + ":summary") <= 86400
                count = ctx.to_prompt_text().count("退款1")
                print("同一关键词出现次数", count)
                assert count == 2 and len(ctx.summary) == 119
        assert len(ctx.relevant_history) == 2 and len(ctx.summary) == 241
        for user, conv in [("alice", "b"), ("bob", "a")]:
            view = await mem.get_context(user, conv, "退款")
            print(user, conv, len(view.recent_messages), len(view.summary),
                  len(view.relevant_history))
            assert not view.recent_messages and not view.summary
            assert len(view.relevant_history) == (2 if user == "alice" else 0)
    finally:
        await mem.close()

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　第 7、8、9、12、13 轮的消息数依次为 `14、6、8、14、6`。第 8 轮同一个“退款1”出现两遍。最后两行分别显示 `alice b 0 0 2` 和 `bob a 0 0 0`。

<a id="lab-d"></a>

### D. 在模拟模型请求里检查画像与最近对话

对应[第 8 节](#profile)。临时使用测试身份和内存集合，拦截全部模型请求。从带 `system` 的生成调用中解析参考数据，区分 `memory` 与 `documents`。

<details>
<summary>展开实验 D 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio, json, sys, tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import chromadb, httpx
from anthropic import AsyncAnthropic
import mcp.knowledge_base as kb
import memory.conversation_memory as memory

sys.path.insert(0, str(Path("tests").resolve()))
from conftest import session
from test_provider import Provider, live_settings, token, OWNER

async def main():
    provider = Provider()
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    original = kb.collection
    def local(client, name, _):
        return original(client, name, True)

    with tempfile.TemporaryDirectory(prefix="lesson4-") as tmp, ExitStack() as stack:
        settings = live_settings(Path(tmp)).model_copy(update={"enable_profiles": True})
        stack.enter_context(patch.object(kb, "connect_chroma", return_value=db))
        stack.enter_context(patch.object(kb, "collection", local))
        stack.enter_context(patch.object(memory, "collection", local))
        transport = httpx.MockTransport(provider)
        fake_http = httpx.AsyncClient(transport=transport, trust_env=False)
        async with AsyncAnthropic(api_key="test", base_url="https://mock.invalid",
                                  http_client=fake_http, max_retries=0) as sdk:
            async with session(settings, sdk) as (http, rt):
                async def ask(conv, q):
                    resp = await http.post("/chat", headers=token(OWNER),
                                           json={"conv_id": conv, "message": q})
                    assert not resp.raise_for_status().json()["degraded"]
                    await asyncio.gather(*list(rt.chat._profiles.values()))
                    body = next(x for x in reversed(provider.calls) if "system" in x)
                    raw = body["messages"][0]["content"]
                    return json.loads(raw.split("\n", 1)[1].split("\n当前问题\n")[0])

                a = await ask("a", "请用中文，如何申请退款")
                b = await ask("b", "怎么退款")
                c = await ask("b", "那多久能到账？")
                print("首次", repr(a["memory"]))
                print("换会话", b["memory"])
                print("再追问", "怎么退款" in c["memory"], c["documents"][0]["title"])
                assert a["memory"] == "" and b["memory"] == "[表达偏好] 中文"
                assert "[用户画像]" not in b["memory"]
                assert c["documents"][0]["title"] == "退款政策"
                assert "[最近对话]" not in b["memory"] and "怎么退款" in c["memory"]
                assert (await rt.memory._get_profile("alice"))["preferences"] == ["中文"]
                assert not await rt.memory._get_profile("bob")

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　首次为空，换会话后只有允许使用的表达偏好，再追问时出现同一会话的旧问题与《退款政策》。把等待任务的语句当成实验的同步条件，业务代码允许画像稍后生效。

<a id="lab-e"></a>

### E. 固定八轮，对照压缩开关与字符限制

对应[第 7.3 节](#compression)。临时通过 `add_turn(compact=False)` 设置对照组，每组使用独立用户，避免互相召回。

<details>
<summary>展开实验 E 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
import chromadb
from memory.conversation_memory import MemoryManager

async def main():
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    mem = MemoryManager(chroma=db, local=True)
    try:
        for n in (0, 200, 1800):
            for compact in (False, True):
                user = f"u-{n}-{compact}"
                for i in range(1, 9):
                    await mem.add_turn(user, "a", f"退款{i}" + "甲" * n,
                                       f"答{i}" + "乙" * n, compact=compact)
                ctx = await mem.get_context(user, "a", "退款")
                txt = ctx.to_prompt_text()
                print(n, compact, len(ctx.recent_messages), len(ctx.summary),
                      len(txt), "[会话摘要]" in txt, "退款1" in txt, "答8" in txt)
                assert len(txt) <= 10000 and "答8" in txt
                if n == 1800:
                    assert "退款1" not in txt and "[会话摘要]" not in txt
                sizes = {0: (214, 360), 200: (3414, 2922), 1800: (10000, 10000)}
                assert len(txt) == sizes[n][int(compact)]
    finally:
        await mem.close()

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　输出列依次是每条追加字符数、是否压缩、原始消息数、摘要长度、格式化长度、是否保留摘要标题、是否保留首问、是否保留末答。对照第 7 节的三组长度。

<a id="lab-f"></a>

### F. 模拟冷启动、断连、只读恢复和真正写回

对应[第 9.2 节](#recovery)。用 `FakeServer.connected` 控制连通性。清空本地一次模拟新实例，再清空一次检验远端结果。

<details>
<summary>展开实验 F 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import chromadb
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from core.settings import Settings

sys.path.insert(0, str(Path("tests").resolve()))
from conftest import session

async def main():
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    with tempfile.TemporaryDirectory(prefix="lesson4-") as tmp:
        with patch("mcp.knowledge_base.connect_chroma", return_value=db):
            server = FakeServer()
            r = FakeRedis(server=server, decode_responses=True)
            async with session(Settings(data_dir=Path(tmp))) as (http, rt):
                rt.memory._redis = r
                m = rt.memory
                key = m._wm_key("alice", "case")
                await m.add_turn("alice", "case", "原问题", "原回答")
                m._local_working.clear()

                async def ask(q):
                    data = {"user_id": "alice", "conv_id": "case", "message": q}
                    res = await http.post("/chat", json=data)
                    body = res.raise_for_status().json()
                    print("chat", res.status_code, body["degraded"], body["intent"],
                          "pending", len(m._local(key).pending))
                    return body

                server.connected = False
                health = (await http.get("/health")).status_code
                ready = (await http.get("/ready")).status_code
                print("health/ready", health, ready)
                assert (health, ready) == (200, 503)
                assert (await ask("申请退款"))["degraded"]
                server.connected = True
                ctx = await m.get_context("alice", "case", "退款")
                print("已合并", len(ctx.recent_messages), "远端", await r.llen(key))
                assert len(ctx.recent_messages) == 4 and await r.llen(key) == 2
                last = await ask("那多久能到账？")
                assert not last["degraded"] and last["intent"] == "billing"
                assert not m._local(key).pending
                m._local_working.clear()
                saved = await m._get_working_memory("alice", "case")
                print("清空本地后", [x.content for x in saved[::2]])
                assert [x.content for x in saved[::2]] == ["原问题", "申请退款", "那多久能到账？"]

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　断连时 `health/ready` 为 `200/503`，待确认 2 条。只读恢复后可见 4 条，远端仍为 2 条。最后能从远端读回“原问题、申请退款、那多久能到账？”三轮。

<a id="lab-g"></a>

### G. 让写事务先成功，再丢失回执

对应[第 9.3 节](#recovery)。先获取上下文，再只替换写事务的 `execute`。内部先执行原事务，随后抛出模拟错误。

<details>
<summary>展开实验 G 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
import chromadb
from fakeredis.aioredis import FakeRedis
from redis.exceptions import RedisError
from unittest.mock import patch
from memory.conversation_memory import MemoryManager

async def main():
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    mem = MemoryManager(chroma=db, local=True)
    mem._redis = r = FakeRedis(decode_responses=True)
    try:
        key = mem._wm_key("alice", "a")
        ctx = await mem.get_context("alice", "a", "退款")
        original = r.pipeline

        def ambiguous(*args, **kwargs):
            pipe = original(*args, **kwargs)
            execute = pipe.execute
            async def lose_reply():
                await execute()
                raise RedisError("模拟提交后客户端未收到成功回执")
            pipe.execute = lose_reply
            return pipe

        with patch.object(r, "pipeline", ambiguous):
            failed = await mem.add_turn("alice", "a", "问", "答", context=ctx)
        print("降级", failed, "远端", await r.llen(key), "待确认", len(mem._local(key).pending))
        assert failed and await r.llen(key) == len(mem._local(key).pending) == 2
        merged = await mem.get_context("alice", "a")
        assert len(merged.recent_messages) == 2
        await mem.add_turn("alice", "a", "再问", "再答", context=merged)
        mem._local_working.clear()
        saved = [x.content for x in await mem._get_working_memory("alice", "a")]
        print("恢复后", saved)
        assert saved == ["问", "答", "再问", "再答"]
    finally:
        await mem.close()

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　远端 2 条、本地待确认 2 条，合并后仍为 2 条。再写一轮后，最终顺序为 `问、答、再问、再答`。

<a id="lab-h"></a>

### H. 四次并发请求，以及九次优先转人工

对应[第 3 节](#lock)。给 `Pipeline.run` 加入一个短暂的异步等待，方便并发请求交错调度。第二组改用另一会话，并分别统计上下文和快照的读取次数。

<details>
<summary>展开实验 H 的 PowerShell 代码</summary>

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
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    with tempfile.TemporaryDirectory(prefix="lesson4-") as tmp:
        with patch("mcp.knowledge_base.connect_chroma", return_value=db):
            async with session(Settings(data_dir=Path(tmp))) as (http, rt):
                seen = []
                run = rt.chat.pipeline.run
                async def record(req):
                    seen.append(len(req.history))
                    await asyncio.sleep(0.01)
                    return await run(req)

                async def ask(q, conv):
                    data = {"user_id": "alice", "conv_id": conv, "message": q}
                    return (await http.post("/chat", json=data)).raise_for_status().json()

                with patch.object(rt.chat.pipeline, "run", record):
                    await asyncio.gather(*(ask(f"退款{i}", "a") for i in range(4)))
                print("进入 Pipeline 时可见历史条数", seen)
                assert seen == [0, 2, 4, 6]

                m = rt.memory
                with patch.object(m, "get_context", wraps=m.get_context) as read, \
                     patch.object(m, "_snapshot", wraps=m._snapshot) as snap:
                    replies = [await ask("紧急，转人工", "p") for _ in range(9)]
                    ids = {item["ticket_id"] for item in replies}
                    requests = {item["request_id"] for item in replies}
                    print("不同请求编号数", len(requests))
                    assert len(requests) == 9
                    print("读取上下文、读取快照、工单数", read.await_count, snap.await_count, len(ids))
                    assert read.await_count == 0 and snap.await_count == 0
                    assert len(ids) == 1 and None not in ids
                view = await m.get_context("alice", "p")
                print("消息数、是否有摘要", len(view.recent_messages), bool(view.summary))
                assert len(view.recent_messages) == 18 and not view.summary
                assert next(iter(ids)) in view.recent_messages[-1].content

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　四次进入时可见 `[0, 2, 4, 6]` 条历史。第二组采用进程内存储，9 个不同请求编号、0 次完整读取、0 次快照读取、1 个工单号，最终 18 条消息且没有摘要。

<a id="lab-i"></a>

### I. 两个实例从旧快照出发，如何保住两个写入

对应[第 9.4 节](#recovery)。共用一个模拟 Redis，创建两份独立的记忆管理器，用固定交错顺序验证写回。

<details>
<summary>展开实验 I 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
import chromadb
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from memory.conversation_memory import MemoryManager

async def main():
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    server = FakeServer()
    a, b = [MemoryManager(chroma=db, local=True) for _ in range(2)]
    for mem in (a, b):
        mem._redis = FakeRedis(server=server, decode_responses=True)
    try:
        for turns in (1, 7):
            conv = f"c{turns}"
            for i in range(1, turns + 1):
                await a.add_turn("alice", conv, f"问{i}", f"答{i}")
            left = await a.get_context("alice", conv)
            right = await b.get_context("alice", conv)
            assert len(left.recent_messages) == len(right.recent_messages) == 2 * turns
            await a.add_turn("alice", conv, "问A", "答A", context=left)
            await b.add_turn("alice", conv, "问B", "答B", context=right)
            view = await a.get_context("alice", conv)
            users = [x.content for x in view.recent_messages[::2]]
            assert "问A" not in view.summary
            print("起点", turns, "轮，最终问题", users)
            assert users == (["问1", "问A", "问B"] if turns == 1 else ["问6", "问7", "问A", "问B"])
    finally:
        await a.close()
        await b.close()

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　两种起点都保留问 A 和问 B。初始 7 轮时保留 `问6、问7、问A、问B`。把写回分支与旧版的 `[6, 7, B]` 对照，就能看到读旧快照后重建列表的风险。

<a id="practice"></a>

## 11. 断点、回归测试与面试自测

### 11.1 在 IDE 里按这个顺序单步执行

用 IDE 的 pytest 调试功能运行 [`test_end_to_end_retrieval_and_metrics`](../tests/test_api_models.py#L102)。这条测试在退款前先说了一次“你好”，因此追问前有 **4 条**消息。若想与第 1 节完全相同，直接运行实验 A。需要进入 Redis 分支时改用 [`test_redis_recovery_and_order`](../tests/test_memory_fallback.py#L9) 或[压缩测试](../tests/test_memory_fallback.py#L37)。

| 断点 | 观察表达式或变量 | 应该解释什么 |
|---|---|---|
| [`chat`](../api/main.py#L164) | `name`、`conv`、`request.state.request_id` | 哪两个值决定记忆属于谁 |
| [`answer`](../api/service.py#L205) | `hash((req.user_id, req.conv_id)) % len(self._locks)` | 同会话为何等待同一把锁 |
| [`_turn`](../api/service.py#L252) | `priority` | 是否进入普通读取分支 |
| [`_snapshot`](../memory/conversation_memory.py#L215) | `rows`、`stored`、`cached.pending` | 哪些是远端已确认内容，哪些要合并 |
| [`get_context`](../memory/conversation_memory.py#L526) | `recent`、`summary`、`history`、`profiles` | 并发结果分别来自哪里 |
| [`_turn`](../api/service.py#L281) | `req.message`、`req.history`、`req.context` | 当前问题是否已经混进历史 |
| [`Pipeline.run`](../api/service.py#L122) | `previous`、`query` | 实际检索词和原话有何差别 |
| [`_commit_redis`](../memory/conversation_memory.py#L334) | `messages`、`prepared`、`additions` | 直接追加、复用摘要还是重新准备 |
| [`_extend_summary`](../memory/conversation_memory.py#L309) | `previous`、`text` | 如何更新滚动摘要 |
| [`_append`](../memory/conversation_memory.py#L297) | `cached.pending`、`incoming` | 本地副本保留哪些待确认消息 |
| [`answer`](../api/service.py#L210) | `response["degraded"]` | 本轮状态如何进入监控 |

给 `_turn` 设置条件 `req.message == "那多久能到账？"`，快速跳到第二轮。调试 Redis 压缩时在 `_commit_redis` 第 334 行用条件 `len(messages) >= self.COMPRESS_AT`。

### 11.2 一条命令运行本讲相关回归

本讲在 Windows、Python 3.11.9 下运行下面的专项选择，共 **171 项通过**，包括参数化的追问案例。`fakeredis` 版本为 2.41.0，Chroma 版本为 0.6.3。看到 Chroma 访问 Pydantic 实例 `model_fields` 的弃用警告时，可以与测试失败分开看。

~~~powershell
$tests = @(
  'tests/test_memory_fallback.py'
  'tests/test_memory_writes.py'
  'tests/test_memory_ranking.py'
  'tests/test_summary_budget.py'
  'tests/test_lightmem_archive.py'
  'tests/test_summary_deadline.py'
  'tests/test_api_models.py::test_probes_and_invalid_requests'
  'tests/test_api_models.py::test_end_to_end_retrieval_and_metrics'
  'tests/test_api_models.py::test_timeout_and_sanitized_error'
  'tests/test_api_models.py::test_demo_evaluation_read_only'
  'tests/test_provider.py::test_permissions_and_model_tool_round_trip'
  'tests/test_provider.py::test_live_pipeline_includes_skill_history_and_rag'
  'tests/test_provider.py::test_priority_handoff_avoids_model_and_retrieval_even_on_long_sessions'
  'tests/test_intent_recognizer.py::test_context_aware_cache_and_fused_confidence'
  'tests/test_intent_recognizer.py::test_no_implicit_handoff'
  'tests/test_intent_recognizer.py::test_unrelated_turn_cannot_inherit_escalation'
)
.\.venv-win\Scripts\python.exe -X utf8 -m pytest -q --tb=short -W default @tests
~~~

| 要验证的行为 | 测试入口 |
|---|---|
| 相同时间戳、重试和确认丢失 | [两层存储矩阵及故障注入](../tests/test_memory_writes.py) |
| 摘要成本与反例 | [输入选择及回退](../tests/test_summary_budget.py) · [三轮独立计分](../tests/test_lightmem_archive.py) · [摘要超时](../tests/test_summary_deadline.py) |
| Redis 顺序恢复、摘要 TTL、坏行跳过 | [恢复顺序](../tests/test_memory_fallback.py#L9) · [压缩与隔离](../tests/test_memory_fallback.py#L37) |
| 并发串行、访客会话、容量淘汰 | [同会话并发](../tests/test_memory_fallback.py#L64) · [访客与容量](../tests/test_memory_fallback.py#L88) |
| 冷启动与远端历史合并、丢失回执 | [冷启动](../tests/test_memory_fallback.py#L104) · [回执丢失](../tests/test_memory_fallback.py#L123) |
| 存活和就绪、超时、回答与监控 | [探针](../tests/test_api_models.py#L32) · [超时](../tests/test_api_models.py#L221) · [退款追问](../tests/test_api_models.py#L102) |
| 令牌身份、生成请求中的历史、优先转人工 | [身份和工具](../tests/test_provider.py#L150) · [模拟模型与画像](../tests/test_provider.py#L193) · [长会话转人工](../tests/test_provider.py#L322) |
| 相同追问更换历史、避免继承升级意图 | [分类缓存](../tests/test_intent_recognizer.py#L13) · [主题与升级](../tests/test_intent_recognizer.py#L61) · [无关追问](../tests/test_intent_recognizer.py#L66) |
| 评测隔离 | [demo 评测只读](../tests/test_api_models.py#L243) |
| 写回冲突与引用校验 | [交错、冲突和回执](../tests/test_memory_writes.py) · [时间选择、归属、拒答和工具限制](../tests/test_memory_ranking.py) |

**测试边界**　[`/eval/run` 的多轮评测](../evaluation/evaluator.py#L371) 在用例内部维护 `history` 并调用 [`Pipeline`](../api/service.py#L429)。它没有经过 `ChatService.answer` 的锁、Redis 读写和后台画像任务。评测用例通过不能代替上面这些存储测试。

要核对真实服务的演练方法，读 [`scripts/check_stack.py`](../scripts/check_stack.py#L94) 和[仓库已有的 Compose 演练记录](REVIEW.md#L60)。该脚本会写入测试数据、重启应用，并分别停止和恢复 Redis、Chroma，只适用于独立测试栈。本讲的九个实验采用进程内依赖，没有重新执行该脚本，也没有访问真实模型供应商。

### 11.3 一分钟讲给面试官听

> 我先用两轮退款追问区分短历史和知识库，再用跨会话偏好检查长期记忆。时间重选能找回最新事实，但旧的客服回答要求手册引用，还是答不出来。我给本人低风险回忆单独做了只读路径，服务端核对记录编号和原文，政策和工单仍走原流程。另一个问题是两个实例压缩时会互相覆盖。我把摘要生成移到 Redis 事务外，提交前再监视和核对原文前缀，16 组交错都保住了写入。它解决了已测的丢轮问题，跨实例生成先后仍需额外机制。

介绍自己负责的工作时，按实际贡献取舍。若只演示一个性能数字，先说明量的是原始消息条数、文本字符、token、延迟还是费用。第 7 节只测了前两项。

### 11.4 合上源码后试着回答

<details>
<summary>1. 续聊时客户端需要保存 request_id 还是 conv_id？</summary>

保存 `conv_id`，同时沿用同一身份。`request_id` 只追踪一次请求。匿名用户又会从 `conv_id` 派生访客身份。

</details>

<details>
<summary>2. 为什么 Redis 列表的第一条是助手回复，提示词却先出现用户问题？</summary>

`LPUSH` 依次把问和答插到表头，后传入的答排在最前。读取时 `_decode` 对行做反转，重新得到问、答的时间顺序。

</details>

<details>
<summary>3. 第 8 轮刚写完，工作记忆有几条？第 8 轮生成时已经用到新摘要了吗？</summary>

正常两条一轮、允许压缩且存储可用时，写完剩最后 6 条原文。第 8 轮回答先生成，摘要在写回期间才产生。

</details>

<details>
<summary>4. 用户开了新会话，Chroma 找到旧退款摘要，为什么检索词还是只有“那多久能到账”？</summary>

补全函数读取 `req.history` 中可用的上一问。新会话可能有情景片段，却没有可用于补全的近期消息。Live 普通问题会过滤情景片段，本人回忆走另一条只读路径。

</details>

<details>
<summary>5. 已经有 Redis 事务，为什么还需要会话锁？</summary>

从读到生成再到写入横跨多次等待。实例内锁让第二轮在读取前等第一轮写完。两个实例仍可能根据相同旧快照生成，写回时用 `WATCH` 检查列表与摘要是否变化。冲突重试不会重新执行 Agent。

</details>

<details>
<summary>6. Redis 恢复了，为什么暂时还查不到断连期间的消息？</summary>

合并发生在读路径的内存列表里。直到该会话下一次成功写入，待确认记录才随新消息一起进入 Redis。只检查 `/ready` 不触发补写。

</details>

<details>
<summary>7. 只见 degraded=false，能证明画像和情景记忆都正常吗？</summary>

不能。读取情景和画像各有异常回退，归档也可能只记录警告。要分别观察各段是否命中、是否异常，以及本轮是否有权限和条件读取它们。

</details>

<details>
<summary>8. 如何当场证明数据真的写回了 Redis？</summary>

在隔离实验中先完成恢复写入，再清空本地缓存，重新从模拟远端读取并断言内容、顺序和条数。真实测试栈还可以针对该测试键检查 `LRANGE`、`TTL` 和摘要长度，做法见[恢复脚本](../scripts/check_stack.py#L120)。

</details>

**接着读 [第五讲 · 监控、动态路由与评测闭环](LEARNING_05_MONITOR_ROUTING_EVALUATION.md)**　从 [`ChatService.answer` 的 `finally`](../api/service.py#L215) 跟到 [`PerformanceMonitor.observe`](../monitor/performance_monitor.py#L186)，观察 Redis 降级怎样进入请求状态，再对照 [`EndToEndEvaluator.run`](../evaluation/evaluator.py#L281) 说明在线监控与离线评测各能发现什么。
