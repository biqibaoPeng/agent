# EchoMind 第一讲：启动入口、请求链路与 AgentOrchestrator

本文按代码真实执行顺序学习 EchoMind，先覆盖启动入口、运行时组装、/chat 请求链路和 AgentOrchestrator。

**建议先下四个断点。** 第一个放在 [`lifespan`](../api/main.py#L71) 看资源如何创建，第二个放在 [`ChatService._turn`](../api/service.py#L244) 看用户和会话，第三个放在 [`Pipeline.run`](../api/service.py#L63) 看问法和检索条件，第四个放在 [`AgentOrchestrator.run`](../agents/agent_orchestrator.py#L468) 看分发结果。完成回答后继续到 [`_turn` 的建单与记忆写入](../api/service.py#L283)。下文的片段只摘录与当前步骤有关的分支。

## 相关文件

- [api/main.py](../api/main.py)
- [core/settings.py](../core/settings.py)
- [api/schemas.py](../api/schemas.py)
- [api/service.py](../api/service.py)
- [agents/agent_orchestrator.py](../agents/agent_orchestrator.py)
- [tests/test_orchestrator.py](../tests/test_orchestrator.py)
- [tests/test_api_models.py](../tests/test_api_models.py)

## 1. 启动入口

常用启动命令：

~~~powershell
.\.venv-win\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
~~~

其中 api.main 表示 Python 模块，app 表示 api/main.py 末尾创建的全局应用对象。

Uvicorn 首先导入 api.main。导入文件时会执行：

~~~python
app = create_app()
~~~

需要区分两个阶段：

~~~text
导入阶段
  └── 创建 FastAPI 应用和路由

启动阶段
  └── 创建 Redis、Chroma、SQLite、Agent、监控等运行资源
~~~

应用对象创建出来时，并没有马上建立所有外部连接。真正的运行资源由 FastAPI lifespan 管理。

## 2. Settings 配置加载

入口是 [`Settings.from_env`](../core/settings.py#L115)。先确认运行模式，再读模型和存储配置。

~~~python
@classmethod
def from_env(cls):
    values = {**dotenv_values(ROOT / ".env"), **os.environ}
    mode = values.get("ECHOMIND_MODE", "demo")
~~~

Settings 负责读取运行模式、Redis、Chroma、模型、API Key、用户令牌、管理员令牌、Host 白名单和超时时间。

Demo 模式不会继承 .env 中的远程模型凭据：

~~~python
env = values if mode == "live" else os.environ
~~~

live 模式会检查模型、API Key、管理员令牌、用户令牌和 ALLOWED_HOSTS。当前支持 Anthropic Messages 和 OpenAI Responses，选型和验证方法见[物流实战](LEARNING_07_LOGISTICS_IMPLEMENTATION.md)。

## 3. create_app 和 lifespan

api/main.py 中的 create_app 负责创建 FastAPI、注册中间件、注册异常处理器和注册路由。

~~~python
def create_app(settings: Settings | None = None, *, client=None, chroma_client=None):
    settings = settings or Settings.from_env()

    app = FastAPI(
        title="EchoMind 智能客服",
        version="2.1.0",
        lifespan=lifespan,
    )
~~~

生命周期函数：

~~~python
@asynccontextmanager
async def lifespan(app):
    async with Runtime.open(settings, client, chroma_client=chroma_client) as runtime:
        app.state.runtime = runtime
        try:
            yield
        finally:
            app.state.runtime = None
~~~

真实启动顺序：

~~~text
Uvicorn 启动
  ↓
进入 lifespan
  ↓
Runtime.open(...)
  ↓
创建所有运行资源
  ↓
app.state.runtime = runtime
  ↓
开始接收请求
  ↓
关闭应用
  ↓
AsyncExitStack 按逆序释放资源
~~~

## 4. Runtime.open 组装模块

入口在 [`Runtime.open`](../api/service.py#L336)。它 在 demo 中禁用模型，在 live 中按 provider 构造共享客户端或接收调用方传入的客户端。chroma_client 可用于注入隔离测试存储。接着依次组装业务模块。

~~~python
runtime.skills = SkillManager(...)
runtime.kb = KnowledgeBase(...)
runtime.memory = MemoryManager(...)
runtime.tickets = TicketStore(...)
runtime.tools = MCPToolManager(...)
runtime.tools.register(
    knowledge_tool(runtime.kb, require_calibration=settings.retrieval_routing == "auto")
)
orch = AgentOrchestrator(...)
runtime.monitor = PerformanceMonitor(...)
runtime.chat = ChatService(...)
~~~

模块关系：

~~~text
Settings
  ↓
SkillManager、KnowledgeBase、MemoryManager、TicketStore、ToolManager
  ↓
AgentOrchestrator
  ↓
PerformanceMonitor
  ↓
ChatService
~~~

### Skills

~~~python
runtime.skills = SkillManager(
    str(settings.skills_dir),
    settings.max_skill_chars,
)
await asyncio.to_thread(runtime.skills.load)
~~~

Skills 来自 skills/*/SKILL.md，后续会拼接进 Agent 的 system prompt。

### 知识库和记忆

`KnowledgeBase` 管理知识库，`MemoryManager` 复用同一 Chroma 客户端管理情景记忆和可选画像。配置 Redis 时，工作记忆优先使用 Redis，断连后使用有容量限制的本地快照。没有配置 Redis 时，工作记忆直接保存在进程内。

### 工单

~~~python
runtime.tickets = await asyncio.to_thread(
    TicketStore,
    root / "tickets.sqlite3",
)
~~~

工单属于事务性业务数据，因此使用 SQLite 保存状态、版本和审计事件。

### 工具管理器

~~~python
runtime.tools = MCPToolManager(**config)
runtime.tools.register(
    knowledge_tool(runtime.kb, require_calibration=settings.retrieval_routing == "auto")
)
~~~

当前 MCPToolManager 是进程内工具治理层，负责参数校验、超时、缓存、熔断、调用指标和检索重排。当前仓库没有实现远程 MCP 网络传输。

### ChatService 三层边界

~~~text
ChatService
  └── 完整会话、并发控制和结果封装

Pipeline
  └── 意图识别和知识检索前处理

AgentOrchestrator
  └── Agent 路由、执行、并行和降级
~~~

## 5. /health 和 /ready

/health 只表示 HTTP 进程存活：

~~~python
@app.get("/health")
async def health():
    return {"status": "ok", "mode": settings.mode}
~~~

/ready 会检查 Runtime、Redis 和 Chroma：

~~~python
@app.get("/ready")
async def ready(runtime: Resources):
    try:
        await asyncio.wait_for(runtime.memory.ping(), timeout=3)
    except Exception as exc:
        raise HTTPException(503, "存储服务未就绪") from exc
~~~

可以这样记忆：

~~~text
health = 进程存活
ready  = 依赖服务已经准备好
~~~

## 6. /chat 请求链路

完整链路：

~~~text
HTTP 请求
  ↓
trace 中间件
  ↓
请求体校验
  ↓
用户认证
  ↓
/chat 路由
  ↓
ChatService.answer
  ↓
ChatService._turn
  ↓
Pipeline.run
  ↓
IntentRecognizer
  ↓
知识库检索
  ↓
AgentOrchestrator.run
  ↓
具体 Agent
  ↓
工单和记忆写入
  ↓
ChatResponse
~~~

### 6.1 请求追踪和安全控制

api/main.py 的 trace 中间件首先生成 request_id：

~~~python
request.state.request_id = uuid4().hex
~~~

同时检查 Content-Length。超过 MAX_REQUEST_BYTES 时返回 413。未知异常会被转换成包含 request_id 的 500 响应，不会泄露内部堆栈。

### 6.2 ChatRequest 校验

api/schemas.py 定义了 HTTP 边界模型：

~~~python
class ChatRequest(StrictInput):
    message: Message
    user_id: Identifier = "anonymous"
    conv_id: Identifier | None = None
~~~

消息去掉首尾空白后，长度必须在 1 到 4000 之间。换行、回车和制表符允许保留，其余码点小于 32 的控制字符会被拒绝。

### 6.3 身份认证

配置用户令牌时，认证函数使用 Bearer Token 和 `secrets.compare_digest`。认证成功后返回用户名，路由还会检查显式指定的 `user_id` 与令牌身份是否一致。未配置用户令牌的 demo 允许匿名访问。

### 6.4 构造 Agent Request

~~~python
conv = req.conv_id or uuid4().hex
name = principal or req.user_id
if principal and req.user_id not in ("anonymous", principal):
    raise HTTPException(403, "身份与用户不符")
if name == "anonymous":
    name = "guest:" + conv

return await runtime.chat.answer(
    AgentRequest(
        req.message,
        name,
        conv,
        request_id=request.state.request_id,
    )
)
~~~

ChatRequest 是面向 HTTP 的 Pydantic 模型。Agent Request 是面向内部编排的 dataclass 状态对象。

## 7. ChatService.answer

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

这里有两个关键设计。

第一是整轮对话的总超时，默认 45 秒，超时后路由层返回 504。[自适应条件](../core/settings.py#L49)满足时，服务从同一个时钟计算可选步骤的截止时间。在允许自适应检索的业务管道中，意图模型、改写和重排共用前 30 秒。专属 Agent 失败后的可选备用回答也不能越过这个截止时间。比如前两步已用 24 秒，重排只剩不到 6 秒。不管之前花了多久，总时限都不会重置。

第二是同会话串行化。`ChatService` 预先创建 128 个锁，通过用户和会话 ID 的哈希选择锁。同一实例内，同一会话的读写串行执行，等待锁的时间也计入超时。不同会话可能落在同一个锁上，多进程之间不会共享这些锁。

## 8. ChatService._turn

进入 [`_turn`](../api/service.py#L244) 后，先用 [`privacy.redact`](../core/privacy.py#L63) 遮盖常见的带标签凭据、电话号码和邮箱，再判断优先请求。输入中含有联系方式时，可以在断点看替换后的 `req.message`，避免把原值打到日志。

~~~python
priority = self.pipeline.orch.recognizer.priority_intent(req.message)
~~~

优先请求包括工单查询、明确转人工和紧急请求。普通请求读取记忆后，应用根据当前用途选择可用的信息。

~~~python
ctx = await self.memory.get_context(user, conv, query=req.message)
self._attach_history(req, ctx)
req.memory_degraded = ctx.degraded
~~~

进入 [`_attach_history`](../api/service.py#L224)。demo 继续使用本地短历史和格式化上下文。Live 的普通业务请求只允许必要的上一问主题和有限的表达偏好。独立新问题通常拿不到任何旧消息，`has_prior_context` 仍能阻止后续轮次被当成无历史的首问。本人偏好查询另用经过筛选的只读资料，见[第四讲](LEARNING_04_REDIS_MEMORY_CONTEXT.md#context)。

[陈述偏好](../api/service.py#L256)和询问偏好有不同的执行路径。已登录的 Live 用户启用时间检索和证据核验，且没有绑定订单工作流时，“我的常用日历视图是周视图”可以直接得到“收到。”。只匹配范围很窄的陈述，跳过业务问答，保留普通写回。“我的常用日历视图是什么”仍要凭历史记录作答。优先请求在这一步之前已经分流。

之后注入受控工单查询函数。

~~~python
async def lookup(ticket_id):
    try:
        ticket = await asyncio.to_thread(
            self.tickets.get,
            ticket_id,
            user,
        )
        return ticket["status"]
    except KeyError:
        return "未找到"

req.ticket_lookup = lookup
~~~

Agent 只能查询用户提供的工单号，不能直接访问数据库，也不能拿到其他用户的上下文。

## 9. Pipeline.run

先看 `adaptive` 和 `until`。[业务管道](../api/service.py#L66) 确认当前工作流和知识库可用后，将前一节算出的截止时间传给意图识别器。

~~~python
adaptive = (
    self.adaptive_retrieval
    and self.shipping_workflow is None
    and self.tools.routing_ready("knowledge_search")
)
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

问候、转人工、反馈、紧急请求和工单查询会跳过普通知识检索。普通问题先拼接必要的追问或物流上下文，再通过工具管理器查询知识。下面一段位于 `req.shipping_action is None` 分支内。

~~~python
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

遇到 `retrieval_direct` 时，原查询直接提供了检索候选，后续仍须生成回答和核验证据。遇到 `retrieval_provider_fallback` 时，意图服务已经失败，后续只查原问题并尝试最终回答。可选步骤耗尽时间则会出现 `retrieval_budget_*` 并标记降级。看[第三讲](LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md)可以跟踪同一次查库返回的片段如何合并。

后续进入编排器。

~~~python
result = await self.orch.run(req)
~~~

`Pipeline` 在编排前准备检索和意图，在编排后还会[检查升级原因](../api/service.py#L136)。`AgentOrchestrator` 负责选择与执行 Agent。工单是否真的写入数据库，要再看 [`ChatService._turn`](../api/service.py#L283) 的结果。

## 10. AgentOrchestrator 数据结构

文件是 agents/agent_orchestrator.py。

~~~python
class AgentType(Enum):
    GENERAL = "general"
    TECHNICAL = "technical"
    BILLING = "billing"
    ESCALATION = "escalation"
~~~

其中三类有实际 Agent 实例，`ESCALATION` 代表后端处理分支。

| Agent | 负责内容 |
|---|---|
| GENERAL | 通用客服 |
| TECHNICAL | 技术支持 |
| BILLING | 账单和退款 |
| ESCALATION | 人工升级和工单 |

单个 Agent 的结果：

~~~python
@dataclass
class AgentResponse:
    agent_type: AgentType
    content: str
    success: bool
    confidence: float = 1.0
    latency_ms: float = 0.0
    escalate: bool = False
~~~

整个编排结果：

~~~python
@dataclass
class OrchestratorResult:
    request_id: str
    response: str
    agent_type: AgentType
    intent: Optional[IntentCategory]
    escalated: bool = False
    degraded: bool = False
    reason: str = ""
    agents: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
~~~

## 11. AgentOrchestrator.run

主流程可以概括为：

~~~text
如果没有意图，先识别意图
  ↓
明确转人工或紧急，直接升级
  ↓
工单查询只读查询
  ↓
复合问题并行调用多个 Agent
  ↓
普通问题按意图路由
  ↓
专属 Agent 失败时降级到 GeneralAgent
  ↓
返回 OrchestratorResult
~~~

### 11.1 直接转人工

~~~python
if (
    req.intent == IntentCategory.ESCALATION
    or req.urgency == UrgencyLevel.CRITICAL
):
    return OrchestratorResult(
        request_id=req.request_id,
        response="已登记人工处理请求，请保留工单编号。",
        agent_type=AgentType.ESCALATION,
        intent=req.intent,
        escalated=True,
        reason=(
            "urgent"
            if req.urgency == UrgencyLevel.CRITICAL
            else "requested"
        ),
    )
~~~

这个分支不调用普通 Agent，也不依赖知识库。之后 ChatService 通过 [`TicketStore.register`](../tools/tickets.py#L75) 在事务里登记或复用当前会话的活动工单。

### 11.2 工单查询

~~~python
if "工单" in req.message and req.intent == IntentCategory.QUERY:
    return await self._ticket_query(req, t0)
~~~

核心原则是只读查询不能创建工单。带工单号时只读取状态，没有完整工单号时要求用户补充 32 位工单号。

### 11.3 复合问题

技术关键词包括崩溃、报错、error、crash、无法登录和 500 错误。账单关键词包括退款、扣款、发票、账单、支付和订阅。

例如“登录报错，而且被重复扣款”会得到：

~~~python
[
    AgentType.TECHNICAL,
    AgentType.BILLING,
]
~~~

随后并行执行：

~~~python
tasks = [
    self._execute(req, at, fallback_allowed=False)
    for at in agent_types
]
responses = await asyncio.gather(
    *tasks,
    return_exceptions=True,
)
~~~

### 11.4 普通问题路由

~~~python
_INTENT_ROUTING = {
    IntentCategory.TECHNICAL: AgentType.TECHNICAL,
    IntentCategory.BILLING: AgentType.BILLING,
    IntentCategory.ACCOUNT: AgentType.GENERAL,
    IntentCategory.ESCALATION: AgentType.ESCALATION,
}
~~~

因此 technical 路由到 TechnicalAgent，billing 路由到 BillingAgent，account 和其他意图默认路由到 GeneralAgent。

## 12. Agent 执行和降级

~~~python
agent = self._best_agent(agent_type)

if agent is None and fallback_allowed:
    agent = self._best_agent(AgentType.GENERAL)
~~~

专属 Agent 失败时：

~~~python
if (
    fallback_allowed
    and not response.success
    and agent.agent_type != AgentType.GENERAL
):
    fallback = self._best_agent(AgentType.GENERAL)
    if fallback:
        retry = await before_deadline(req.optional_retrieval_until, fallback.handle, req)
        if retry is not None:
            return retry
        req.trace.append("fallback_budget_exhausted")
~~~

流程是：

~~~text
技术 Agent 失败
  ↓
剩余时间允许时尝试 GeneralAgent
  ↓
备用回答失败或超时
  ↓
返回人工升级或不可用结果
~~~

[受控慢响应实验](../tests/test_agent_retry_budget.py)把总时限缩为 1.8 秒，备用调用的截止点为 1.2 秒。首次回答如果一直阻塞，外层依然返回 504。首次回答失败后若没有时间再次请求，`before_deadline` 直接跳过调用。如果重试已经发出，则取消本次等待。这样写回还有时间执行。取消本地等待不能保证上游也已停止计费。

**面试时把三种结果分开讲。** 如果用户主动转人工或发出最高紧急度请求，业务层登记工单。如果专属 Agent 失败而通用 Agent 成功，仍可返回答案，`degraded=true`。如果所有回答尝试都失败，旧的 `full` 路径可能因 `reason="failed"` 自动建单。自适应启用且未绑定订单工作流时，当前服务会清除这类升级和未获采纳的来源，返回 `answer_unavailable`，并允许用户稍后重试。部分协作成功和模型给出的升级建议还要单独看 `run_parallel` 与 `declined_handoff`。可用 [503 故障测试](../tests/test_retrieval_deadline.py) 比较响应与 SQLite 中的实际行数。

## 13. BaseAgent、Demo 和 live

GeneralAgent、TechnicalAgent 和 BillingAgent 都继承 BaseAgent。BaseAgent.handle 统一负责调用、空响应检查、延迟统计、异常捕获和升级判断。

Demo 模式下 client 为 None，Agent 根据意图和知识结果生成确定性回答：

~~~python
if req.intent == IntentCategory.GREETING:
    return "您好！请告诉我您遇到的订单、技术或账单问题。"
~~~

live 模式下才会调用：

~~~python
resp = await self._client.messages.create(**params)
~~~

这样测试和演示不依赖真实模型，结果更稳定。

## 14. 受控工单工具

先看[回执生成器](../core/handoff.py#L12)和 [AgentOrchestrator._ticket_query](../agents/agent_orchestrator.py#L544)。同一个查询意图有三条分支。

1. 对整行 `查询工单 <编号>`，后端直接执行 [ChatService 绑定的读取函数](../api/service.py#L267)，用真实用户身份和唯一编号查 SQLite。成功时追踪为 `intent → ticket_status`，`agents` 为空，模型调用为零。
2. 对“请问工单〈编号〉的进度如何”这类自然语言，Live 模式仍会把只读的 [ticket_status 工具](../agents/agent_orchestrator.py#L254)交给模型。函数参数只准使用本轮给出的那个编号。后端再次检查工具名、字段集合和编号。工具失败时尝试查库，标记 `ticket_lookup_fallback` 与降级。
3. 编号缺失或一次出现多个编号时，请用户补充一个完整编号，不读任何工单。

两条读取路径都受服务端身份约束。另一位用户和未知的工单号得到相同的“未找到”。对照[连续客服对话](SUPPORT_JOURNEY.md)时，别只看 HTTP 200，注意是否降级、有无成功执行的 Agent 和模型调用次数。

## 15. Agent 统计和动态路由

AgentStats 保存总次数、成功次数、总延迟和监控惩罚：

~~~python
latency_score = 1.0 / (1.0 + self.avg_ms / 1000)
base_score = (
    self.success_rate * 0.7
    + latency_score * 0.3
)
return base_score * max(
    0.0,
    1.0 - self.monitor_penalty,
)
~~~

当前默认每类只有一个实例，所以动态性能路由主要是扩展能力。未来有多个同类 Agent 实例时，可以根据在线成功率和延迟选择更好的实例。

## 16. 两个完整请求例子

### 复合问题

用户发送“登录报错，而且被重复扣款”时：

~~~text
1. /chat 接收请求
2. 生成 request_id
3. ChatRequest 校验通过
4. 读取会话记忆
5. 得到一个主意图，可能为 technical 或 billing
6. 检索知识库
7. 发现技术和账单两个领域
8. 并行调用 TechnicalAgent 和 BillingAgent
9. 合并回答
10. 写入记忆并记录 trace
11. 返回 agents=["technical", "billing"]
~~~

### 紧急转人工

用户发送“紧急，应用报错还扣款，转人工”时：

~~~text
1. priority_intent 判断为高优先级
2. 不读取普通历史上下文
3. 不访问知识库
4. 识别为 escalation 或 critical
5. Orchestrator 直接返回 escalated=True
6. ChatService 登记或复用活动工单
7. 返回工单号并写入记忆
~~~

## 17. 测试证据

建议用同一组问题查看 [Live 控制记录](evidence/routing/controls.json)。用户明确转人工时两组都直接建单，不发送模型请求。用户第一次问退款审核时，可以直取。紧接着追问“那审核通过后呢？”时要从历史补全主题，再走完整检索。两组都由 `evidence_supported` 标记通过引用核验，追问的 `sources` 包含《退款政策》。

tests/test_orchestrator.py 验证专属 Agent 失败后会降级到 GeneralAgent，也验证技术和账单复合问题会并行执行。

tests/test_api_models.py 验证 /chat、退款追问、复合路由、知识来源、Prometheus Metrics、并发建单、版本冲突、用户隔离和工单查询只读。

可以单独运行本讲相关测试：

~~~powershell
.\.venv-win\Scripts\python.exe -m pytest -q tests/test_orchestrator.py tests/test_api_models.py
~~~

## 18. 面试表达模板

> 项目使用 FastAPI 作为 HTTP 入口。应用启动时通过 lifespan 创建 Runtime，统一组装 Skills、知识库、会话记忆、工单存储、工具管理器、AgentOrchestrator 和监控模块。
>
> 请求进入 /chat 后，先经过请求 ID、大小限制、鉴权和 Pydantic 校验。随后 ChatService 对同一会话加分片锁，并读取会话记忆。Pipeline 先完成意图识别和知识库检索，再把带有意图、上下文、检索结果和受控工具函数的 Request 交给 AgentOrchestrator。
>
> Orchestrator 先处理明确转人工、紧急请求和工单查询，再根据意图路由到技术、账单或通用 Agent。复合问题会通过 asyncio.gather 并行调用多个 Agent。专属 Agent 失败时降级到通用 Agent，最终结果会写回记忆、创建必要的工单，并通过 trace 和 Prometheus 记录执行过程。

## 19. 小练习

建议不看代码，先口头回答：

1. api.main:app 被 Uvicorn 加载时，Runtime 是否已经创建？
2. /health 和 /ready 的差别是什么？
3. 为什么 ChatService 需要对同一会话加锁？
4. Pipeline 为什么在 AgentOrchestrator 之前执行？
5. 紧急转人工时，为什么不先检索知识库？
6. 复合问题如何同时调用技术 Agent 和账单 Agent？
7. 技术 Agent 失败时，系统如何保证还能返回结果？
8. 为什么工单查询不能直接把数据库查询能力交给模型？
9. ChatRequest 和内部 Request 为什么要分成两个对象？
10. 当前 Agent 池默认有几个实例，性能路由什么时候才真正产生效果？

继续阅读 [第二讲 · 跟着一句追问读懂 IntentRecognizer](LEARNING_02_INTENT_RECOGNIZER.md)。从“申请退款”后的“那多久能到账？”开始，跟踪优先规则、历史补全、模型分类、字符向量、缓存和降级。
