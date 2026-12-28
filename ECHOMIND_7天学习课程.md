# EchoMind 7 天实战学习课程

> 目标：在最多 7 天内达到“能运行、能讲清、能定位、能修改、能验证”EchoMind 的水平。允许 4～6 天提前结业，不允许把未完成内容顺延到第 8 天。

建议先用[请求全流程与优化讲解](docs/REQUEST_FLOW_OPTIMIZATION.md)里的六轮本地演示熟悉主流程，再按下文分天练习。

## 0. 结业标准与学习方法

这不是“把所有代码看一遍”的计划。结业时你需要独立完成以下 5 项：

1. 从 `POST /chat` 开始，不看资料画出完整调用链。
2. 解释意图识别、Agent 路由、RAG、记忆、Skills、监控和评测各自解决什么问题。
3. 启动项目，并用接口验证普通咨询、技术问题、账单问题、复合问题和转人工。
4. 完成一个小改动，例如新增意图、Agent、Skill、知识文档或评测用例。
5. 用日志、`/monitor` 和 `/eval/run` 证明改动没有明显破坏系统。

### 每天固定节奏（建议 3.5～4 小时）

- 20 分钟：闭卷复述昨天内容。
- 60 分钟：按课程阅读指定代码，只追主调用链。
- 90 分钟：动手实验。
- 40 分钟：完成当天产物和验收题。
- 20 分钟：把不懂的问题写进“问题清单”，当天只解决最高优先级的 3 个。

如果每天只能投入 2 小时，保留“必读代码、动手实验、验收”，跳过扩展题。

### 提前结业规则

- 第 4 天结束后，如果能完成结业标准 1～3，可把第 5、6 天合并，第 7 天做结业项目，最短 6 天。
- 第 3 天结束后，如果你已经熟悉 FastAPI、asyncio、Redis、向量数据库和 Docker，可将第 4～6 天压成一天，最短 5 天。
- 如果你本来就做过生产级 LLM Agent 项目，可在第 1 天完成运行与主链，第 2 天完成核心算法，第 3 天完成可靠性，第 4 天完成结业项目，最短 4 天。
- 任何压缩都必须通过当天验收；不能仅因“看完了”而跳过。

---

## 1. 项目地图：先建立一个正确的心智模型

EchoMind 是一个基于 FastAPI 的多 Agent 智能客服后端。一次业务请求的主链是：

```text
POST /chat
  → ChatService.answer()    限制超时，同一会话在同一实例内串行
  → ChatService._turn()     先判断优先级，普通请求调用 memory.get_context()
  → Pipeline.run()
      → IntentRecognizer.recognize()          识别主意图与紧急度
      → MCPToolManager.search_with_rewrite()  按需检索知识库
      → AgentOrchestrator.run()               优先升级、工单查询、多 Agent 协作或单路回答
      → 合并降级状态，处理拒绝转人工的表达
  → TicketStore.register()  仅在最终升级时登记或复用工单
  → MemoryManager.add_turn() 写入本轮问答，满足条件时异步更新画像
  → ChatResponse
```

### 模块职责速查

| 模块 | 主要职责 | 学习时要回答的问题 |
|---|---|---|
| `api/main.py` | 生命周期、HTTP 接口和依赖注入 | HTTP 请求在哪进入服务层？ |
| `api/service.py` | 运行资源组装、会话、分类、检索和工单写入 | 谁在调用编排器前后处理业务？ |
| `core/intent_recognizer.py` | 优先规则、短追问、可选模型、字符向量与缓存 | 模型失败时怎么选主意图？ |
| `agents/agent_orchestrator.py` | Agent 池、路由、并行、降级、升级 | 一条消息最终由谁处理？ |
| `core/skill_loader.py` | 发现、解析、匹配、热加载 Skill | 业务规则如何不改 Python 就生效？ |
| `mcp/knowledge_base.py` | 文档切块、ChromaDB 写入与检索 | 业务事实从哪里来？ |
| `mcp/tool_manager.py` | 缓存、校验、超时、熔断、降级、改写、重排 | 外部工具失败时系统怎么活下来？ |
| `memory/conversation_memory.py` | Redis 工作记忆、Chroma 情景记忆和用户画像 | 多轮对话如何保留上下文？ |
| `monitor/performance_monitor.py` | 指标、异常、告警、路由惩罚 | 在线表现如何反过来影响路由？ |
| `evaluation/evaluator.py` | 意图指标、LLM-as-Judge、基线、回归 | 如何证明回答质量没有退化？ |
| `docker-compose.yml` | API、Redis、ChromaDB、Prometheus、Nginx | 完整系统由哪些进程组成？ |

要特别区分两个容易混淆的概念：

- 知识库保存“事实”：退款多久、配送规则、故障文档。
- Skill 保存“做法”：先问什么、不能承诺什么、何时转人工。

---

# 第 1 天：跑起来，并读懂 `/chat` 主链

## 今日目标

今天结束时，你应能启动系统、调用接口，并用自己的话讲清一次请求从进入到返回的 8 个步骤。

## 必读代码

按顺序读，不要从第一行漫无目的地往下翻：

1. `api/main.py` 的 `lifespan()`：组件如何初始化。
2. `ChatRequest`、`ChatResponse`：API 契约。
3. `chat()`：主链路。
4. [`api/service.py` 中的 `Pipeline.run()`](api/service.py#L63) 决定是否检索以及如何补全追问。
5. 文件中所有 `@app.get`、`@app.post`：系统外部能力清单。

## 课程 1：FastAPI 生命周期就是“装配中心”

对照 [第一讲](docs/LEARNING_01_STARTUP_REQUEST_ORCHESTRATOR.md) 阅读 `lifespan()`。它在启动时进入 `Runtime.open()`，组装编排器、Skills、记忆、工单、工具、知识库和监控。评测时由 `Runtime.evaluator()` 单独创建评测用的编排器和工具管理器。

普通对话先读记忆，再识别意图、按需检索、执行编排，最后写入本轮问答。明确转人工和工单查询会跳过普通上下文读取与知识检索。

live 模式开启画像功能且满足任务数等条件时，`ChatService._turn()` 用 `asyncio.create_task(self._profile(user, conv))` 异步更新画像。立即查询画像可能还看不到最新结果。

## 动手实验

### A. 静态体检（不需要 API Key）

```powershell
python -m compileall api agents core mcp memory monitor evaluation
```

再输出所有接口：

```powershell
Select-String -Path api\main.py -Pattern '@app\.(get|post|patch)'
```

### B. 推荐启动方式：Docker Compose 全栈

第 1、2 天用 demo 即可，无需模型密钥。下面的命令使用示例配置和独立项目名，默认当前终端没有其他同名环境变量覆盖示例配置。若只想运行分类实验，可直接看 [第二讲的离线实验](docs/LEARNING_02_INTENT_RECOGNIZER.md)。

```powershell
docker compose --env-file .env.example -p echomindreview up -d --build --wait
docker compose --env-file .env.example -p echomindreview ps
docker compose --env-file .env.example -p echomindreview logs --tail 100 echomind
```

服务正常后访问：

- Swagger：`http://localhost:8000/docs`
- 健康检查：`http://localhost:8000/health`
- Nginx 入口使用 `http://127.0.0.1:8080/health`

Windows PowerShell 调用示例：

```powershell
Invoke-RestMethod -Method Get -Uri 'http://localhost:8000/health'

$body = @{
  message = '你好，我想了解退款政策'
  user_id = 'student_01'
  conv_id = 'lesson_day1'
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
  -Uri 'http://localhost:8000/chat' `
  -ContentType 'application/json; charset=utf-8' `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
```

## 今日产物

在纸上或自己的学习笔记中画出 `/chat` 时序图，至少包含：API、Memory、Knowledge/Tool、Orchestrator、Intent、Agent、Skill、LLM。

## 验收

不看代码回答：

1. `conv_id` 不传时发生什么？
2. 为什么画像更新不会增加主要响应延迟？
3. 纯“你好”会不会查知识库？依据在哪里？
4. `knowledge_used` 表示什么？
5. 服务返回 503 时，第一处应检查什么？

完成标准为 5 题至少答对 4 题，成功访问 `/health` 并用 demo 走通一次 `/chat`。

---

# 第 2 天：意图识别、Agent 路由与 Skills

## 今日目标

能预测一条消息会落到哪个 Agent，何时并行、何时降级、何时升级，并理解 Skill 如何进入 system prompt。

## 必读代码

1. 参照 [第二讲](docs/LEARNING_02_INTENT_RECOGNIZER.md) 阅读 `core/intent_recognizer.py` 的 `priority_intent()`、`recognize()`、`_vote_with_confidence()` 和 `_urgency()`。
2. `agents/agent_orchestrator.py`：`run()`、`_route()`、`_collaboration_targets()`、`_execute()`。
3. `BaseAgent._build_system_prompt()`。
4. `core/skill_loader.py`：`Skill.matches()`、`SkillManager.prompt_for()`。
5. `skills/*/SKILL.md` 的 front matter 与正文。

## 课程 2：一次路由决策分三层

1. `ChatService` 先判断是否需要读取历史。`recognize()` 查缓存，未命中时先匹配优先规则。已有工单的明确查询优先于句中的“紧急”和“转人工”。
2. 普通消息依次执行规则与追问补全、可选模型分类、字符模板匹配。模型结果有效时，`_vote_with_confidence()` 按模型 0.7、字符向量 0.2、规则 0.1 累加同类别分数。demo 或模型失败时优先使用达标规则，其次考虑字符向量。
3. `AgentOrchestrator.run()` 先处理升级与工单查询。技术和账单复合问题可并发调用两个 Agent。普通单路请求的专属 Agent 执行失败时可回退到 `GeneralAgent`。

编排器返回升级建议后，`Pipeline` 还会检查用户是否拒绝自动转人工。只有最终 `escalated=True` 时，`ChatService._turn()` 才调用 `TicketStore.register()` 登记或复用 SQLite 活动工单。

Skill 的匹配条件是：启用、Agent 类型匹配、关键词匹配。命中后，正文被拼到 Agent 的 system prompt；修改文件后可通过 `/skills/reload` 热加载。

## 动手实验

依次发送以下 5 条消息，记录 `intent`、`agent_type`、`escalated`：

| 消息 | 预期观察 |
|---|---|
| `你好` | general，通常不使用知识库 |
| `应用登录一直报 401` | technical |
| `为什么重复扣款了，我要退款` | billing |
| `登录报错 401，而且重复扣款了` | technical + billing 并行，响应中有分段 |
| `非常紧急，马上转人工` | escalation、critical、工单号和 create_ticket 记录 |

查看 Skill：

```powershell
Invoke-RestMethod -Method Get -Uri 'http://localhost:8000/skills' | ConvertTo-Json -Depth 6
```

打开 `skills/technical_support/SKILL.md`，找到关键词和适用 Agent。临时加入一个无风险的测试关键词，调用热加载并验证；实验后手动恢复该行，避免把学习痕迹混入业务规则。

```powershell
Invoke-RestMethod -Method Post -Uri 'http://localhost:8000/skills/reload'
```

## 代码推演题

假设 TechnicalAgent 调用失败：

```text
_execute(TECHNICAL)
  → technical.handle() 返回 success=False
  → 选择 GeneralAgent
  → general.handle()
  → 返回 general 的 AgentResponse
```

请继续思考：如果 GeneralAgent 也失败，HTTP 是否一定是 500？结合 `BaseAgent.handle()` 和 `chat()` 回答。

## 今日产物

做一张“输入 → 意图 → Agent → Skill → 是否升级”的 8 条测试表，至少包含普通、技术、账单、账户、复合、投诉、寒暄和无法分类场景。

## 验收

通过条件：随机给出 5 条客服消息，你能预测路由并指到代码依据；能解释“Skill 与知识库”的区别；能说出并行、降级、升级的触发点。

---

# 第 3 天：RAG 知识库与工具可靠性

配套 [第三讲 · 从退款追问读懂 RAG、混合检索与工具管理器](docs/LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md)。先跟一次请求，再用[七个离线实验](docs/LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md#labs)验证缓存、熔断、排序与降级。

## 今日目标

能解释一条查询如何从原句变成 Top-K 结果，理解缓存、超时、参数校验、熔断、fallback 的顺序。

## 必读代码

1. `mcp/knowledge_base.py`：`add_documents()`、`search()`、`_chunk_text()`。
2. `mcp/tool_manager.py`：`call()`、`search_with_rewrite()`、`_rerank()`。
3. 从 `api/service.py` 的 `Pipeline.run()` 进入检索，对照 `api/main.py` 中的 `/search` 和 `/knowledge/*`。
4. `data/demo_docs/sample_knowledge.json` 与 `troubleshooting.md`。

## 课程 3：RAG 的目标不是“让模型知道更多”，而是让回答有业务依据

知识文档导入后先切块，再写入 Chroma 和本进程的 SQLite FTS5 索引。demo 使用 `knowledge_base_ngram_v1` 集合，live 使用 `knowledge_base` 集合。空库启动时会载入 [六篇内置文档](mcp/knowledge_base.py#L319)。

```text
原始查询
  → demo 使用原查询，live 可生成附加子查询
  → asyncio.gather 调度各路召回
  → 每个子查询内依次执行向量召回和 FTS5 召回
  → 按操作和词项过滤，加权倒数排名融合，标题匹配加分
  → 过滤不可用结果与不匹配的操作，按 id 或标题和正文去重
  → 按分数排序，有模型且候选数超过 top_k 时尝试重排
  → Top-K 写入 req.knowledge
  → Agent 基于检索结果和会话上下文组织回复
```

`MCPToolManager.call()` 先检查工具和参数。可缓存的请求按键加锁并读缓存。未命中时再检查熔断器、限时执行工具，满足条件后写缓存。`search_with_rewrite()` 在合并候选后单独处理重排。

注意：向量相似并不等于对回答最有用，所以项目在召回后加入 LLM 重排。代价是额外延迟和 token 成本。

## 动手实验

查看知识库片段数：

```powershell
Invoke-RestMethod -Method Get -Uri 'http://localhost:8000/knowledge/stats'
```

默认推荐使用[第三讲实验 B](docs/LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md#lab-b) 在临时集合验证导入和去重。以下接口实验会把一条测试文档写入当前演示库，适合在独立的练习环境执行。

```powershell
$doc = @{
  documents = @(
    @{
      title = '学生测试退款规则'
      content = '课程测试订单 T-LEARN 审核通过后 2 个工作日到账。该规则仅用于学习实验。'
    }
  )
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post `
  -Uri 'http://localhost:8000/knowledge/add' `
  -ContentType 'application/json; charset=utf-8' `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($doc))
```

分别调用 `/search` 和 `/chat`：

```powershell
$question = 'T-LEARN退款多久到账'
$query = [Uri]::EscapeDataString($question)
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/search?query=$query&top_k=3"
$chat = @{ message = $question } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/chat' `
  -ContentType 'application/json; charset=utf-8' `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($chat))
```

对比两者：`/search` 展示检索结果；`/chat` 把结果作为背景交给 Agent 生成自然语言回复。

## 故障推演

不必真的破坏服务，沿代码回答：

1. 重写 LLM 失败后是否还能搜？
2. 重排 LLM 失败后返回什么顺序？
3. 向量候选为空和 Chroma 查询直接抛异常时，FTS5 各能做什么？对照[故障实验](docs/LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md#lab-g)。
4. 同一查询为什么第二次可能更快？
5. 参数缺少 `query` 时错误在哪里产生？

## 今日产物

画出“正常检索链”和“ChromaDB 失败链”两条流程，并标出每个降级点。

## 验收

通过条件：能从 `search_with_rewrite()` 口述到 `_rerank()`；成功导入并检索测试知识；能说明召回与重排的区别。

---

# 第 4 天 · 三层记忆与多轮对话

配套 [第四讲 · Redis、多层记忆与上下文管理](docs/LEARNING_04_REDIS_MEMORY_CONTEXT.md)。先跟两轮退款对话，再从[九个离线实验](docs/LEARNING_04_REDIS_MEMORY_CONTEXT.md#labs)里选做压缩、画像、断连和并发实验。

## 今日目标

解释“那多久能到账？”怎样找回上一轮主题，画出一次请求里的读写顺序，并说清会话与用户两个范围各自能读到什么。

## 必读代码

1. [`chat`](api/main.py#L151) 解析身份与会话编号，[`ChatService.answer`](api/service.py#L194) 等待会话锁。
2. [`_turn`](api/service.py#L244) 判断优先路径，普通请求调用 [`get_context`](memory/conversation_memory.py#L518)。
3. [`_snapshot`](memory/conversation_memory.py#L206)、[`_search_episodic`](memory/conversation_memory.py#L434) 与 [`_get_profile`](memory/conversation_memory.py#L475) 读取记忆。
4. 比较 [`to_prompt_text`](memory/conversation_memory.py#L60) 的完整视图和 [`_attach_history`](api/service.py#L224) 的 Live 用途筛选。结合 [`Pipeline.run`](api/service.py#L63) 区分 `req.history`、`req.context`、`req.knowledge` 和 `req.recall_records`。
5. [`add_turn`](memory/conversation_memory.py#L239) 写入问答，[`_commit_redis`](memory/conversation_memory.py#L312) 在摘要生成后核对原文前缀，写回成功后由 [`_archive`](memory/conversation_memory.py#L412) 保存本批摘要，[`update_profile`](memory/conversation_memory.py#L487) 按需后台运行。

## 课程 4 · 三层记忆的读写范围

| 层次 | 存储与内容 | 读取范围 |
|---|---|---|
| 工作记忆 | Redis 列表与摘要键，未配置时使用进程内存储 | 用户和会话同时匹配 |
| 情景记忆 | Chroma 的 `episodic` 集合保存每批旧消息的摘要 | 按用户过滤，默认从至多 24 个候选中选取最多 3 段，可跨会话 |
| 用户画像 | Chroma 的 `user_profile` 集合保存明确偏好，默认关闭 | 按用户 ID 取值，live 满足调度条件时自动更新 |

demo 的 Chroma 集合名带 `_ngram_v1` 后缀。普通会话每轮写两条，首次达到 16 条时归档前 10 条，保留最近 6 条原文。demo 取截断文本，live 可调用模型总结。工作记忆保存滚动摘要，Chroma 单独保存本批摘要。优先请求禁用压缩，Redis 读取失败时也会先走本地暂存。

## 动手实验

1. [实验 A](docs/LEARNING_04_REDIS_MEMORY_CONTEXT.md#lab-a) 用同一用户、同一会话问“申请退款”和“那多久能到账？”，分别换用户、换会话，比较实际检索词。
2. [实验 C](docs/LEARNING_04_REDIS_MEMORY_CONTEXT.md#lab-c) 连续写入 13 轮，记录第 7、8、13 轮的消息数与摘要。再比较同一用户的新会话和另一用户。
3. [实验 E](docs/LEARNING_04_REDIS_MEMORY_CONTEXT.md#lab-e) 固定八轮问答，比较压缩前后格式化记忆的长度，解释为何短对话可能更长。
4. [实验 F](docs/LEARNING_04_REDIS_MEMORY_CONTEXT.md#lab-f) 模拟 Redis 中断，区分恢复后第一次读与下一次成功写入。
5. [实验 H](docs/LEARNING_04_REDIS_MEMORY_CONTEXT.md#lab-h) 和 [实验 I](docs/LEARNING_04_REDIS_MEMORY_CONTEXT.md#lab-i) 对比单实例串行与两份旧快照交错提交。
6. 运行 `python -m scripts.verify_memory --case m07`，结合[记忆报告](docs/MEMORY_EVALUATION.md)解释为什么检索到正确值后还会拒答。再用 `python -m scripts.check_memory_writes` 核对 16 组交错提交。
7. 用 `python -m scripts.verify_lightmem --case mixed-07` 看一条“尚未选择”的反例。再用 `python -m scripts.check_summary_deadline` 对照正常、报错和卡住三种情况，解释为什么已经生成回答后依然可能超时。详见[记忆成本与可靠性](docs/LIGHTMEM_EVALUATION.md)。

运行离线实验不需要 Docker。若第 1 天已经启动独立演示栈，可以查看依赖状态。

```powershell
docker compose --env-file .env.example -p echomindreview ps redis chromadb
docker compose --env-file .env.example -p echomindreview logs --tail 50 redis chromadb
```

## 关键思考题

1. 为什么 `add_turn` 要等待完成，而画像允许稍后更新？
2. 为什么同一用户换会话后能召回旧摘要，却未必能给检索词补上上一轮主题？
3. Redis 故障期间从哪里读，何时才会把 `pending` 写回？
4. 为什么已经有 Redis 写事务，仍要限制同一会话的并发？

## 今日产物

画一张“数据对象、存储位置、写入时机、读取时机、隔离键”的表，再写出压缩前后第 8 轮的消息变化。

## 验收

闭卷讲清两轮读写顺序，能解释开关、压缩阈值与角色顺序，并能用一个复现实验说明当前多实例写入的限制。

---

# 第 5 天：监控、动态路由与评测闭环

配套 [第五讲 · 监控、动态路由与评测闭环](docs/LEARNING_05_MONITOR_ROUTING_EVALUATION.md)。先做实验 A、B、E，再用实验 C、I 解释在线反馈，最后用实验 G、H 说明 LLM Judge 和 baseline 的边界。

## 今日目标

会观察系统在线表现，会读评测报告，并理解“监控”和“评测”不是一回事。

## 必读代码

1. `monitor/performance_monitor.py`：`AnomalyDetector.record()`、`_collect()`、`_routing_penalty()`、`summary()`。
2. `AgentStats.routing_score()` 与 `AgentOrchestrator.update_routing_penalties()`。
3. `evaluation/evaluator.py`：`IntentEvaluator.evaluate()`、`LLMJudge.judge()`、`EndToEndEvaluator.run()`、`_detect_regressions()`。
4. `data/eval/baseline.json`。

## 课程 5：在线监控回答“现在稳不稳”，离线评测回答“回答好不好”

Monitor 周期性采集 Agent/工具的成功率和延迟，做阈值检查与滑动窗口 Z-score 异常检测。它把惩罚项写回 Agent 统计：

```text
latency_score = 1 / (1 + avg_ms / 1000)
base_score = success_rate × 0.7 + latency_score × 0.3
routing_score = base_score × (1 - monitor_penalty)
```

同类 Agent 有多个实例时，Orchestrator 会优先选择 `routing_score` 高的实例。

Evaluator 包含两类评估：

- 意图识别：Accuracy、Macro-F1。
- 对话质量：真实调用 Orchestrator，再由 LLM Judge 对相关性、准确性、完整性、有用性打分。

当前分数与上次结果或 baseline 比较，下降超过 5% 会被标记为回归。LLM-as-Judge 方便但不是绝对真值：模型偏差、提示词和随机性都会影响结果，生产中还应加入人工标注集和确定性测试。

## 动手实验

先制造几次真实调用，再看监控：

```powershell
Invoke-RestMethod -Method Get -Uri 'http://localhost:8000/monitor' | ConvertTo-Json -Depth 8
Invoke-WebRequest -Method Get -Uri 'http://localhost:8000/metrics' | Select-Object -ExpandProperty Content
```

运行评测：

```powershell
Invoke-RestMethod -Method Post `
  -Uri 'http://localhost:8000/eval/run' `
  -ContentType 'application/json' `
  -Body '{}'
```

记录：通过率、意图准确率、四个质量分、regressions、recommendations。判断低分来自意图、路由、知识、Skill、回复生成还是 Judge 失败。

## 今日产物

写一份不超过 300 字的“系统体检报告”，必须包含 1 个指标、1 个风险、1 个证据和 1 个建议。

## 验收

通过条件：能解释 Monitor 与 Evaluator 的差别；能手算一组 routing score 的相对高低；能从评测结果定位到可能修改的模块。

---

# 第 6 天：部署、排障与安全边界

配套 [第六讲 · Docker Compose、Nginx、健康探针与故障恢复](docs/LEARNING_06_DEPLOYMENT_NGINX_RECOVERY.md)。先跑无 Docker 探针测试，再启动独立 Compose 项目，最后做 Redis 和 Chroma 的隔离恢复演练。

## 今日目标

能独立说明五个容器的关系，掌握从入口到依赖的排障顺序，并识别项目从演示走向生产的缺口。

## 必读文件

1. `docker-compose.yml`。
2. `Dockerfile`。
3. `config/nginx/nginx.conf`。
4. `config/prometheus.yml`。
5. `.env.example`（只读键名和说明，不复制真实秘密）。

## 课程 6：部署拓扑

```text
客户端
  → Nginx 宿主机 8080 映射到容器 80
      → EchoMind/FastAPI :8000
          → Redis :6379
          → ChromaDB :8000（Compose 内网）
          → LLM API（live 模式）
  Prometheus :9090 ← 采集指标
```

推荐排障顺序：

1. 用 `docker compose --env-file .env.example -p echomindreview ps` 确认容器状态。
2. 用 `/health` 检查进程存活，用 `/ready` 确认运行时和相关存储是否就绪。
3. 用 `docker compose --env-file .env.example -p echomindreview logs echomind` 查应用错误。
4. Redis/ChromaDB 的健康与日志。
5. `.env` 键是否存在、容器内地址是否正确。
6. LLM endpoint、模型名、配额与网络。
7. Nginx 和 Prometheus 仅在核心链正常后排查。

### 当前生产化风险清单

学习时要能主动看到这些边界：

- CORS 来源取自 CORS_ALLOW_ORIGINS。Compose 已映射 ALLOWED_HOSTS、MAX_REQUEST_BYTES 和 EVAL_BASELINE_PATH，live 必须显式设置白名单。
- demo 默认不配置用户令牌，live 校验用户和管理员令牌。Nginx 入口带限流，直连应用端口会绕开该入口。
- 启用鉴权时 `/chat` 用令牌身份校验 `user_id`。企业统一身份与多租户权限需要另行设计。
- 知识上传已有管理员依赖、文件类型与大小检查，实际部署仍需确定内容审核流程。
- LLM 调用涉及成本、超时、隐私和提示注入风险。
- 转人工已写入 SQLite 工单队列，支持查询、认领、结单和审计。外部坐席系统仍需单独对接。
- LLM Judge 不能代替人工金标和确定性单元/集成测试。
- 依赖版本较固定，升级前要做兼容性和回归验证。

## 动手实验

```powershell
docker compose --env-file .env.example -p echomindreview ps
docker compose --env-file .env.example -p echomindreview logs --tail 100 echomind
docker compose --env-file .env.example -p echomindreview logs --tail 50 redis
docker compose --env-file .env.example -p echomindreview logs --tail 50 chromadb
Invoke-RestMethod -Method Get -Uri 'http://localhost:8000/health'
Invoke-RestMethod -Method Get -Uri 'http://127.0.0.1:8080/health'
```

先在独立项目运行 scripts/check_stack.py --project echomindtest --exercise-recovery，观察应用重启、Redis 停止、Chroma 停止和 Prometheus 降级指标。再做一次纸面演练，列出你会执行的 5 条只读诊断命令，并说明每条命令验证什么。

## 今日产物

写一页运行手册，覆盖启动、健康检查、日志、常用接口、停止服务和常见故障。可用 `docker compose --env-file .env.example -p echomindreview stop` 停止演示栈并保留数据。

## 验收

通过条件：闭卷画出部署拓扑；能在 10 分钟内从“接口失败”定位到应用、Redis、ChromaDB、LLM 或 Nginx 中的一层；能说出至少 5 个生产化风险。

---

# 第 7 天：结业改造与答辩

配套[第七讲](docs/LEARNING_07_CAPSTONE_LOGISTICS_DEFENSE.md)、[物流支持实施报告](docs/LEARNING_07_LOGISTICS_IMPLEMENTATION.md)和[真实模型实测](docs/SHIPPING_LIVE_VALIDATION.md)。先读基线，再通过实际响应和回归数据练习答辩。

## 今日目标

跟踪一个从识别到回归的完整改造。重点解释为什么同样能检索到两份资料，用户收到的回答却会不同。

## 结业项目复盘 · 物流支持

按以下顺序复现。

1. 用同一数据集核对查询、改址、签收争议和退款的主意图。
2. 阅读 Pipeline 和 Orchestrator，找到物流主题补充及复合路由的判断。
3. 阅读物流 Skill，核对关键词、适用 Agent、必要信息和人工核实条件。
4. 核对原有的《订单查询》《配送说明》《退款政策》能分别支持什么结论。
5. 用 10 条意图、10 组共 13 轮对话验证固定样例。
6. 调用 `/skills/reload`，验证 Skill 已加载。
7. 验证普通物流问题、信息不足、超时投诉、物流+退款复合问题。
8. 运行 `/monitor` 与 `/eval/run`，记录改造前后结果。
9. 对照第 11 轮混合退款与第 13 轮转人工的两份回答，解释为什么“请求完成”“知识召回”“评委通过”和“工单办理成功”要分别统计。

如果时间紧，可选更小项目：

- 只新增一个合规 Skill，并验证热加载。
- 为 Pipeline.run 增加更精确的跳过检索规则和对应测试。
- 为意图识别补充纠错样本与评测用例。
- 注册一个本地只读工具，验证参数校验、缓存、超时和 fallback。

## 实施纪律

每次只改一个层次，并立即验证：

```text
识别 → 路由 → Skill → 知识 → 评测
```

不要同时重构所有模块。结业项目的重点是完成闭环，不是代码量。

## 最终验收脚本

至少执行以下检查：

```powershell
python -m compileall api agents core mcp memory monitor evaluation
python -m scripts.verify_shipping
python -m pytest -q tests/test_shipping.py tests/test_openai_responses.py
docker compose --env-file .env.example -p echomindreview up -d --build --wait
docker compose --env-file .env.example -p echomindreview ps
Invoke-RestMethod -Method Get -Uri 'http://localhost:8000/health'
Invoke-RestMethod -Method Get -Uri 'http://localhost:8000/skills'
Invoke-RestMethod -Method Get -Uri 'http://localhost:8000/monitor'
Invoke-RestMethod -Method Post -Uri 'http://localhost:8000/eval/run' -ContentType 'application/json' -Body '{}'
```

再用你的新增场景调用 `/chat`。保留请求、响应、日志片段和评测摘要作为证据。

## 10 分钟答辩提纲

1. 1 分钟：EchoMind 解决什么问题。
2. 2 分钟：画 `/chat` 主调用链。
3. 2 分钟：解释意图、路由、Skills、RAG 的分工。
4. 1 分钟：解释三层记忆。
5. 1 分钟：解释监控如何影响路由、评测如何检测回归。
6. 2 分钟：演示你的改造。
7. 1 分钟：说出当前生产缺口和下一步。

## 最终评分表（100 分）

| 项目 | 分值 | 达标要求 |
|---|---:|---|
| 能运行 | 15 | 服务健康，能调用主要接口 |
| 能讲清 | 20 | 主链与模块边界准确 |
| 能定位 | 15 | 根据日志和指标定位问题层次 |
| 能修改 | 25 | 小改动完整、范围可控 |
| 能验证 | 15 | 有场景测试与评测证据 |
| 安全意识 | 10 | 不泄露 Key，能指出生产风险 |

80 分结业；90 分以上表示已经具备独立接手和继续迭代的基础。

---

## 一周总复习卡片

### 必背的 7 条链路

1. 对话从 API 进入 ChatService，按需读记忆，再经 Pipeline 识别、检索与编排，最后处理工单并写回记忆。
2. 意图识别先看缓存和优先规则，普通请求再做规则与追问补全、可选模型分类、字符匹配和投票，最后确定紧急度。
3. 编排器先处理升级与工单查询，再决定复合协作或单路执行，并按执行结果降级。
4. Skill：文件发现 → front matter 解析 → Agent/关键词匹配 → system prompt。
5. RAG：切块入库 → 查询改写 → 并行召回 → 去重 → 重排 → context。
6. 工作记忆按用户和会话读写，压缩时归档情景摘要，满足条件时另行更新用户画像。Live 普通业务回答只接受必要的追问主题和表达偏好。[权限和隐私评测](docs/PRIVACY_EVALUATION.md) 还检查了受限工具在缓存与降级之前的权限判断。
7. 质量：Monitor 在线指标 → 路由惩罚；Evaluator 离线评分 → 基线回归。

### 最容易答错的 8 个点

1. `mcp/` 在本项目中主要是本地工具治理实现，不等同于完整的远程 MCP Server 体系。
2. `/search` 是独立检索接口，`/chat` 也会按需自动检索，两者不是互斥关系。
3. Skill 规定“怎么处理”，知识库提供“事实是什么”。
4. 多 Agent 并行由复合领域检测触发，不是所有请求都并行。
5. `/chat` 成功返回 `escalated=True` 和工单号时，工单已登记或复用。是否已有人工接手需查看工单状态。
6. Monitor 主要观察运行表现，Evaluator 主要评价业务质量。
7. 画像是异步更新，短时间内可能读到旧值。
8. LLM 失败虽然有多处降级，但并不代表所有依赖故障都能保持完整业务能力。

---

## 学完后的下一步（不计入这一周）

一周后不要继续无目标地阅读。根据你的方向选一条：

- 后端方向：补单元测试、依赖注入、鉴权、限流、结构化日志和错误码。
- Agent 方向：改进意图数据集、工具选择、提示注入防护和多 Agent 结果合并。
- RAG 方向：优化切块、Embedding、元数据过滤、召回评估和引用溯源。
- 平台方向：接入真实工单、消息队列、分布式追踪、Grafana 与成本监控。
- 产品方向：建立客服场景金标集、人工复核流程和上线门禁指标。

到这里为止，你应已经“学会这个项目”，后续是在某个方向上把它做深。
