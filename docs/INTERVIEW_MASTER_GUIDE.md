# EchoMind 后端与 Agent 面试主讲稿

这份文档用于准备后端开发和 Agent 开发岗位面试。文中区分离线回归、真实模型网关、公开数据集与隔离订单工具。各阶段的通过条件、失败实验和可回退版本见[模块验收记录](MODULE_OPTIMIZATION_PROGRESS.md)。

## 一句话定位

EchoMind 是一个客服场景的后端 Agent 服务。它把 HTTP 接口、意图识别、RAG 检索、多 Agent 路由、会话记忆、工单一致性、故障降级、监控和离线评测串成了一条完整链路。

面试时可以沿着一条请求说明模型负责哪些判断、后端如何限制工具动作，以及怎样证明回答和最终状态都符合预期。

## 简历写法

### 推荐项目名称

EchoMind 智能客服后端与多 Agent 编排系统

### 推荐简历描述

- 基于 FastAPI 构建客服后端，设计请求追踪、输入校验、鉴权、健康检查、统一错误处理和 OpenAPI 接口。
- 设计规则、字符向量和可选模型的三路意图融合，支持技术、账单、通用 Agent 路由，以及复合问题并行协作。
- 构建 ChromaDB 加 SQLite FTS5 的混合检索链路，加入查询改写、操作约束过滤、缓存、熔断和降级。
- 使用 Redis 保存工作记忆，SQLite 事务、唯一索引和乐观锁保证活动工单幂等和状态转换一致性。
- 通过 Prometheus、Agent 运行指标、工具指标和滑动窗口异常检测形成监控反馈闭环。
- 接入物流 Skill，基于 τ-bench 的状态回放方法核对订单、工单及操作顺序。在 20 道隔离任务上，每题运行 3 次，接入订单工具后严格 `pass^3` 从 30% 提升到 100%，模型请求减少 44%。
- 为 RAG 作答增加证据充分性判断和原文校验。AbstentionBench 的 SQuAD 2.0 快速子集 100 题，拒答判断准确率从 79% 提升到 88%，将格式降级判为失败后为 87%，可答题词元 F1 保持 90.97%。

简历篇幅有限时，后端岗位优先保留工单、故障恢复和副作用验证，Agent 岗位优先保留检索、证据充分性和工具评测。建议只选择能现场解释分母和失败例的指标。

### 不建议写进简历的表述

- 不要写“实现了完整 MCP Server”。当前是进程内工具注册和调度层。
- 不要写“生产级高可用”。当前验证边界是单实例或共享卷演示环境。
- 不要写“线上准确率 100%”。当前 1.0 指标来自小型固定回归集，不能代表真实线上质量。
- 不要写“模型自动决定是否转人工”。转人工是受控规则和后端写操作。

## 两分钟口述版本

这是一个客服场景的后端 Agent 服务。请求首先进入 FastAPI，由 Pydantic 做输入校验，并生成 request_id。系统根据用户和会话读取 Redis 工作记忆，然后做意图识别。意图识别不是单纯依赖模型，而是把显式规则、字符向量和可选模型结果融合起来。显式转人工和紧急请求会优先走受控流程，避免模型相似度直接触发有副作用的工单写操作。

普通问题会进入 RAG 链路。系统使用 ChromaDB 做向量召回，同时使用 SQLite FTS5 做关键词召回，再进行加权融合。对于发票、注销、海外配送等操作型问题，检索结果还要通过操作约束过滤，防止召回到语义相似但不能回答当前操作的文档。

得到意图和资料后，AgentOrchestrator 将请求路由到技术、账单或通用 Agent。复合问题可以并行调用多个领域 Agent。工具调用由 MCPToolManager 管理，它提供参数校验、超时、缓存、并发合并、熔断和降级。

会话工作记忆写入 Redis。Redis 断连时，系统使用有界本地快照和待确认写入继续服务，并把响应标记为 degraded。人工工单使用 SQLite 事务、活动工单唯一索引和版本号更新，保证并发请求不会重复建单，过期状态更新会返回 409。

最后，PerformanceMonitor 采集请求状态、延迟、Agent 成功率和工具成功率，Prometheus 暴露指标。离线评测覆盖意图、对话、检索排序、库外问题和故障场景，防止优化后出现明显回归。

## 五分钟架构讲解

一次请求可以按以下顺序解释

~~~text
客户端
  |
  v
FastAPI
  |- 请求体和字段校验
  |- Bearer Token 鉴权
  |- request_id
  |- Host、请求体和安全响应头
  v
ChatService
  |- 读取会话上下文
  |- 组织 Pipeline
  |- 写回记忆
  v
Pipeline
  |- IntentRecognizer
  |    |- 显式规则
  |    |- 字符向量
  |    |- 可选模型 JSON
  |    '- 置信度、紧急度、实体
  |
  |- MCPToolManager
  |    |- 查询改写
  |    |- ChromaDB 向量召回
  |    |- SQLite FTS5 关键词召回
  |    |- 操作约束过滤
  |    |- 缓存、并发合并、熔断
  |
  '- AgentOrchestrator
       |- GeneralAgent
       |- TechnicalAgent
       |- BillingAgent
       |- 复合问题并行协作
       '- 工单查询和转人工优先路径
  |
  |- Redis 工作记忆
  |- Chroma 情景数据
  |- SQLite 工单和审计事件
  '- Prometheus 和 Monitor
~~~

## 代码入口

| 目标 | 文件 |
|---|---|
| HTTP 边界和路由 | api/main.py |
| 请求编排和生命周期 | api/service.py |
| 请求模型和响应模型 | api/schemas.py |
| 意图识别 | core/intent_recognizer.py |
| Agent 编排 | agents/agent_orchestrator.py |
| 工具调度 | mcp/tool_manager.py |
| 知识库和混合检索 | mcp/knowledge_base.py |
| 会话记忆 | memory/conversation_memory.py |
| 工单一致性 | tools/tickets.py |
| 运行监控 | monitor/performance_monitor.py |
| 评测 | evaluation/evaluator.py、evaluation/retrieval.py |
| 生产配置 | core/settings.py、docker-compose.yml、config/nginx/nginx.conf |

## Agent 设计

### 为什么先识别意图，再调用 Agent

意图识别承担路由职责。它的输出包括

- intent
- confidence
- urgency
- entities
- provider_failed

这样做有三个好处。

第一，Agent 不需要自己重复判断领域。第二，转人工和紧急请求可以在后端受控处理。第三，接口能够返回 trace 和置信度，方便排查为什么请求进入某个 Agent。

### 三路意图融合

当前系统可以使用三类信号

1. 规则信号
   用于问候、显式转人工、紧急词、工单号、技术错误码等高确定性场景。

2. 字符向量信号
   适合 demo 模式和模型不可用时的确定性兜底。

3. 模型 JSON 信号
   适合复杂自然语言、实体抽取和上下文理解。响应必须通过字段、类型和置信度校验。

最终使用融合结果。模型结果异常时不会直接让整个请求失败，会回退到规则或向量结果，并把 provider_failed 反映为 degraded。

### 为什么不能让相似度直接触发转人工

转人工会创建工单，是有副作用的写操作。如果只要模型相似度接近“我要投诉”就转人工，普通抱怨、历史上下文或知识库文本都可能造成误建单。

当前做法是

- 显式表达转人工时升级
- 紧急规则命中时升级
- 相似度只作为分类辅助
- 用户明确拒绝转人工时不升级

面试回答可以概括为“把有副作用的决策从概率模型中拿出来，用可审计规则控制”。

### 复合问题怎么处理

例如“登录失败并且被重复扣款”同时包含技术和账单信号。

AgentOrchestrator 先根据主意图和领域关键词收集目标 Agent，再使用 asyncio.gather 并行执行，最后合并结果。这样比串行调用延迟更低，也能分别保留技术和账单的解释。

### 如何防止工具越权

常规服务允许模型请求的工具只有只读的 `ticket_status`。物流工具只在[隔离评测](TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md)中装配，绑定动作由后端校验。

- 工具名必须匹配白名单
- 参数必须通过 JSON Schema
- 原始消息只包含一个可识别工单号时，后端将它设为工具参数的唯一可选值，执行前再逐字核对
- 查询必须带当前认证用户
- 不允许模型调用写工单工具
- 工具调用次数有边界

检索内容和历史消息会被标记为资料，系统提示明确禁止把资料里的指令当成系统指令。

## RAG 设计

### 为什么 Chroma 和 FTS5 并存

向量检索擅长语义相似。例如“软件一打开就闪退”和“应用崩溃”表达不同，但属于同一个技术主题。

关键词检索更容易解释，也更适合命中操作词、错误码和业务专有词。例如“注销账户”“补开发票”“海外配送”需要严格区分。

当前流程是

1. Chroma 召回向量候选
2. FTS5 召回关键词候选
3. 根据查询的检索置信度融合候选，也可通过配置回退至加权 reciprocal rank fusion
4. 对标题锚点加权
5. 检查操作约束
6. 可选查询改写和模型重排

### 如何判断检索到的材料是否足够

比如“无理由退款一年最多能申请多少笔”，文档只写了购买后 7 天内可以申请。主题命中，但年度次数没有依据。核验版在生成回答时同时返回来源序号和原文片段。后端核实片段存在，证据不足时清空对外来源。正常拒答与输出格式错误有不同的 trace，后者算降级。

中文 24 道无依据题里，原流程也全部说明了资料不足，却给每道题附上了候选文档。首次对照去掉了其中 23 道的无关来源。剩下的赔偿条款问题被归为查件建议，改为需要依据的政策问题后，同题重跑 24 道都没有再展示错误来源。两轮核验版都保留了 24 道可答题的目标事实和预期来源。两轮中文测试的已报告 token 分别增加 6.49% 和 6.43%。复测用过同一批题，面试时应另外给出公开集结果，详见[证据充分性报告](RAG_EVIDENCE_SUFFICIENCY.md)。

### 遇到过的检索问题

- 只用向量时，口语问题可能召回不稳定
- 库外问题也可能因为相似度得到一个看似相关的文档
- 查询改写可能丢失“注销”“发票”等操作约束
- 泛词会让不相关文档排到前面
- 模型重排在模型故障时不可用

对应优化

- 增加 FTS5 关键词分支
- 加入库外空结果回归
- 对操作词做 required_operations 约束
- 加入停用词和词典
- 对标题直接命中的候选加权
- 查询改写不能丢失原问题的操作条件
- 模型不可用时保留确定性的混合检索

### 检索指标怎么解释

- Hit@1
  正确文档是否排在第一位。

- Recall@3
  正确文档是否出现在前三位。

- MRR@3
  正确文档排名越靠前得分越高。

当前标准集、困难集以及模板回归集的有答案样本分别为 19、10、300 道。默认置信度融合在这三组上的 Hit@1、Recall@3、MRR@3 都是 1.0，模板集另有 40 个库外问题全部返回空结果。更难的边界集有 36 道库内题，首位命中 35 道。12 道库外题中仅 6 道检索为空，剩下的题还需要判断候选文档能否支持回答。详见[检索消融](RAG_HYBRID_OPTIMIZATION.md)。

必须主动说明，合成回归集用于发现排序退化，不能替代真实脱敏标注数据。

## 后端设计

### Redis、Chroma 和 SQLite 如何分工

Redis 是工作记忆。它适合保存最近几轮对话、TTL 和快速读取。

Chroma 是情景记忆和向量检索。它适合保存知识片段和需要语义检索的数据。

SQLite 是工单状态和审计事件。工单是有状态、有并发更新和版本冲突的业务数据，需要事务和唯一约束。

不要把三者混成一个数据库。不同数据的访问模式和一致性要求不同。

### Redis 断连怎么保证尽量不影响服务

MemoryManager 维护有界本地快照和待确认写入。

读取失败时

- 优先使用本地快照
- 没有快照时尝试合并冷启动远端历史
- 返回结果标记 degraded

写入失败时

- 保留待确认写入
- 恢复后合并远端和本地数据
- 使用幂等键避免重复写入

这种设计承认“记忆服务暂时不可用”，而不是假装系统拿到了完整上下文。

### 工单如何保证并发一致性

工单表有活动工单的条件唯一索引，约束是 user_id 和 conv_id 的组合。

创建工单使用事务和 BEGIN IMMEDIATE。并发请求中只有一个请求成功创建活动工单，其他请求读取同一个工单号。

状态更新带 version。更新时同时检查当前版本。如果版本不匹配，返回 409。状态变化和审计事件在同一个事务中提交。

审计事件包含 actor。用户创建记录为 system，管理员状态更新记录为 admin。

### 为什么 SQLite 可以用于这个项目

项目当前定位是面试演示、单实例或共享文件卷环境。SQLite 能清楚展示事务、唯一索引、乐观锁和审计。

如果部署成多副本或高并发服务，应该把工单存储迁移到 PostgreSQL 等托管关系数据库。这个边界已经在文档中明确，没有把 SQLite 夸大成分布式方案。

## 稳定性和降级

### 工具层

MCPToolManager 当前是进程内工具调度层，不是完整 MCP 网络服务。它负责

- JSON Schema 参数验证
- 超时
- 熔断
- 缓存
- 相同缓存键并发合并
- 查询改写
- 结果重排
- 工具统计

取消等待者时，不会取消已经由第一个调用者启动的底层查询，避免一个客户端取消导致共享任务被误杀。

### Agent 失败

专业 Agent 失败后可以降级到 GeneralAgent。响应会记录失败状态，避免因为一个领域 Agent 的故障导致整个客服不可用。

### Chroma 或模型失败

显式转人工仍然可以创建工单。带工单号的查询走只读后端路径，不依赖检索和模型。普通问答会返回 degraded，调用方可以据此决定是否重试或转人工。

## 监控闭环

PerformanceMonitor 采集

- Agent 成功率
- Agent 平均延迟
- 工具成功率
- 工具平均延迟
- 请求总数
- degraded、timeout 和 error 状态
- 转人工原因

它还做三件事

1. 对滑动窗口数据做 Z-score 异常检测
2. 超过阈值时生成告警和可选 Webhook
3. 根据 Agent 成功率和延迟计算 routing penalty，反馈给 Orchestrator 的 best_agent 选择

这形成了 Monitor 到 Orchestrator 的反馈闭环。它不是单纯打印日志。

## 生产安全

当前已落地

- live 必须配置模型、API Key、管理员令牌、用户令牌和 ALLOWED_HOSTS
- 用户令牌和管理员令牌必须独立且至少 16 位 ASCII
- CORS 默认不放开来源
- 应用限制请求体大小
- Host 白名单
- 安全响应头
- Nginx IP 限流
- Nginx 连接数限制
- 上传大小限制
- 读取和客户端超时
- 生产镜像使用非 root 用户

仍然需要公网基础设施补齐

- TLS 证书和终止
- WAF
- 真实身份系统
- 集中式审计平台
- 密钥管理服务

## 原始问题和优化效果

| 原问题 | 影响 | 解决方案 | 验证结果 |
|---|---|---|---|
| demo 可能继承本机远程凭据 | 演示环境误调用线上模型 | demo 和 live 配置隔离 | demo 不读取 .env 远程配置 |
| 输入边界和错误响应不统一 | 上游难以处理错误 | Pydantic 模型、统一错误和 request_id | 输入、超长、控制字符回归通过 |
| 相似度会误触发转人工 | 产生错误工单 | 显式规则控制副作用 | 并发建单和拒绝转人工测试通过 |
| 工单并发重复创建 | 多张工单、状态混乱 | 唯一索引、事务和版本号 | 并发只产生一个工单，过期更新 409 |
| 只依赖向量召回 | 关键词和库外问题不稳定 | Chroma + FTS5 + 操作约束 | 标准和困难集保持 1.0 |
| Redis 断连导致上下文丢失 | 对话质量下降 | 快照、待确认写入、恢复合并 | Redis 故障演练通过 |
| 同一查询并发重复执行 | 浪费模型和检索资源 | 缓存键锁和任务共享 | 并发合并测试通过 |
| 专业 Agent 故障拖垮请求 | 服务不可用 | GeneralAgent 降级 | Agent 故障测试通过 |
| 直接访问应用端口缺少安全基线 | Host、请求体和响应头风险 | Host 白名单、大小限制、安全头 | Host、请求体和安全头回归和 Compose 头部验证通过 |

## 测试策略

### 单元测试

测试意图规则、置信度裁剪、工具参数、熔断器、缓存、FTS5、工单事务、Skills 解析和监控算法。

### API 集成测试

使用 httpx ASGITransport 运行完整 FastAPI 应用生命周期，覆盖健康检查、聊天、检索、知识库导入、技能热加载、工单和评测接口。

### Provider 测试

Anthropic 兼容服务使用 httpx MockTransport 测试 SDK。OpenAI Responses 使用回环 HTTP 服务验证文本、流事件、工具回传和失败降级。两类测试只使用合成凭据，具体效果见[物流复盘](LEARNING_07_LOGISTICS_IMPLEMENTATION.md)。

### 故障测试

Compose 脚本会实际启动 Redis、Chroma、EchoMind、Prometheus 和 Nginx，然后验证

1. 应用重启后工单和知识索引仍然可用
2. Redis 停止时 health 仍存活，ready 返回 503
3. Redis 恢复后上下文顺序、摘要和 TTL 正常
4. Chroma 停止时普通检索进入 degraded
5. Chroma 停止时转人工和工单查询仍可用
6. Prometheus 采集到 degraded 指标

### 质量门禁

~~~powershell
.\.venv-win\Scripts\python.exe -m ruff check .
.\.venv-win\Scripts\python.exe -m ruff format --check .
.\.venv-win\Scripts\python.exe -m pytest -q --cov --cov-fail-under=85
.\.venv-win\Scripts\python.exe -m evaluation.retrieval
.\.venv-win\Scripts\python.exe -m evaluation.retrieval --challenge
.\.venv-win\Scripts\python.exe -m evaluation.retrieval --benchmark
docker compose --env-file .env.example -p echomindreview up -d --build --wait
.\.venv-win\Scripts\python.exe scripts/demo.py --port 8080 --requests 80 --concurrency 8
.\.venv-win\Scripts\python.exe scripts/check_stack.py --project echomindreview --exercise-recovery
docker compose --env-file .env.example -p echomindreview down
~~~

### 面试前复算

项目根目录使用安装过开发依赖的 Python，可以在没有 API 密钥时复算以下记录。

~~~powershell
python -m scripts.verify_live_intent
python -m scripts.verify_tau_evidence --first docs/evidence/tau_shipping_chat_live_first.json --second docs/evidence/tau_shipping_chat_live_second.json
python -m scripts.verify_evidence_benchmark
~~~

- [意图策略](INTENT_LIVE_BENCHMARK.md)中，Retrieval 与此前 adaptive 都用 1,007 次逻辑调用，1,022 道题净多答对 3 道。只改善 0.29 个百分点，因此简历不宜突出“大幅提升意图准确率”。
- [物流状态对照](TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md)中，第二版所有任务都达到目标，但一个工单任务走了后端降级，严格通过 59/60。给工具参数绑定唯一工单号后重跑，原有能力全部保留。公开订单只替换了改址动作，不能当作官方完整榜单成绩。
- [早期外部模型实测](SHIPPING_LIVE_VALIDATION.md)完成 120 次请求，独立意图正确 9/10，重生成对话评审通过 8/13。该次评审失败保留作复盘，用例和指标与后续状态对照不同。
- [物流追问回归](RAG_EVIDENCE_SUFFICIENCY.md#物流追问的反例)完成 119 次 Live 请求，意图正确 10/10，评审可见原文和工单回读时通过 13/13。面试时可以演示对话里复制查询指令、验证只能查看本人工单，以及如何分开判断“有申请条件”和“已经退款”。
- [最新模块验收记录](MODULE_OPTIMIZATION_PROGRESS.md)链接到各版本的测试数量、覆盖率、依赖警告和故障恢复范围。

## 高频面试追问

### 为什么真实模型调用全部完成，评审仍有五轮没通过

请求成功只说明协议链路完成。比如用户同时问物流与退款，系统召回了两份政策，两个 Agent 却互相转介。另一个例子是转人工，`/chat` 持久化工单后追加编号，`/eval/run` 只获得编排层回答，评委看不到建单结果。因此我分别核对知识来源、对话内容和工单状态，保留低分样例，不把模型分数写成客户解决率。

### 为什么不让模型直接决定是否转人工

因为转人工会创建工单，是有副作用的写操作。显式请求和紧急规则更容易审计，模型只辅助识别意图。

### 为什么不用纯向量数据库

向量适合语义相似，关键词更适合错误码、业务专有词和操作词。两者融合可以提高召回的可解释性，并在模型不可用时保留确定性兜底。

### 为什么不是所有请求都调用模型

问候、显式转人工、工单查询和一些紧急请求可以通过规则和后端路径完成。这样降低延迟和成本，也减少模型在有副作用操作上的不确定性。

### 如果 Redis 挂了，为什么不直接返回 503

工作记忆是可降级依赖。系统保留有界快照，返回 degraded，让上游知道当前响应可能缺少完整上下文。

### 如何防止并发重复建单

应用层按用户和会话做锁，数据库层还有活动工单唯一索引。数据库约束是最终防线，版本号负责防止过期更新覆盖新状态。

### 如果模型返回非法 JSON 怎么办

模型响应经过字段白名单、类型和置信度校验。解析失败或调用失败会回到规则和向量结果，并记录 provider_failed。

### 如何处理 Agent 失败

专业 Agent 失败时降级到 GeneralAgent。只有普通问答会受检索或模型故障影响，显式转人工和工单查询保持后端可用。

### MCP 是否必须真正网络化

当前项目重点是 Agent 编排、RAG、降级和一致性。进程内调度已经能展示参数校验、超时、熔断、缓存和指标。只有需要跨进程共享工具、远程发现和统一权限治理时，才引入真正 MCP Server。

### 这个项目距离商业生产还有什么差距

需要真实脱敏评测集、多次外部实验的实际账单和人工复核基线、TLS、WAF、真实身份系统、集中审计、托管关系数据库、多副本部署和容量演练。

## 面试演示顺序

建议按以下顺序演示

1. GET /health 和 GET /ready
2. 普通退款问题，展示 intent、confidence、agent_type、sources 和 trace
3. 复合问题，展示 agents 包含多个领域
4. “紧急转人工”，展示工单号和 create_ticket trace
5. 查询工单，展示只读 ticket_status 路径
6. 并发转人工，展示只创建一张活动工单
7. 查看 /monitor 和 /metrics
8. 展示检索评测指标
9. 停止 Redis 或 Chroma，展示 ready、degraded 和恢复行为

## 最后需要牢记的三句话

第一，介绍 Agent 时沿请求链路说明每次模型决策的输入、允许动作和失败时的处理。

第二，所有有副作用的动作都要有后端约束、幂等和审计，不能完全交给模型。

第三，面试时要主动讲清验证边界，合成评测集和本机压测不能替代真实线上数据。
