# EchoMind

EchoMind 是一个可运行的客服后端与 Agent 项目，重点展示请求生命周期、数据一致性、故障降级、可观测性和评测闭环。

## 能力边界

- FastAPI 接口覆盖对话、知识库、Skills、工单、监控、指标和评测
- 意图识别使用规则、字符向量和可选模型，支持 Anthropic Messages 与 OpenAI Responses
- 技术、账单和通用 Agent 支持并行协作。通用 Agent 处理物流问答、改址追问和签收争议，复合退款问题与账单 Agent 分工
- ChromaDB 保存知识、情景记忆与可选画像，工作记忆使用 Redis 或进程内存储，SQLite 保存工单和审计事件
- 工具管理器提供参数校验、超时、熔断、缓存、并发合并和降级
- Prometheus 指标记录请求状态、延迟和升级原因
- ChatResponse 返回置信度、紧急度、实体和 trace，便于调试路由决策
- Skills 从 `skills/*/SKILL.md` 加载，支持原子重载和长度限制
- 评测同时覆盖意图准确率、对话关键词回归、LLM 评审和检索排序
- 混合检索支持 FTS5 + Chroma、可回退的 RRF、基于查询置信度的融合和公开数据集评测，详见 [RAG 优化报告](docs/RAG_HYBRID_OPTIMIZATION.md)
- 按项目模块整理了近两年顶会论文、官方代码和公开数据，详见 [顶会论文分类清单](docs/RECENT_TOP_CONFERENCE_PAPERS_BY_MODULE.md)
- [逐模块验收记录](docs/MODULE_OPTIMIZATION_PROGRESS.md)列出每一阶段的基线、通过条件和回退方式
- 物流评测通过真实 `/chat`、SQLite 工单和隔离订单工具核对每轮状态、里程碑及 `pass^k`，详见[状态化物流评测报告](docs/TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md)

项目中的 `MCPToolManager` 是进程内工具注册与调度层，保留了历史命名。当前仓库没有实现 Model Context Protocol 的网络传输或远程工具发现。

详细边界和迁移路径见 [MCP 能力边界](docs/MCP.md)。

## 架构路径

一次普通请求按以下顺序处理

1. FastAPI 生成追踪编号并校验请求
2. 获取会话锁，按优先规则判断是否为回答读取上下文
3. 识别主意图与紧急度，决定是否检索知识库
4. 调用知识检索，合并向量与 SQLite FTS5 关键词结果
5. 路由到通用、技术或账单 Agent
6. 如需升级先登记或复用活动工单，再写回包含最终回复的本轮问答
7. 通过 Prometheus 和监控摘要记录状态

转人工和带工单号的查询不依赖 Chroma 或模型才能完成。工单状态由 SQLite 事务和版本号保证一致性。

## 本机演示

PowerShell 命令如下

```powershell
py -3.11 -m venv .venv-win
.\.venv-win\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv-win\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

演示模式默认不调用外部模型，也不会继承 `.env` 中的远程凭据。另开一个 PowerShell 窗口运行

```powershell
.\.venv-win\Scripts\python.exe scripts/demo.py --port 8000 --requests 80 --concurrency 8
```

演示脚本会验证退款追问、复合路由、并发建单、版本冲突、结单查询、默认评测和物流评测。

### 单独验证物流

在项目根目录运行下面的免费回归。脚本使用临时存储，无须启动常驻服务。

~~~powershell
.\.venv-win\Scripts\python.exe -X utf8 -m scripts.verify_shipping
~~~

固定 demo 样例中，物流意图正确数从 7/10 提升到 10/10，13 轮对话的关键词从命中 6 轮提升到 13 轮。[实现与复盘](docs/LEARNING_07_LOGISTICS_IMPLEMENTATION.md) 和 [逐轮证据](docs/evidence/shipping_before_after.json) 记录了测试口径。当前支持物流指导和真实的本地工单流程，未连接承运商。

### 意图识别对比

应用默认 `ECHOMIND_INTENT_STRATEGY=retrieval`。有模型客户端时，中英文请求都可用相似示例辅助分类。优先规则仍可直接返回，demo 模式不调用模型。可显式设为 `static`、`adaptive` 或 `dynamic` 做对照。已有部署若显式配置了 `adaptive`，环境变量会覆盖默认值。

[Live 意图对照报告](docs/INTENT_LIVE_BENCHMARK.md)汇总 1,022 条同题预测。运行 `python -m scripts.verify_live_intent` 可离线复核。另见[历史自适应实验](docs/INTENT_ADAPTIVE_OPTIMIZATION.md)和[历史动态标签实验](docs/INTENT_DYNAMIC_EVALUATION.md)，用 `python -m scripts.verify_intent_evidence` 复核历史结果。

## Docker Compose

必须显式选择配置文件，避免把宿主机配置意外带入演示栈

```powershell
docker compose --env-file .env.example -p echomindreview up -d --build --wait
.\.venv-win\Scripts\python.exe scripts/demo.py --port 8080
```

Compose 会启动 Redis、ChromaDB、EchoMind、Prometheus 和 Nginx。端口只绑定到本机回环地址。持久化数据保存在 Compose 卷中。

长时间演练可运行

```powershell
.\.venv-win\Scripts\python.exe scripts/check_stack.py --project echomindreview --exercise-recovery
```

该脚本只允许三个固定的测试项目名，并会重启应用、短暂停止 Redis 和 Chroma，然后恢复服务。它不会操作默认项目。

完成演练后再停止自己的项目。需要保留卷时使用 stop，需要连同演示卷一起清理时才使用 down --volumes。部署、探针和故障恢复的代码导读见 [第六讲 · Docker Compose、Nginx、健康探针与故障恢复](docs/LEARNING_06_DEPLOYMENT_NGINX_RECOVERY.md)。

## 测试门禁

```powershell
.\.venv-win\Scripts\python.exe -m ruff check .
.\.venv-win\Scripts\python.exe -m ruff format --check .
.\.venv-win\Scripts\python.exe -m pytest -q --cov --cov-fail-under=85
.\.venv-win\Scripts\python.exe -m evaluation.retrieval
.\.venv-win\Scripts\python.exe -m evaluation.retrieval --challenge
.\.venv-win\Scripts\python.exe -m evaluation.retrieval --benchmark
```

在 20 个固定的物流任务上，每题独立执行 3 次，Live 严格 `pass^3` 从 30% 到 100%，模型请求从 375 次降到 210 次。订单工具使用隔离数据，原有 6 个任务两组均为 18/18。[评测报告](docs/TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md#第三版验收结果)说明归因、失败版本和公开集验证。以下两条命令分别复算存档和在 demo 模式重新执行请求链路。

~~~powershell
python -m scripts.verify_tau_evidence
python -m evaluation.tau_shipping_benchmark --mode compare --k 3 --output logs/tau-demo.json
~~~

- [近期工程回归](docs/TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md#回归与工程验证)覆盖 Windows、Linux 容器、85% 覆盖率门禁及 Redis 和 Chroma 故障恢复
- 标准集、困难集、版本化模板集分别包含 19、10、300 道有答案的问题。库外问题单独统计。模板集用于检查回归，见[检索对照与边界集](docs/RAG_HYBRID_OPTIMIZATION.md)

Chroma 0.6.3 访问 Pydantic 的 `model_fields` 会触发上游弃用警告，测试日志保留了警告统计。

## 线上模式

线上模式必须显式设置 `ECHOMIND_MODE=live`、模型、API 密钥、管理员令牌、用户令牌和 `ALLOWED_HOSTS`。管理员令牌和用户令牌必须是不同的 16 位以上 ASCII 字符串。请把密钥放在部署平台的 Secret 中，不要提交 `.env`。应用会拒绝未配置 Host 白名单的 live 配置。

常驻应用的 `ECHOMIND_MODEL_PROVIDER` 默认值是 `anthropic`。使用 `openai` 时，单独设置 `ECHOMIND_OPENAI_BASE_URL`、`ECHOMIND_OPENAI_MODEL`、`ECHOMIND_OPENAI_API_KEY`，参见 [.env.example](.env.example)。

只验证物流时，以下命令使用显式选择的第三方网关预设，在本机终端隐藏输入新的服务端密钥，无需配置环境变量。请确认网关允许处理这些合成样例。完整验证会产生多次模型费用。若只需一次预检，将 `--live` 换成 `--probe`。

~~~powershell
.\.venv-win\Scripts\python.exe -X utf8 -m scripts.verify_shipping --live --tasksetly
~~~

[物流真实模型报告](docs/SHIPPING_LIVE_VALIDATION.md)记录了一次 `gpt-6.1-sol` 完整实验。120 次模型请求均完成，独立意图正确 9/10，对话评审通过 8/13，质量门禁未过。报告包含[两组逐轮回答和分数](docs/evidence/shipping_live.json)、工单断言、耗时和评测隔离复核。可追加 `--report` 和一个新文件路径保存脱敏进度。

应用层会限制请求体大小并返回安全响应头。Nginx 入口额外提供请求限流、连接数限制和上传大小限制。公网部署仍需在 TLS 终止层配置 HTTPS、HSTS 和 WAF。

线上模式仍需要补齐真实模型供应商的成本预算、人工审核流程、TLS 终止、日志留存策略和压测基线。仓库中的演示数据和关键词评测不能替代这些上线前工作。

## 按代码执行顺序学习

1. [第一讲 · 启动入口、请求链路与 AgentOrchestrator](docs/LEARNING_01_STARTUP_REQUEST_ORCHESTRATOR.md)
2. [第二讲 · 跟着一句追问读懂 IntentRecognizer](docs/LEARNING_02_INTENT_RECOGNIZER.md) 包含六条请求记录、三个离线实验和调试断点
3. [第三讲 · RAG 知识库、混合检索与工具管理器](docs/LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md) 从退款追问到引用来源，包含排名手算、缓存与熔断实验、离线评测和面试自测
4. [第四讲 · Redis、多层记忆与上下文管理](docs/LEARNING_04_REDIS_MEMORY_CONTEXT.md) 跟踪两轮对话的读写，复现压缩、画像、断连恢复和多实例交错写入
5. [第五讲 · 监控、动态路由与评测闭环](docs/LEARNING_05_MONITOR_ROUTING_EVALUATION.md) 追踪 Prometheus 指标、Agent 降权、告警、LLM Judge 和基线回归
6. [第六讲 · Docker Compose、Nginx、健康探针与故障恢复](docs/LEARNING_06_DEPLOYMENT_NGINX_RECOVERY.md) 跟踪五个服务的启动、请求代理、配置边界和 Redis/Chroma 恢复
7. [第七讲 · 结业改造、物流支持与项目答辩](docs/LEARNING_07_CAPSTONE_LOGISTICS_DEFENSE.md) 从物流基线、Skill 增量改造到十分钟答辩
   - [第七讲实战 · 物流支持实现、验证和答辩](docs/LEARNING_07_LOGISTICS_IMPLEMENTATION.md) 包含代码路径、改造前后对照与 Responses 联调命令

## 面试入口

- 先看 [审查记录](docs/REVIEW.md) 了解问题、修复和证据
- 再看 [面试讲解](docs/INTERVIEW.md) 了解架构、故障场景和可追问点
- 从 [api/main.py](api/main.py) 进入 HTTP 边界
- 从 [api/service.py](api/service.py) 进入请求编排
- 从 [agents/agent_orchestrator.py](agents/agent_orchestrator.py) 进入 Agent 路由
- 从 [memory/conversation_memory.py](memory/conversation_memory.py) 和 [tools/tickets.py](tools/tickets.py) 进入一致性设计
- 从 [mcp/knowledge_base.py](mcp/knowledge_base.py) 和 [evaluation/retrieval.py](evaluation/retrieval.py) 进入 RAG 评测

## 安全和维护提醒

仓库历史曾跟踪过 `.env`。如果其中出现过真实凭据，应在供应商控制台撤销并重新生成。当前工作树已经停止跟踪 `.env`、示例旧配置和本地 Chroma 数据库文件，但不会替用户清理 Git 历史。

生产配置应明确 CORS 来源、认证策略、TLS、限流、备份恢复和数据保留期限。备份脚本只对全新 Compose 项目执行恢复，恢复前仍需按实际数据库和合规要求做演练。
