# EchoMind

EchoMind 是一个可运行的客服后端与 Agent 项目，重点展示请求生命周期、数据一致性、故障降级、可观测性和评测闭环。

**最新实测**　[第七轮报告](docs/INTENT_RAG_V7.md)逐题复盘了 FiQA 全部 648 道测试题。V6 到 V7 本地路径的首位命中从 49.23% 提至 50.93%，首轮检索 P50 从 188.12 ms 降至 170.04 ms。单独开启 Live 列表重排后，首位命中达 66.98%，前十命中从 75.31% 提至 84.88%，宏平均 Recall@10 从 55.82% 提至 69.25%。固定 100 题的回答中，引用标注相关资料的从 47 题增至 64 题。与同模型生成查询改写相比，首位和前十分别多命中 104、61 题，检索工具 P50 从 4.49 秒增至 5.26 秒。中文商品库预留的 800 道题未观察到提升。

[第六轮报告](docs/INTENT_RAG_V6.md)记录了意图识别同题对照。加载示例库和竞争示例时，1,022 条主集的转人工召回从 16/25 提至 21/25，误报均为 1 条。独立 800 条 Bitext 的转人工召回从 268/300 提至 288/300。默认配置另测为 15/25 → 16/25。

面试准备可先跟着[一条请求走完十二个模块](docs/REQUEST_FLOW_OPTIMIZATION.md)，对照代码理解为什么改、改在哪里、效果与验证方法。另有[九项优化实验对照](docs/OPTIMIZATION_SUMMARY.md)和[14 轮真实模型客服对话](docs/SUPPORT_JOURNEY.md)，后者保留了两次未通过的记录、修复过程和最终逐轮验收结果。

## 能力边界

- FastAPI 接口覆盖对话、知识库、Skills、工单、监控、指标和评测
- 意图识别使用规则、字符向量和可选模型，支持 Anthropic Messages 与 OpenAI Responses
- 技术、账单和通用 Agent 支持并行协作。通用 Agent 处理物流问答、改址追问和签收争议，复合退款问题与账单 Agent 分工
- ChromaDB 保存知识、情景记忆与可选画像，工作记忆使用 Redis 或进程内存储，SQLite 保存工单和审计事件
- 工具管理器支持服务端角色校验、参数检查、超时、熔断和降级。受限工具跳过共享缓存与模型重排，公开知识检索保留缓存和并发合并
- Prometheus 指标记录请求状态、延迟和升级原因
- ChatResponse 返回置信度、紧急度、实体和 trace，便于调试路由决策
- Skills 从 `skills/*/SKILL.md` 加载，支持原子重载和长度限制
- 评测同时覆盖意图准确率、对话关键词回归、LLM 评审和检索排序
- 混合检索支持 FTS5 + Chroma、可回退的 RRF、基于查询置信度的融合和公开数据集评测，详见 [RAG 优化报告](docs/RAG_HYBRID_OPTIMIZATION.md)
- 在 18 道合成更新与日期题上，时间重选和原文核验使 Live 严格回答从 0/18 提到 17/18。真实 Redis 双实例交错完整写回从 4/16 提到 16/16。[记忆报告](docs/MEMORY_EVALUATION.md)另列 1,300 道公开检索题和未观察到答案提升的多跳诊断。
- 在默认 45 秒时限和六篇内置资料上，完整检索和自适应检索均通过 48/48 道固定客服题，Live 模型请求 176 → 109，减少 38.07%。另 24 道问法复测均通过，调用 85 → 58。详见[检索路由报告](docs/RAG_ROUTING.md)、[45 秒逐题记录](docs/RAG_ROUTING_RELEASE.md)与[早期 120 秒实验](docs/RAG_ROUTING_CASES.md)
- Live 单 Agent 文档问答会核对模型引用的原文。24 道资料不足题中，仍附无关来源的题数从 24 降到 1，修复赔偿条款的处理后同题复测为 0。公开集结果、成本和限制见[证据充分性报告](docs/RAG_EVIDENCE_SUFFICIENCY.md)
- [按用途筛选历史](docs/PRIVACY_EVALUATION.md)。24 道 Live 业务问答的事实与来源均保持 24/24，送入模型的无关合成标记从 96 个降到 0 个。混合资料仍有风险，不能替代知识库权限控制。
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
4. 选择原查询或完整检索路径，合并向量与 SQLite FTS5 关键词结果
5. 路由到通用、技术或账单 Agent
6. 如需升级先登记或复用活动工单，再写回包含最终回复的本轮问答
7. 通过 Prometheus 和监控摘要记录状态

明确转人工和带工单号的标准查询不依赖 Chroma 或模型。识别出间接找人诉求时，`trace` 中的 `handoff_confirmation` 表示尚未建单。用户再明确回复“转人工”后，系统才会登记或复用工单。工单状态由 SQLite 事务和版本号保证一致性。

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

运行 `python -m scripts.check_support_journey` 可离线复核[一段连续的客服对话](docs/SUPPORT_JOURNEY.md)，其中包括真实模型问答、跨会话回忆和工单权限。复制工单回执里的 `查询工单 <编号>` 时，服务直接按登录用户读 SQLite。带编号的自然语言问题仍可通过只读工具查询。

### 单独验证物流

在项目根目录运行下面的免费回归。脚本使用临时存储，无须启动常驻服务。

~~~powershell
.\.venv-win\Scripts\python.exe -X utf8 -m scripts.verify_shipping
~~~

固定 demo 样例中，物流意图正确数从 7/10 提升到 10/10，13 轮对话的关键词从命中 6 轮提升到 13 轮。[实现与复盘](docs/LEARNING_07_LOGISTICS_IMPLEMENTATION.md) 和 [逐轮证据](docs/evidence/shipping_before_after.json) 记录了测试口径。当前支持物流指导和真实的本地工单流程，未连接承运商。

### 意图识别对比

在 Retrieval 模式下，`ECHOMIND_INTENT_SERVICE_REVIEW=true` 开启投诉和找人意图复核，`ECHOMIND_INTENT_SERVICE_RECOVERY=true` 处理联系失败、拼写错误和咨询与办理的边界。间接找人先确认。要复现增强配置，请按[数据准备步骤](docs/INTENT_RAG_V6.md#43-使用原始数据重做检索)构建示例库，并在 Live 服务设置 `ECHOMIND_INTENT_SUPPORT_PATH=./data/models/intent-support-v1.npz` 和 `ECHOMIND_INTENT_CONTRAST=true`。用 `python -m scripts.verify_intent_defaults --check-code` 可离线复核默认与增强配置的差异。

应用默认 `ECHOMIND_INTENT_STRATEGY=retrieval`。有模型客户端时，中英文请求都可用相似示例辅助分类。优先规则仍可直接返回，demo 模式不调用模型。可显式设为 `static`、`adaptive` 或 `dynamic` 做对照。已有部署若显式配置了 `adaptive`，环境变量会覆盖默认值。

应用默认 `ECHOMIND_EVIDENCE_POLICY=verified`。完成核验时，`sources` 只包含提供引文的候选，`knowledge_used` 表示是否有可展示来源。资料不足时两者分别为空列表和 false，`trace` 记录 `evidence_insufficient`。引文或结构不合法时额外标记降级。多 Agent 协作、订单动作、带专门处理建议的物流路径和 demo 保留原有行为。设为 `legacy` 并重启可回退至展示全部候选。

[Live 意图对照报告](docs/INTENT_LIVE_BENCHMARK.md)汇总 1,022 条同题预测。运行 `python -m scripts.verify_live_intent` 可离线复核。另见[历史自适应实验](docs/INTENT_ADAPTIVE_OPTIMIZATION.md)和[历史动态标签实验](docs/INTENT_DYNAMIC_EVALUATION.md)，用 `python -m scripts.verify_intent_evidence` 复核历史结果。

### 检索路径与回退

`ECHOMIND_KNOWLEDGE_FAST_SEARCH=true` 启用检索加速。长文库达到 4,096 个分块后可在 FTS5 外建立紧凑倒排表。`ECHOMIND_KNOWLEDGE_DOMAIN_QUALITY=true` 仅作用于已配置模型的 `catalog` 和 `passage` 模式。新 E5 长文库按文本类型选择分块长度，现有库保留原始 ID。

在 V2 长文库中，`ECHOMIND_KNOWLEDGE_ANSWER_RANKING=local` 默认对符合条件的英文问答使用双指令查询与本地重排。`off` 恢复 V6 长文排序。`live` 会将问题及最多 48 篇候选的正文片段发给已有模型服务商，适用于允许外发且可以接受额外延迟的场景。运行 `python -m scripts.verify_v7_archive`、`python -m evaluation.answer_live` 和 `python -m scripts.audit_answer_changes` 可免费复算[公开集结果与失败归因](docs/INTENT_RAG_V7.md)。

默认 `ECHOMIND_RETRIEVAL_ROUTING=auto` 配合 Live OpenAI、Retrieval 意图识别和引用核验。启用置信度融合后，在已校准的六篇 FAQ 上，符合条件的首次问答可跳过改写和重排，仍需生成回答、核验引用。导入新知识块后停止自动直取和共享时间预算。商品库和长文库也不走 FAQ 直取。三类知识库共用[回答失败保护](docs/INTENT_RAG_V7.md#命中商品却误建工单)，普通请求在回答全部失败时返回降级提示，清空未核验引用，等待用户明确要求转人工再建单。

设为 `full` 并重启可恢复旧版完整检索和失败升级逻辑。`adaptive` 用于显式实验，会放宽语料等限制。更换语料后应先重做同题对照。下面两条命令离线核对固定存档、回放单题，不会发模型请求。

~~~powershell
python -m scripts.check_route_release
python -m scripts.report_routing --folder docs/evidence/routing/release --case refund-01
~~~

### 会话记忆与写回

[第二轮记忆复测](docs/MEMORY_RELIABILITY.md)给出按题对照、模型失败和 HNSW 故障注入结果。运行 `python -m scripts.verify_memory_reliability` 可离线复核各版结果。运行 `python -m scripts.check_memory_neighbors` 可在隔离 Chroma 库中验证备用查询，`--neural` 需要已缓存的 MiniLM。

默认 `ECHOMIND_MEMORY_RETRIEVAL=temporal`。同一用户的情景记忆先取至多 24 条候选，结合主题和归档时间选至多 3 条。已认证的 Live 用户询问自己的低风险历史时，服务可以只读核对原文短语。业务规则和工单仍走原流程。切换为 `semantic` 并重启可恢复语义前三条及原回答逻辑，Redis 写回保护继续生效。

`python -m scripts.verify_memory` 离线核对[记忆评测](docs/MEMORY_EVALUATION.md)。`python -m scripts.check_memory_writes` 用模拟 Redis 跑 16 组交错，安装 Docker 后加 `--redis` 可用本机临时实例重测。只读核对不会访问 Live 模型。

默认 `ECHOMIND_MEMORY_SUMMARY=adaptive`。单项低风险偏好加简短确认可以直接归档。同一窗口内重复的长回复保留首次内容，后面使用回指。修改为 `standard` 并重启即可切回原摘要策略，存储修复不受影响。两种策略默认都在请求开始 40 秒后停止等待摘要，为其余写入保留最多 5 秒的时间预算。摘要超时、出错或为空时，写入过滤后的本地文本，响应报告 `degraded=true` 和 `memory_summary_fallback`。必要的回答本身超时仍返回 504。

运行 `python -m scripts.verify_lightmem --case repeat-01` 可以离线检查[真实摘要用量和记忆对照](docs/LIGHTMEM_EVALUATION.md)，`python -m scripts.check_memory_identity --redis` 可以在临时 Redis 验证同一时间戳下的重复消息和归档。

`python -m scripts.verify_privacy` 核对[权限及隐私对照](docs/PRIVACY_EVALUATION.md)，加 `--case follow-refund-02` 可查看同一条追问在哪些模型请求中携带历史字段、有没有写入工单。两条命令都无需 Live 凭据。

### 可选的跨文档检索实验

运行 `python -m scripts.verify_sirerag` 即可在本地核对[2Wiki 公开评测](docs/RELATED_RETRIEVAL.md)。加 `--case 98d94a62a849a0d3839f` 可看一例同名误连。800 道留出题中，前五块取齐全部支持文档 275 → 760 题。实验只使用授权公共语料。客服默认仍查询 6 篇政策文档，订单与工单没有加入公共索引。用 `python -m scripts.verify_public_snapshot` 查看只读快照耗时和重建时的 1 道普通组差异。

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

在 20 个固定的物流任务上，每题独立执行 3 次，Live 严格 `pass^3` 从 30% 到 100%，模型请求从 375 次降到 210 次。订单工具使用隔离数据，原有 6 个任务两组均为 18/18。[评测报告](docs/TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md#第三版验收结果)说明归因、失败版本和公开集验证。前三条命令分别复算工具状态、问答依据、物流对话评审的存档。最后一条在 demo 模式重新执行请求链路。

~~~powershell
python -m scripts.verify_tau_evidence
python -m scripts.verify_evidence_benchmark
python -m scripts.audit_shipping_quality
python -m evaluation.tau_shipping_benchmark --mode compare --k 3 --output logs/tau-demo.json
~~~

- [近期工程回归](docs/TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md#回归与工程验证)覆盖 Windows、Linux 容器、85% 覆盖率门禁及 Redis 和 Chroma 故障恢复
- 标准集、困难集、版本化模板集分别包含 19、10、300 道有答案的问题。库外问题单独统计。模板集用于检查回归，见[检索对照与边界集](docs/RAG_HYBRID_OPTIMIZATION.md)

Chroma 0.6.3 访问 Pydantic 的 `model_fields` 会触发上游弃用警告，测试日志保留了警告统计。

## 线上模式

线上模式必须显式设置 `ECHOMIND_MODE=live`、模型、API 密钥、管理员令牌、用户令牌和 `ALLOWED_HOSTS`。管理员令牌和用户令牌必须是不同的 16 位以上 ASCII 字符串。请把密钥放在部署平台的 Secret 中，不要提交 `.env`。应用会拒绝未配置 Host 白名单的 live 配置。

常驻应用的 `ECHOMIND_MODEL_PROVIDER` 默认值是 `anthropic`。使用 `openai` 时，单独设置 `ECHOMIND_OPENAI_BASE_URL`、`ECHOMIND_OPENAI_MODEL`、`ECHOMIND_OPENAI_API_KEY`，参见 [.env.example](.env.example)。

只验证物流时，在项目 `.env` 中填好上述三项即可。实验自动生成临时用户和管理员令牌。若在当前进程设置其中任意一项，三项必须全部由进程提供，以免把磁盘密钥发往另一个地址。预检只调用一次，完整验证会产生多次模型费用。每次运行请选择新的报告路径。

~~~powershell
python -m scripts.verify_shipping --probe
python -m scripts.verify_shipping --live --report logs/shipping-run-1.jsonl
~~~

以下命令使用显式选择的第三方网关预设，在本机终端隐藏输入新的服务端密钥。请确认网关允许处理这些合成样例。

~~~powershell
.\.venv-win\Scripts\python.exe -X utf8 -m scripts.verify_shipping --live --tasksetly
~~~

[记忆版物流复测](docs/MEMORY_EVALUATION.md#第五版回归和验收)完成 118/118 次请求，意图 10/10，独立评审 13/13，原始对话关键词 12/13。报告也保留前两次上游错误和一次中断。[证据模块物流复测](docs/RAG_EVIDENCE_SUFFICIENCY.md#物流追问的反例)完成 119/119 次请求，意图正确 10/10，结合政策原文和工单回读的独立评审通过 13/13。线上聊天另按固定关键词命中 10/13。[早期真实模型报告](docs/SHIPPING_LIVE_VALIDATION.md)保留了 120 次调用、意图 9/10、评审 8/13 的失败结果。两版评审可见的资料不同，报告另列相同评分条件下的结果。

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
- 从 [memory/episode_ranking.py](memory/episode_ranking.py) 和 [core/personal_recall.py](core/personal_recall.py) 跟踪跨会话筛选及引用检查
- 从 [mcp/knowledge_base.py](mcp/knowledge_base.py) 和 [evaluation/retrieval.py](evaluation/retrieval.py) 进入 RAG 评测

## 安全和维护提醒

仓库历史曾跟踪过 `.env`。如果其中出现过真实凭据，应在供应商控制台撤销并重新生成。当前版本仅跟踪配置模板 `.env.example`，不跟踪 `.env`、旧配置 `.env.example.env` 和本地数据库 `data/chroma/chroma.sqlite3`。取消跟踪不会从历史提交中清除这些内容。

生产配置应明确 CORS 来源、认证策略、TLS、限流、备份恢复和数据保留期限。备份脚本只对全新 Compose 项目执行恢复，恢复前仍需按实际数据库和合规要求做演练。

本轮可复核结果、失败项和复现命令见 [第二轮优化报告](docs/OPTIMIZATION_V2_RESULTS.md)。

### 本轮公开多跳记忆结果

最终 Live 结果和限制见 docs/OPTIMIZATION_V2_RESULTS.md。主 60 题多跳阅读从 30/60 提到 40/60，等预算三条证据为 32/60，补测失败后重复配对为 31/60 到 43/60。另有 30 道固定去重题为 13/30 到 16/30，作为方向性验证。选择回放与作者标签审计归档在 docs/evidence/memory/path_*.json，均不包含模型原文或密钥。
