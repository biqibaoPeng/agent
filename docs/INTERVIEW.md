# 面试讲解提纲

## 两分钟介绍

这是一个客服场景的后端 Agent 服务。请求先经过 FastAPI 的输入校验和追踪编号，然后读取会话记忆，做意图识别和知识检索，再路由到技术、账单或通用 Agent。工单写入 SQLite 时使用事务、唯一活动索引和乐观版本号。Redis 只承担工作记忆，断连时保留有界的本地快照并把响应标记为 degraded。Prometheus 记录延迟、状态和升级原因，离线评测用于阻止明显回归。

建议用[物流与退款协作](LEARNING_07_LOGISTICS_IMPLEMENTATION.md)举例。先展示旧版的两条来源和单个账单回复，再演示新版 agents、查件条件和退款审核。说明物流指导、工单处理和查询承运商实时状态的差别。

追问真实效果时，先打开[早期物流失败记录](SHIPPING_LIVE_VALIDATION.md)，用第 11 轮说明重复转介和第 13 轮工单号的评审盲点。后续[独立评审和对话回归](PRIVACY_EVALUATION.md#物流专项的三处关键词差异)分别是 13/13 和 10/13。两版评审看到的资料不同。涉及真实动作的演示看[状态化评测](TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md)中的最终订单、工单和里程碑。

## 按岗位选择证据

后端岗先讲一个失败时序。两个进程读到相同的历史，慢请求等待模型期间，快请求先把新一轮提交了。如果慢请求按旧快照截断，可能抹掉快请求。现在摘要在事务外生成，提交前通过 Redis WATCH 重读和校验被压缩的前缀，仍一致就只替换这段，保留后来追加的内容。双进程 8 段合成对话共 240 轮，缺失从 32 轮降到 0 轮。它没有把 Redis 和 Chroma 变成跨存储原子事务，归档仍可能失败。

Agent 岗先讲一条能复查的因果链。一题需要比较两部电影导演的去世时间，原检索中两部电影都排在前面，仍然答不出来。扩展检索沿两个人名各补一篇原始简介，五个片段内拿齐四篇证据，模型才给出答案。先用消融解释关系连接的贡献，再说明真实阅读效果及 token 代价。客户订单与工单依然有各自的授权边界。

| 追问 | 建议举出的数值 | 必须说清的范围 |
| --- | --- | --- |
| [为什么保留 Retrieval](INTENT_LIVE_BENCHMARK.md) | 1,022 题答对 848 道，原自适应分支 845 道 | 动态标签多 51 次逻辑请求，只比 Retrieval 多答对 1 道 |
| [混合检索是否总能提高首位](RAG_HYBRID_OPTIMIZATION.md) | EcomRetrieval 的 MiniLM 首位命中 27.7% → 29.6% | FiQA 首位反而下降，前十召回提升，排序指标分开报 |
| [证据不足如何处理](RAG_EVIDENCE_SUFFICIENCY.md) | 中文正式对照中 24 道资料不足题的错误引用 24 → 1，同题修正后复测为 0 | 文字拒答和隐藏不相关来源是两项独立检查 |
| [怎么控制推理成本](RAG_ROUTING.md) | 48 道固定业务题两组均通过，模型请求 176 → 109 | 只对有校验记录的六篇默认资料自动启用 |
| [如何测工具写操作](TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md) | 20 个任务各跑三次，全部三次都成功的任务 6 → 20 | 隔离订单状态、真实 HTTP 应用逻辑和 SQLite，未查询承运商 |
| [怎么处理历史更新](MEMORY_EVALUATION.md) | 18 道时间和更新题，完整答案 0 → 17 | 保留提醒渠道问题的失败样例。公开多跳阅读无改善 |
| [隐私收益在哪里](PRIVACY_EVALUATION.md) | 24 道合成题送到模型的无关标记 96 → 0 | 两组的 HTTP 输出都未命中标记，不能说此前泄露了 96 次 |
| [怎样验证多跳 RAG](RELATED_RETRIEVAL.md) | 800 道 2Wiki 的全部支持文档覆盖 275 → 760，80 对 Live 短答精确匹配 19 → 54 | 公开英文阅读，模型总 token 多 14.88%。直接名称匹配已覆盖 752 题 |
| [减少摘要调用会不会删错内容](LIGHTMEM_EVALUATION.md) | 24 组八轮合成历史，最终复测摘要请求 24 → 16，两组均答对 24 题，归档和回忆合计 token 少用 13.75% | 718 个公开窗口估算输入仅少约 0.024%。只保留用户角色会丢助手证据 |

不要合并不同版本、测试集、模型步骤的降幅。这些记录适合讲一个具体的工程问题和一次同条件对照。更完整的问答见[面试主讲稿](INTERVIEW_MASTER_GUIDE.md)，每个模块的回退方法见[验收记录](MODULE_OPTIMIZATION_PROGRESS.md)。

### 无需密钥的现场复查

从项目根目录、已安装依赖的 Python 环境运行。可以先任选一例成功和一例失误。以下命令只读取提交的评测证据，不访问客户数据或发起模型调用。

```powershell
python -m scripts.verify_sirerag --case 3538d5329c9d5309a2e6
python -m scripts.verify_sirerag --case 98d94a62a849a0d3839f
python -m scripts.verify_memory --case m07
python -m scripts.check_support_journey
python -m scripts.verify_lightmem --case repeat-01
python -m scripts.verify_lightmem --case mixed-07
python -m scripts.verify_privacy --case follow-refund-02
```

用 `mixed-07` 讲一次失败和修复。第二轮原版回答超时，候选把“还没有选好”当作具体答案。该轮有两次模型调用缺少用量，完整成本无法计算。修复后再跑同一批题，双方都能拒答。三轮结果不能合并为三个独立题集。现场追问延迟时看[分步计时](LIGHTMEM_EVALUATION.md#为什么不能承诺提速)，复测写入 p95 上升，不能用 token 降幅推算速度。

现场演示 Redis 可运行 `python -m scripts.check_memory_identity`。它构造固定时间戳、重复提问和相同回复，验证两层存储与批次重试。默认用内存模拟 Redis，装好 Docker 后加 `--redis` 可使用新的临时实例。讲解见[压缩和确认失败](LIGHTMEM_EVALUATION.md#相同时间戳与回执丢失)。

## 一次普通请求

```text
HTTP
  ├─ 校验请求和身份
  ├─ 读取 Redis 工作记忆与 Chroma 情景历史
  ├─ IntentRecognizer
  │   ├─ 显式升级与紧急规则
  │   ├─ 检索相似示例和模型判断
  │   ├─ 字符向量
  │   └─ 领域词表
  ├─ MCPToolManager 进程内工具调度
  │   ├─ 按需查询改写
  │   ├─ Chroma 召回
  │   ├─ FTS5 召回
  │   └─ 可选模型重排
  ├─ AgentOrchestrator
  │   ├─ 技术 Agent
  │   ├─ 账单 Agent
  │   └─ 通用 Agent
  └─ 写回记忆、指标和工单审计
```

## 值得深挖的设计

### 可解释路由

\`ChatResponse\` 会返回 \`intent\`、\`confidence\`、\`urgency\`、\`entities\` 和 \`trace\`。面试演示时可以直接说明一次请求为什么进入账单 Agent，或者为什么绕过模型进入工单流程。

### 一致性

活动工单有 `(user_id, conv_id)` 条件唯一索引。创建使用 `BEGIN IMMEDIATE`，状态更新同时检查版本号，状态变化和审计事件在同一事务中提交。并发请求因此会共享同一个工单号，过期更新返回 409。

### 故障降级

工具调用有参数校验、超时和熔断。Redis 断连时读取有界本地快照并保留待确认写入，恢复后和远端数据合并。Chroma 或模型不可用时，显式人工请求和工单查询仍走后端只读或写入路径，普通问答返回 degraded。

**现场讲一次跨模块失败。** [三次连续对话](SUPPORT_JOURNEY.md)使用相同的 14 个问题。第一次查单状态正确，仍因两次等待模型失败而降级。精确查单指令改为按登录身份直接读库后，第二次又出现普通追问超时。少一轮写回，意味着第八次提问还凑不够压缩需要的 16 条消息。把备用回答纳入同一个截止时间后，受控慢响应测试从 2/4 变为 4/4，第三次真实运行完整通过。必要的首次回答如果始终没有返回，服务仍会超时。

### Agent 安全

[回执中的查单指令](SUPPORT_JOURNEY.md)直接读 SQLite。自然语言查单时模型只能调用一个只读的 `ticket_status` 工具。工单号必须出现在用户原始消息中，并且要通过当前认证用户查询。系统提示把历史和检索内容标记为资料，禁止索取密码和验证码。

### HTTP 生产安全

live 模式必须配置 Host 白名单。应用层检查请求体大小并返回 `nosniff`、`DENY`、`no-referrer` 和 `Permissions-Policy`。Compose 的 Nginx 入口还提供限流、连接数限制和上传大小限制。TLS 和 WAF 应放在公网入口层完成。

### RAG 评测

评测脚本把 Hit@1、Recall@3 和 MRR@3 分开统计，同时包含库外问题。关键词分支不能替代模型评测，但可以在模型不可用时提供可解释的兜底，并通过固定样本阻止排序退化。

当前仓库还提供版本化回归集，包含 300 个有答案模板和 40 个库外模板。它用于检测排序和拒答退化，数据标记为 synthetic，不能替代脱敏真实会话标注。

### MCP 边界

当前 `MCPToolManager` 是进程内调度层，重点展示工具调用的参数校验、超时、缓存、熔断和指标。项目没有把它包装成网络 MCP Server。只有在需要跨进程共享工具、远程发现或统一权限治理时，才引入 MCP SDK 和独立适配器。

## 可能的追问

1. 为什么转人工不交给模型决定
   因为升级是有副作用的写操作。显式请求和紧急规则更容易审计，模型相似度只用于辅助分类。

2. Redis 断连为什么不直接报错
   工作记忆是可降级依赖。系统保留有界快照，并通过 degraded 字段让上游知道响应不是完整状态。

3. 为什么工单状态放 SQLite
   工单状态转换需要事务和版本冲突控制。当前项目以单实例或共享文件卷为演示边界，真正多副本时应换成托管关系数据库。

4. FTS5 为什么和 Chroma 并存
   向量擅长语义相似，关键词更容易解释和命中特定操作词。两者融合后可以在模型不可用时保持确定性。

5. 如何防止检索内容提示注入
   检索内容只作为资料传给 Agent，系统提示明确禁止执行资料中的指令。生产环境还应做内容审核和来源权限控制。

6. 如何证明质量没有变差
   CI 跑固定意图、对话、检索和故障回归。上线前应加入脱敏真实标注集和人工抽检，不能只依赖小样本关键词指标。

## 面试展示命令

```powershell
.\.venv-win\Scripts\python.exe -m pytest -q --cov --cov-fail-under=85
docker compose --env-file .env.example -p echomindreview up -d --build --wait
.\.venv-win\Scripts\python.exe scripts/demo.py --port 8080 --requests 80 --concurrency 8
.\.venv-win\Scripts\python.exe scripts/check_stack.py --project echomindreview --exercise-recovery
docker compose --env-file .env.example -p echomindreview down
```

面试时应以 [OPTIMIZATION_V2_RESULTS.md](OPTIMIZATION_V2_RESULTS.md) 的真实口径说明收益、失败和下一步，不把关键词检查替代模型评分。
