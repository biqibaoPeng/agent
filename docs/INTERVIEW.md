# 面试讲解提纲

## 两分钟介绍

这是一个客服场景的后端 Agent 服务。请求先经过 FastAPI 的输入校验和追踪编号，然后读取会话记忆，做意图识别和知识检索，再路由到技术、账单或通用 Agent。工单写入 SQLite 时使用事务、唯一活动索引和乐观版本号。Redis 只承担工作记忆，断连时保留有界的本地快照并把响应标记为 degraded。Prometheus 记录延迟、状态和升级原因，离线评测用于阻止明显回归。

建议用[物流与退款协作](LEARNING_07_LOGISTICS_IMPLEMENTATION.md)举例。先展示旧版的两条来源和单个账单回复，再演示新版 agents、查件条件和退款审核。说明物流指导、工单处理和查询承运商实时状态的差别。

追问真实效果时，打开[物流实测报告](SHIPPING_LIVE_VALIDATION.md)。同一组 13 轮对话里，业务端没有降级，独立评测有 8 轮通过。用第 11 轮说明双 Agent 的重复转介，再用第 13 轮说明评测器为何看不到工单号。

## 一次普通请求

```text
HTTP
  ├─ 校验请求和身份
  ├─ 读取 Redis 工作记忆与 Chroma 情景历史
  ├─ IntentRecognizer
  │   ├─ 显式升级与紧急规则
  │   ├─ 兼容模型 JSON
  │   ├─ 字符向量
  │   └─ 领域词表
  ├─ MCPToolManager 进程内工具调度
  │   ├─ 查询改写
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

### Agent 安全

模型只能调用一个只读的 `ticket_status` 工具。工单号必须出现在用户原始消息中，并且要通过当前认证用户查询。系统提示把历史和检索内容标记为资料，禁止索取密码和验证码。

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
