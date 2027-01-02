# EchoMind 学习地图

从根目录的[快速启动](../README.md)开始。读代码时用函数名定位，配合章节末的练习和定向测试。建议让同一个 `conv_id` 贯穿多轮问题，观察哪些状态会留下来。

| 顺序 | 带着什么问题读 | 学完应能演示 |
| --- | --- | --- |
| [01 启动与接口](learning/01-startup.md) | 为什么导入应用不该打开数据库 | 从 `api.main:app` 到 `Runtime.open`，解释 401、403、422、503 |
| [02 一轮对话与编排](learning/02-orchestration.md) | 谁调用模型，谁能改变状态 | 画出单轮调用栈，解释并行、截止时间和降级 |
| [03 意图识别](learning/03-intent.md) | 投诉、咨询和转人工为何会混淆 | 比较 Retrieval、动态标签和业务复核，读配对结果 |
| [04 工具和知识检索](learning/04-retrieval.md) | 第一条为什么不相关，扩大候选一定有用吗 | 拆解多路召回、重排、超时与引用校验 |
| [05 Redis 与多层记忆](learning/05-memory.md) | 如何记住更新，如何避免串号 | 追踪上下文筛选、关系路径、并发写回和隐私约束 |
| [06 物流与工单](learning/06-support.md) | 为什么有模型回答还要核对数据库 | 跟踪 Skill、授权、幂等、状态机和 pass^k |
| [07 模型接入与可观测性](learning/07-reliability.md) | 何时应降级，何时应拒绝接流量 | 用请求编号、指标和故障注入定位问题 |
| [08 测试与实验设计](learning/08-evaluation.md) | 怎么知道一次变化真正有效 | 分开验证自动化回归、公开数据、Live 与业务终态 |

配套材料包含[实测结果](RESULTS.md)、[论文、代码与数据](REFERENCES.md)、[部署与故障恢复](OPERATIONS.md)、[从旧目录迁移](MIGRATION.md)和[简历及答辩](INTERVIEW.md)。

## 沿着一个请求走

```mermaid
sequenceDiagram
    participant U as 客户端
    participant A as HTTP 路由
    participant C as ChatService
    participant M as MemoryManager
    participant P as Pipeline
    participant K as 工具与知识库
    participant O as AgentOrchestrator
    participant T as TicketStore
    U->>A: POST /chat
    A->>A: 校验身份和请求，生成 request_id
    A->>C: answer(Request)
    C->>C: 设置截止时间，获取会话锁
    opt 需要历史上下文
        C->>M: get_context
        M-->>C: 筛选过的历史与记忆
    end
    C->>P: run
    P->>P: 识别意图，判断是否需要知识
    opt 需要资料
        P->>K: search_with_rewrite
        K-->>P: 候选与检索状态
    end
    P->>O: run
    O->>O: 选择专业 Agent，检查答复
    O-->>P: OrchestratorResult
    P-->>C: 经过降级和转人工复核的结果
    opt 确认升级
        C->>T: register
        T-->>C: 真实编号和状态
    end
    C->>M: add_turn
    C-->>A: 回答、引用、轨迹与状态
    A-->>U: ChatResponse 和 X-Request-ID
```

这张图覆盖常规路径。偏好确认、渠道指引、纯查单和明确转人工可以提前结束部分步骤。要了解前一个分支为何影响后一个分支，请从 [ChatService._turn](../echomind/application/chat.py) 跟进 [Pipeline.run](../echomind/application/pipeline.py)，再进入 [AgentOrchestrator.run](../echomind/agents/orchestrator.py)。

## 一次练习贯穿八讲

1. 在 Demo 中问“物流还没到，退款可以吗”。看 `agents` 和 `trace`，解释为什么这次不应该创建工单。
2. 同一会话问“怎么联系人工客服”，再明确说“请转人工处理”。核对哪一步出现了 `ticket_id`。
3. 重复一次明确请求。读取原单及事件，确认能否复用。用另一个有独立令牌的账号查询，验证归属限制。
4. 运行 `python -m benchmarks shipping`。解释为什么“状态没变”既可能是合规拒绝，也可能是模型根本没有执行它应当执行的动作。
5. 最后选一条失败样本，说明它卡在理解、候选、排序、阅读、工具执行还是验收。禁止仅凭最终话术推断工具成功。

## 三种证据各自回答什么

- **本次重构回归**回答“接口、路由、持久化和降级还能工作吗”。查看 [tests/architecture](../tests/architecture/) 和 [CI 配置](../.github/workflows/ci.yml)。
- **离线复核**回答“用已保存输入和逐题记录还能算出当时的结果吗”。查看 [checks.json](../benchmarks/checks.json) 和 [evidence](evidence/)。
- **重新测量**回答“在现在的实现、硬件和模型上表现如何”。需要固定评测集、配置、权重、模型及费用预算，另建输出目录，按[实验指南](learning/08-evaluation.md)操作。

最初工程已有意图、Agent、记忆、工具、评测和监控原型。演进过程中补全 HTTP 服务、可验收的业务状态和对照实验。本次整理保留一个部署单元，按职责划分内部依赖，避免为了展示架构引入额外的远程调用。
