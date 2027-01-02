# 第二讲　ChatService、Pipeline 和 AgentOrchestrator

**目标**　跟踪“登录报错 401，还重复扣款”这一轮请求。你应能解释为什么要拆成两条处理分支，为什么不能让两条分支各建一张工单。

## 1　先认识本轮传递的四种对象

| 对象 | 谁创建，谁读取 | 关键状态 |
| --- | --- | --- |
| [ChatRequest](../../api/schemas.py) | FastAPI 解析客户端 JSON | 消息及可选的用户、会话标识 |
| [Request](../../echomind/agents/models.py) | 调用入口创建，单轮各阶段补充 | 身份、意图、紧急度、历史、知识、引用、可选步骤截止时间及轨迹 |
| [AgentResponse](../../echomind/agents/models.py) | 一个 Agent 返回给编排器 | 内容、是否成功、是否建议升级、耗时 |
| [OrchestratorResult](../../echomind/agents/models.py) | 编排器交回 Pipeline 和应用服务 | 合并答复、实际参与者、降级标记、升级原因 |

`Request` 的可变性有实际成本。候选知识和引用是本轮状态，并行分支共享同一个请求。增加新 Agent 时要检查它会写哪些字段，尤其是引用、轨迹和失败标记。涉及订单修改等副作用要集中处理，不能放进并行生成逻辑。

## 2　ChatService 先划定本轮的时间和状态边界

跟进 [answer](../../echomind/application/chat.py)。它从进入方法开始计时，在 `asyncio.timeout` 内按 `hash((user_id, conv_id)) % 128` 选择一把锁，再调用 `_turn`。

- 同一用户和会话映射到同一个锁，第二条消息要等第一条写完历史。锁数量固定，避免为每个历史会话无限保存锁对象。
- 散列冲突会让少量无关会话相互等待。不同进程有独立的锁，因此 Redis 并发写回和 SQLite 幂等仍然必要。
- 默认总预算 45 秒，等待锁计入。开启自适应检索时，可选步骤约在第 30 秒截止。只读回忆另留至多 1 秒写回余量。监控在 `finally` 中记录成功、超时或降级。

进入 `_turn` 后，`priority_intent` 先找高优先级意图，普通问题才加载记忆。`_attach_history` 控制可见内容。查单回调绑定当前用户，模型不能指定另一个用户。单纯表达偏好时可以直接回复“收到。”，省去模型生成，也避免提前承诺已经永久保存。

## 3　Pipeline 选择流程

在 [Pipeline.run](../../echomind/application/pipeline.py) 按下列顺序检查 `req`。

1. 渠道咨询可能直接给出引导。明确的个人回忆在满足身份、只读和存储条件时走专门路径。
2. 一般请求调用识别器，把 `intent`、`urgency`、`confidence`、`entities` 写回同一对象。渠道咨询和申请人工处理有不同的状态后果。
3. 判断是否跳过知识检索。纯查单、明确升级和个人回忆等分支可以避开无关的改写和重排。普通问题结合追问历史或物流提示调用 `search_with_rewrite`。
4. 成功查到零条、存储异常、时间不够分别留下不同线索。只有满足策略要求且确实缺少服务政策依据时才设置 `uncovered_policy`。
5. 执行 `await self.orch.run(req)`，再核验降级与转人工。`Settings.guard_answer_failure` 生效且自动答复全部失败时，清空引用、标记 `answer_unavailable` 并提示重试。部分分支成功的情况另行判断。

建议在调用 `orch.run` 前看 `req.intent`。一般已经有值，编排器内的 `if req.intent is None` 是为了支持直接调用。两处都有识别代码不代表每轮都会调用模型两次。

## 4　AgentOrchestrator 如何决定谁回答

对照 [orchestrator.py](../../echomind/agents/orchestrator.py) 中的 `run`、`_collaboration_targets`、`run_parallel`、`_execute`。

- 已经标为升级或最高紧急度的请求仍需核对用户原话。语义不明确时返回确认引导。查单、个人回忆、政策不足也各有专门路径。
- 单意图用 `_route` 选择技术、账单或通用 Agent。账户问题可以落到通用 Agent。物流通过通用 Agent 的 Skill 和业务提示处理。
- 复合问题按意图和关键词补充目标，去重后用 `asyncio.gather(..., return_exceptions=True)` 收集。例子中的 401 交给技术 Agent，重复扣款交给账单 Agent。最终按任务顺序组合有效答复，异常分支不会覆盖已得到的答复。
- 并行时每个分支关闭独立的通用回退，避免同时多发备用请求。如果没有任何有效结果，编排器尝试一次通用 Agent。单分支失败的通用重试受可选截止时间约束。

[AgentStats.routing_score](../../echomind/agents/models.py) 计算候选实例得分。令平均耗时为毫秒，延迟分为 `1 / (1 + avg_ms / 1000)`。以成功率 70%、延迟分 30% 加权，再乘以监控惩罚系数。当前每类默认只建一个实例，讲面试时应把这一点与真正的多副本负载均衡区分开。

## 5　生成、校验和写回

[BaseAgent.handle 与 _call_llm](../../echomind/agents/base.py) 构造可见提示、工具和模型请求。Live 可启用证据核验。模型返回的文字只能作为答复材料，工单查询还要校验工具名、参数、编号与归属。专业行为见 [specialists.py](../../echomind/agents/specialists.py)。

回到 `ChatService._turn`。通过复核后若 `result.escalated` 仍为真，调用 `TicketStore.register`，由真实回执生成答复，再 `memory.add_turn`。若记忆写入降级，HTTP 仍可能是 200，客户端要看 `degraded`。SQLite 登记和记忆写入跨两个边界，不能声称它们是一个原子事务。重试时要依靠活动工单复用和记忆的写入保护。

## 6　如何验证这次设计

```shell
python -m pytest -q tests/agents/test_orchestrator.py tests/agents/test_agent_retry_budget.py tests/api/test_interrupted_journey.py tests/api/test_support_journey.py
python -m benchmarks service
```

历史 Live 连续旅程经历了 12/14、9/14 和 14/14 三次结果。前一轮查单答对却要等模型超时，纯查单改成直接读库后，下一轮退款追问超时又影响后续记忆。最终组合了查单直接读取、备用生成限时和明确偏好直接确认。[最后一次记录](../evidence/lightmem/journey.json)含 14 轮交互，31 次模型请求成功。多处修改与网关波动同时存在，无法把全部变化归因于某一个改动。

**练习**　运行 `python scripts/demo.py`。在两个复合问题中分别寻找 `["technical","billing"]` 和 `["billing","general"]`。再比较纯查单与转人工的 `trace`。如果看到 `ticket_status` 却没有 `create_ticket`，说明这一轮走了只读操作。

[上一讲](01-startup.md) · [下一讲　意图识别](03-intent.md)
