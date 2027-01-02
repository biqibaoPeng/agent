# 第六讲　物流 Skill、转人工与状态化工具评测

**一个边界**　用户说“请把地址改成城南自提点”。解释改址条件、创建一张待跟进工单、成功修改订单是三种不同结果。答复文字必须与实际完成的动作一致。

## 1　物流能力怎样接入原链路

1. [SkillManager.load](../../echomind/agents/skills.py) 从技能目录加载定义，[shipping_support/SKILL.md](../../skills/shipping_support/SKILL.md) 声明适用 Agent、触发词和业务约束。`prompt_for` 把匹配内容限制在提示预算内。重载技能可以改变模型看到的规范，不能改变数据库权限。
2. [shipping_guide](../../echomind/support/shipping.py) 结合当前消息和上一轮用户发言识别配送、查件、改址、签收争议，以及物流与退款的复合问题。`Pipeline.run` 可以把相关关键词加到检索查询，轨迹记录 `shipping_guidance`。
3. [AgentOrchestrator](../../echomind/agents/orchestrator.py) 选择专业角色。涉及配送和退款时，账单 Agent 负责退款条件，通用 Agent 说明物流核查。服务端不掌握承运商实时轨迹，不能声称已经查到包裹、完成改址或已发起赔偿。
4. [ChatService](../../echomind/application/chat.py) 处理升级结果和真实工单回执。Demo 主要验证规则和状态，Live 还需要检查模型是否遵守 Skill 与引用约束。

[学习演示的自动测试](../../tests/api/test_walkthrough.py) 覆盖下面四轮。在同一会话中逐条发起 `POST /chat`，不要重复使用响应中的 `request_id`。

| 客户说什么 | Demo 关键轨迹 | 应核实的结果 |
| --- | --- | --- |
| 物流还没到，退款可以吗 | `intent → shipping_guidance → knowledge_search` | `billing` 和 `general` 参与，不建单 |
| 怎么联系人工客服 | `intent → handoff_guidance` | 提供指引，不建单 |
| 请转人工处理 | `intent → create_ticket` | 返回有效工单号 |
| 请转人工处理 | `intent → create_ticket` | 复用同一活动工单，仍只有一条创建事件 |

最后两轮说明 `create_ticket` 表示进入登记流程。仅数轨迹事件会高估实际新建数量。还要核对返回编号、状态和事件表。

## 2　为什么同时需要唯一索引和版本号

阅读 [TicketStore.register、get 和 change](../../echomind/support/tickets.py)。

- 登记在 `BEGIN IMMEDIATE` 后查询当前用户和会话的未解决工单。有则返回复用回执，没有才插入工单与初始事件。条件唯一索引约束 `(user_id, conv_id) WHERE status != 'resolved'`。解决后可以建立下一张新单。
- 处理人员读取版本 1 的 open 工单，提交 `{"version":1,"status":"in_progress"}` 后得到版本 2。另一位处理人员仍带旧版本来更新时，带版本条件的更新不会覆盖新值。状态不合法或版本冲突返回 409。
- 合法路径是 `open → in_progress → resolved`。主记录变更与对应事件写入在一个 SQLite 事务内。状态机约束顺序，版本号解决并发覆盖，唯一索引约束活动工单数量。
- [tickets 路由](../../api/routes/tickets.py) 中队列和更新需要管理员权限。用户读取具体工单时检查本人归属，查无此单和访问他人单均返回 404。此身份边界要在配置用户令牌的环境中验证，开放式 Demo 不提供同等保证。

仅问工单状态时优先使用只读路径。如果 Live 需要调用工具，[BaseAgent](../../echomind/agents/base.py) 只开放与当前请求相符的 `ticket_status`，且核对工具名、唯一参数和工单号。绑定用户的回调最终在服务端读取状态。

## 3　如何评估“改址真的成功了”

[τ-bench，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b126cc38b8638e07bef37e7b2bb72bf-Abstract-Conference.html) 提供了按数据库状态和必要输出评测工具型 Agent 的方法。项目把这一方法用于自己的物流任务，另外用[官方零售代码](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b)核对工具语义和计分行为。

| 环节 | 文件 | 操作 |
| --- | --- | --- |
| 定义任务 | [tau_shipping.json](../../fixtures/tau_shipping.json) | 写明初态、身份、每步输入、预期状态、禁用话术和工具要求 |
| 接入业务流程 | [tau_shipping_benchmark.py](../../benchmarks/shipping/tau_shipping_benchmark.py) | 隔离每个试验，通过聊天与工单接口执行同题对照 |
| 绑定工具 | [shipping_workflow.py](../../benchmarks/shipping/shipping_workflow.py) | 读取物流 Skill，绑定订单，先查再提出改址建议 |
| 模拟订单 | [state.py](../../benchmarks/shipping/state.py) | 核对所有权、会话、确认和当前订单状态，可注入工具失败 |
| 独立评分 | [tau_shipping_score.py](../../benchmarks/shipping/tau_shipping_score.py) | 用预期状态转换逐步核对实际快照、输出、权限、轨迹及降级 |

模拟器用 `(user_id, conv_id)` 绑定提议。下一轮明确确认才形成一次性许可，取消或不相关输入会使原提议失效。工具在实际修改前再次检查订单处于 `pending`。先前查到可以修改并不代表执行时仍然允许。工作流工具仅向 `shipping_workflow` 角色开放，禁用公共缓存。

以上订单查询和写操作只在评测模块中。实际服务可持久化本地客服工单，但尚未接入快递公司或订单后台。若要上线改址，还需要真实身份映射、可审计的外部回执、幂等键以及超时后查证操作状态的接口。

## 4　pass^k 与里程碑为什么要同时看

每个任务独立运行 n 次，成功 c 次。它对 `pass^k` 的贡献为 `C(c,k) / C(n,k)`，再对任务取均值。三次中两次成功，`pass^1` 为 2/3，`pass^2` 为 1/3，`pass^3` 为 0。这衡量多次都可靠的概率，不能用“三次里有一次成功就算过”来替代。

[第三版 Live 记录](../evidence/tau_shipping_chat_live.json)使用 20 个项目任务，每个运行 3 次。原流程和注入隔离工具后的结果如下。

| 指标 | 原流程 | 接入工作流 |
| --- | ---: | ---: |
| 终态一致 | 51/60 | 60/60 |
| 严格通过 | 18/60 | 60/60 |
| 三次全部通过的任务 | 6/20 | 20/20 |
| 通过里程碑 | 659/804 | 804/804 |
| 模型请求 | 375 | 210 |

“拒绝越权改址”和“完全没有能力处理改址”都可能留下未变化的订单。逐轮验收会进一步检查是不是做了必要查询、是否越权、有没有虚构操作、工具报错后是否诚实降级。里程碑按检查项计数，步骤多的任务权重更大。严格通过按任务试验计数，不能把 804 当成 804 个独立客户。

第一版工具组严格通过 57/60，第二版 59/60。第二版即使最终目标完成，仍出现查单依靠降级路径的问题。修复后用相同任务再验收。六个两侧都已具备能力的控制任务均为 18/18。其余增益包括新增工具能力，不能宣称底层模型在官方全量 τ-bench 上提升 70 个百分点。

## 5　亲手验证

```shell
python -m pytest -q tests/api/test_walkthrough.py tests/support tests/api/test_tickets.py tests/benchmarks/test_tau_shipping_benchmark.py
python -m benchmarks shipping
python -m benchmarks.shipping.verify_tau_checkpoint
```

最后一条需要本地 Git 含历史基线提交。它从版本库导出旧实现，在临时目录执行 60 次 Demo 试验、129 个步骤，剔除时间后比较记录。普通离线检查不需要完整 Git 历史。扩展练习是在独立测试夹具里加入“提议后订单已发货，再确认”的场景，断言地址不变、工具明确拒绝、没有错误的成功话术。

[上一讲](05-memory.md) · [下一讲　模型接入与可观测性](07-reliability.md)
