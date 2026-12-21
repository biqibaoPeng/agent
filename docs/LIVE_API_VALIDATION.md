# Live API 验证报告

验证时间：2026-12-21

本报告使用项目 `.env` 中的 live 配置，通过 `OpenAIResponsesClient` 调用 `https://tasksetly.com/v1/responses`，模型为 `gpt-6.1-sol`。API key 没有写入代码、日志或报告。

## 结论

- OpenAI Responses 连接 smoke 通过。
- Runtime 的 6 条业务请求均返回答复，应用层均未标记降级。其中一次查询改写失败，系统回退到原查询。
- 物流专项初测 3/5。修正会话构造与判定标准后重跑，5 个场景均通过。
- 内置完整评测的 8 条意图用例准确率 100%，Macro-F1 1.000。
- 6 组对话共 7 轮，通过 5 轮。再计入 1 个意图汇总项，合计通过 6/8 项，综合通过率 75%。其中两轮的 Judge 评分低于 0.75。

## 1. API smoke

| 项目 | 结果 |
| --- | --- |
| Endpoint | `https://tasksetly.com/v1/responses` |
| Model | `gpt-6.1-sol` |
| Requests | 1 |
| Completed | 1 |
| Input tokens | 35 |
| Output tokens | 13 |
| 返回 | `{"ok":true,"provider":"live"}` |

## 2. Runtime 端到端流程

测试链路是 `ChatService → Pipeline → IntentRecognizer → MCPToolManager → KnowledgeBase → AgentOrchestrator`。有模型请求的环节统一使用 OpenAI Responses。存储使用嵌入式 Chroma 和进程内存。业务结果输出后，Windows 因 Chroma 数据库文件仍被占用，未能清理临时目录，首次 Runtime 脚本以非零状态退出。后续测试使用独立目录。

| 用例 | 意图 | Agent | 知识检索 | 降级 | 关键 trace |
| --- | --- | --- | --- | --- | --- |
| 包裹未收到、物流未更新 | query | general | 是 | 否 | intent, shipping_guidance, knowledge_search |
| 已发货改收货地址 | request | general | 是 | 否 | intent, shipping_guidance, knowledge_search, rerank |
| 已签收但未收到 | complaint | general | 是 | 否 | intent, shipping_guidance, knowledge_search, rerank |
| 已发货申请退款 | billing | billing | 是 | 否 | intent, knowledge_search, rerank |
| 问候 | greeting | general | 否 | 否 | intent |
| 转人工 | escalation | escalation | 否 | 否 | intent, create_ticket |

共发起 16 次 provider 请求，15 次完成。一次查询改写抛出 `ResponsesError`，系统使用原始查询继续执行。日志未给出具体原因。

转人工用例没有调用模型，直接创建工单，返回了工单号。这是预期的高优先级路径。

## 3. HTTP 接口验证

使用 live FastAPI 进程验证了：

- `GET /health` 返回 `200`，mode 为 `live`
- `GET /ready` 返回 `200`，本轮显示 `redis=local`、`chroma=embedded`
- 带 `ECHOMIND_USERS` Bearer token 的 `POST /chat` 返回 `200`
- 物流签收争议请求返回 `complaint`，trace 包含 `shipping_guidance`、`knowledge_search`、`rerank`
- `GET /metrics` 返回 `200`

## 4. 物流专项

初测把五个用例放在同一会话，手动传入的历史会被 ChatService 覆盖。复测分开会话，并通过真实的上一轮查询建立运单上下文。同时把延误的预期从 query 改为 complaint，追问允许 query 或 complaint。复测实际分别输出 complaint 和 query。下表记录修订后的 5 个场景，初测与复测的差异不能归因于模型提升。

| 指标 | 结果 |
| --- | ---: |
| 通过 | 5/5 |
| 触发物流策略 | 5/5 |
| 知识检索成功 | 5/5 |
| 非降级 | 5/5 |
| Provider requests | 22 |
| Completed | 22 |
| Input tokens | 13,728 |
| Output tokens | 1,653 |

覆盖标准配送时效、物流延迟、发货前改址、签收争议和两轮运单号追问。两轮追问中，第一轮建立物流上下文，第二轮只发送 `SF1234567890`，系统仍能触发物流策略并给出查询建议。

## 5. 完整评测

内置评测集包含 8 条意图用例和 6 组对话用例。真实模型结果如下。

| 指标 | 结果 |
| --- | ---: |
| 意图准确率 | 100% |
| 意图 Macro-F1 | 1.000 |
| 对话轮次通过 | 5/7（71.43%） |
| 所有轮次均通过的对话组 | 4/6 |
| 意图汇总项通过 | 1/1 |
| 综合通过率 | 6/8（75%） |
| relevance | 0.9657 |
| accuracy | 0.7514 |
| completeness | 0.7471 |
| helpfulness | 0.8029 |
| overall | 0.8168 |
| Provider requests | 37 |
| Completed | 36 |
| Input tokens | 16,135 |
| Output tokens | 2,923 |

退款追问的 Judge 评分为 0.7375，紧急转人工为 0.4875。独立使用 ChatService 复跑时，退款追问答复包含“审核 1–3 个工作日”和“到账 5–7 个工作日”，转人工成功创建工单。评测器直接调用 Pipeline，不执行 ChatService 的落单步骤。复跑结果不能用于替换原始评分。

完整评测过程中出现 1 次意图识别 `ResponsesError`。8 条意图的汇总项通过，按评测器逻辑，这 8 条都没有标记模型失败。原始日志不足以定位失败的具体对话轮次。小样本的 100% 不代表整个模块在公开集上的准确率。

## 6. 发现与后续建议

1. Runtime 中涉及模型的 5 次业务请求端到端耗时约 6.6–34.0 秒，包括检索与多次模型调用。纯规则转人工约 5 毫秒。生产环境需分别监控这些环节。
2. 查询改写失败已经可以回退到原查询，但应继续统计失败率并考虑对结构化改写使用更严格的响应格式。
3. 转人工的短确认回复业务上正确，若希望提高 LLM Judge 分数，可以补充“原因、工单号、后续动作和预计处理方式”的固定模板。
4. 本轮使用嵌入式 Chroma 和进程内存。独立 Redis、Chroma 服务及多实例一致性尚未验证。
