# 第七讲　模型适配、错误预算与可观测性

**故障练习**　用户反馈“刚才客服没说清楚，怎么还给我开了个工单”。要先辨别数据故障、生成失败、用户请求升级和编排器建议升级，再核对本轮是否确实写入了新工单。

## 1　业务代码怎样使用两种模型协议

从 [open_provider](../../echomind/providers/factory.py) 开始。Demo 返回空客户端。Live 按配置创建 Anthropic 客户端或项目的 [OpenAIResponsesClient](../../echomind/providers/openai_responses.py)。调用者使用同一小组 `messages.create(...)` 参数，不需要在意图、Agent 和评审器里分别处理两套协议。

OpenAI 路径按一次查单往返展开。

1. `_input` 把用户消息转换成输入项。若本轮已有工具响应，将助手工具调用与工具结果配对。当前只接受预先设计的消息形态。
2. `create` 组装请求，向配置基地址下的 `responses` 发送 POST，设置 `stream=True` 和 `store=False`。仅允许预期的 `ticket_status` 工具。适配层没有提供任意函数执行器。
3. `_read_response` 区分普通 JSON 和事件流。事件流中分片可能被截断，因此等完整的完成事件，不能据半截参数执行工具。服务内部消费流，`POST /chat` 对外仍返回完整 JSON。
4. `_reply` 校验完成状态、输出块和函数参数。出现错误、未知工具或协议不完整，转换为受控异常。`BaseAgent` 还要校验本轮允许的具体编号，不能只相信 JSON 能被解析。
5. 计量请求数、完成数、上游报告的 token 和返回模型标识。用量缺失与实际花费为零是两种情况。错误说明不拼接密钥、原始消息或上游错误正文。

[测试适配器](../../tests/agents/test_openai_responses.py) 用受控 HTTP 响应复现协议分支，不消耗真实配额。验证某个模型网关是否实际支持这套交互，还需用授权的 Live 配置跑独立请求。

## 2　截止时间如何跨越多个调用

[before_deadline](../../echomind/providers/client.py) 接收事件循环中的绝对时刻。进入耗时步骤前先判断是否还有时间，再用 `asyncio.timeout_at` 限制操作。外层 `ChatService.answer` 仍在控制总时限。HTTP 客户端连接默认 8 秒、操作超时默认 25 秒，不能把每次 HTTP 超时当成整轮的时限。

| 出现的问题 | 处理位置 | 希望看到的现象 |
| --- | --- | --- |
| 识别请求没有完成 | [recognizer.py](../../echomind/intent/recognizer.py) | 回退到可用信号，异常结果不写入正常缓存 |
| 额外改写或重排太慢 | [manager.py](../../echomind/tools/manager.py) | 保留可用候选和预算轨迹，避免耗尽最后回答时间 |
| 无可用答复 | [pipeline.py](../../echomind/application/pipeline.py) | 满足策略条件时标记 `answer_unavailable`，不给出虚假引用或因故障新建工单 |
| Redis 中断 | [memory/manager.py](../../echomind/memory/manager.py) | 本地有界退化，`/ready` 返回 503，`/health` 仍为 200 |
| Chroma 中断 | [knowledge 路由](../../api/routes/knowledge.py)与对话分支 | 搜索可返回 503，聊天标记降级，明确转人工和已有工单仍可用 |

并发检索曾出现偶发 `KeyError`。单看答案正确率容易漏掉，因为另一路检索仍可能成功。项目把并发读取独立成压力复现，定位到 Chroma 产品遥测的共享缓存。在 [storage.py](../../echomind/retrieval/storage.py) 与 [Compose](../../docker-compose.yml) 中显式使用 [DisabledTelemetry](../../echomind/observability/chroma_telemetry.py)，停用无业务用途的遥测队列。应用自身 Prometheus 指标保留。[历史并发记录](../evidence/rag/reads/concurrent.json)中每组 3,000 次读取，错误从 23 次减至 0 次。此结论限于相同负载与配置。

## 3　用指标回答一个具体问题

从 [PerformanceMonitor.observe](../../echomind/observability/performance.py) 读起。`ChatService` 在 `finally` 上报状态、耗时、升级原因和轨迹。指标标签使用有限的状态或阶段。用户文本、工单号和请求号不能作为高基数指标标签。

以下 PromQL 分别查看降级次数、P95 对话耗时和不同检索路线的调用速率。窗口内要有足够请求，低流量演示不能代表容量测试。

```promql
sum(increase(echomind_chat_requests_total{status="degraded"}[5m]))
histogram_quantile(0.95, sum by (le) (rate(echomind_chat_duration_seconds_bucket[5m])))
sum by (route) (rate(echomind_chat_retrieval_total[5m]))
```

- 先看 HTTP 状态和 `X-Request-ID`，再看响应 `degraded` 和 `trace`。HTTP 200 不能代替业务验收。
- 如果 `unavailable` 增加，先查就绪探针、Redis、Chroma 和检索异常。若 `full` 路线明显增多，检查新导入资料是否让已校准的 FAQ 快速路径失效。
- `PerformanceMonitor._collect` 还会生成实例惩罚。成功率低于 0.90 或平均时延超过 3 秒会影响打分。采样窗口、模型网关和当前实例数都影响解释，不能把这个反馈环说成自动扩容。
- [Nginx](../../config/nginx/nginx.conf) 不通过代理暴露 `/metrics`，[Prometheus](../../config/prometheus.yml) 从内部网络直接采集。应用直连端口仍要限制访问。

## 4　验证故障恢复

```shell
python -m pytest -q tests/agents/test_openai_responses.py tests/api/test_provider.py tests/api/test_resilience.py tests/api/test_search_outage.py tests/retrieval/test_chroma_telemetry.py
```

在[运行手册](../OPERATIONS.md)约定的独立测试栈中运行 [check_stack.py](../../scripts/check_stack.py)。它创建测试文档和工单，重启应用后读回数据，分别短暂停止 Redis 与 Chroma，恢复后核对 TTL、摘要、工单状态和 Prometheus 采集。它会改动目标栈的运行状态，只适用于一次性测试栈。

**自测**　假设 Nginx 健康、`/ready` 正常，但模型调用持续失败。当前就绪检查只覆盖存储连通性，不能证明网关可用。应结合模型错误、预算耗尽阶段、答复降级率与一次受控请求，定位是连接问题、额度问题、超时还是协议不兼容。

[上一讲](06-support.md) · [下一讲　测试与实验设计](08-evaluation.md)
