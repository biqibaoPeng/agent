# EchoMind 第五讲 · 监控、动态路由与评测闭环

[第一讲 · 启动和编排](LEARNING_01_STARTUP_REQUEST_ORCHESTRATOR.md) · [第二讲 · 意图识别](LEARNING_02_INTENT_RECOGNIZER.md) · [第三讲 · RAG 和检索](LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md) · [第四讲 · 记忆和上下文](LEARNING_04_REDIS_MEMORY_CONTEXT.md) · [在线监控入口](../monitor/performance_monitor.py#L105) · [离线评测入口](../evaluation/evaluator.py#L242)

> 前四讲已经把请求送进 Agent，并把最终回复写回记忆。第五讲回答一个更接近生产的问题。
>
> 系统运行一段时间后，怎么知道某个 Agent 正在变慢或失败？监控发现问题后，如何影响同类 Agent 的选择？改完提示词或检索逻辑后，如何证明回答没有退化？

本讲沿两条代码流展开。

~~~text
在线流
ChatService.answer()
  → PerformanceMonitor.observe()
  → Prometheus Counter / Histogram
  → PerformanceMonitor._collect()
  → 阈值告警、Z-score 异常、路由惩罚、优化建议
  → AgentStats.monitor_penalty
  → AgentOrchestrator._best_agent()

离线流
POST /eval/run
  → Runtime.evaluator()
  → EndToEndEvaluator.run()
      → IntentEvaluator.evaluate()
      → 多轮 Orchestrator
      → demo 关键词判断或 live LLMJudge
      → baseline 回归检测
      → recommendations
~~~

**第一次读**，先看第 1、2 节理解指标和路由公式，再跑实验 A、B、E。**准备后端面试**，重点看第 3、4、8 节，解释告警生命周期、Prometheus 指标和评测并发隔离。**准备 Agent 面试**，重点看第 5、6、7 节，区分意图准确率、检索指标和回答质量。

| 想解决的问题 | 阅读入口 |
|---|---|
| 一次聊天的延迟和状态在哪里记录 | [1. 请求完成到指标](#request) |
| Monitor 什么时候采集，怎样发现异常 | [2. 采集、阈值和 Z-score](#collect) |
| 成功率和延迟怎样改变 Agent 选择 | [3. 路由评分](#routing) |
| 告警、建议和 Webhook 如何收敛 | [4. 告警生命周期](#alert) |
| `/eval/run` 实际测了什么 | [5. 评测入口和两类数据](#eval) |
| Demo 与 live 评测有什么差异 | [6. 评测执行细节](#quality) |
| 如何识别回归和解读指标 | [7. 基线与建议](#regression) |
| 想运行实验、测试和面试自测 | [8. 九个实验](#labs) · [9. 调试与自测](#practice) |

<a id="request"></a>

## 1. 一次请求完成后，状态怎样进入监控

### 1.1 Runtime 启动 Monitor

[`Runtime.open`](../api/service.py#L388) 组装 Agent、工具和监控器。

~~~python
runtime.monitor = PerformanceMonitor(
    orch,
    runtime.tools,
    settings.monitor_interval,
    settings.webhook,
    settings.prom_port or None,
)
stack.push_async_callback(runtime.monitor.stop)
...
await runtime.monitor.start()
~~~

这里有三个需要记住的对象。

| 对象 | 作用 | 作用范围 |
|---|---|---|
| `orch` | 提供 Agent 统计和接收路由惩罚 | 当前 Runtime |
| `runtime.tools` | 提供工具成功率、延迟和熔断状态 | 当前 Runtime |
| `PerformanceMonitor` | 周期采集、告警、建议、Prometheus 暴露 | 当前 Runtime |

`monitor_interval` 默认 10 秒。[`start`](../monitor/performance_monitor.py#L203) 不会立即执行一次完整采集，它创建后台 `_loop` 任务。API 生命周期结束时，`stop` 取消任务，等待未完成的 Webhook，再关闭独立 Prometheus HTTP server。

### 1.2 `answer` 的 finally 一定会记录什么

[`ChatService.answer`](../api/service.py#L194) 负责一轮聊天的墙钟时间。关键路径如下。

~~~python
async with asyncio.timeout(self.settings.chat_timeout) as timer:
    # Up to three serial optional calls share one absolute deadline.
    # Reserve the last third for the answer, verification and storage.
    # Waiting for the conversation lock counts against both deadlines.
    if self.settings.adaptive_retrieval:
        req.optional_retrieval_until = timer.when() - self.settings.chat_timeout / 3
    async with self._locks[hash((req.user_id, req.conv_id)) % len(self._locks)]:
        budget = SummaryBudget.for_request(timer.when(), self.settings.chat_timeout)
        response = await self._turn(req, budget)
elapsed = time.perf_counter() - start
reason = response.pop("reason")
status = "degraded" if response["degraded"] else "ok"
return {**response, "latency_ms": round(elapsed * 1000, 2)}
~~~

如果正常完成，`status` 是 `ok` 或 `degraded`。超时会把 `status` 改为 `timeout` 并重新抛出。未捕获异常也会走 `finally`，不过请求状态由外层 HTTP 中间件处理。

~~~text
finally:
    self.monitor.observe(status, time.perf_counter() - start, reason, trace=req.trace)
    logger.info(
        "chat request_id=%s status=%s duration_ms=%.1f",
        req.request_id,
        status,
        (time.perf_counter() - start) * 1000,
    )
~~~

[`observe`](../monitor/performance_monitor.py#L186) 会记录下面的请求指标，还会从 `trace` 提取检索路径和时间预算事件。

~~~python
def observe(self, status, seconds, reason="", *, trace=()):
    self._prom["requests_total"].labels(status=status).inc()
    self._prom["latency"].observe(seconds)
    if reason:
        self._prom["escalations"].labels(reason=reason).inc()
    # Fixed vocabulary only. No query, document title, tenant or conversation labels.
    if "knowledge_search" in trace or "knowledge_unavailable" in trace:
        route = "direct" if "retrieval_direct" in trace else "full"
        if "knowledge_unavailable" in trace:
            route = "unavailable"
        self._prom["retrieval"].labels(route=route).inc()
    for stage in ("intent", "rewrite", "rerank"):
        if "retrieval_budget_" + stage in trace:
            self._prom["retrieval_budget"].labels(stage=stage).inc()
~~~

Prometheus 直连应用的 `/metrics` 采集以下两个计数器。标签只来自代码里的固定选项，避免把用户消息、会话号或工单号送进监控系统。

| 计数器 | 怎样读 |
|---|---|
| `echomind_chat_retrieval_total` | `route` 为 `direct`、`full` 或 `unavailable`。只统计已经记录搜索结果的请求，明确转人工的请求不进入这个分母。这里的 `full` 统计未直取且查库成功的请求，具体有没有调用改写和重排还要查轨迹。 |
| `echomind_retrieval_budget_exhausted_total` | `stage` 为 `intent`、`rewrite` 或 `rerank`。意图耗尽了时间，后续改写也可能被跳过。一轮请求能计入多个阶段。 |

例如在 45 秒的请求里，意图和改写合计已经占用 30 秒，继续重排就会挤压最终回答的时间。此时查看 `stage`、请求状态以及 `trace`，区分是否跳过了可选步骤、是否仍有经过核验的回答、是否达到总超时。模型完全不可用而触发 `answer_unavailable` 时查看降级数和工单写入数，不能单看 HTTP 200。可用[故障注入脚本](../scripts/check_routing_timeouts.py)复查。

**不要把 `observe` 和 `_collect` 混为一谈。**

- `observe` 在每次请求结束时同步更新 Prometheus 请求指标。
- `_collect` 按间隔读取累计的 Agent 和工具统计，计算惩罚和告警。
- `_collect` 不会重新统计历史请求的耗时，它读取 Agent 和工具对象已经维护的运行时数据。

### 1.3 监控指标的标签和含义

初始化时使用独立的 `CollectorRegistry`。[`PerformanceMonitor.__init__`](../monitor/performance_monitor.py#L146) 注册了这些指标。

| 指标 | 类型 | 标签 | 代表什么 |
|---|---|---|---|
| `agent_success_rate` | Gauge | `agent` | 最近累计的 Agent 成功率 |
| `agent_latency_ms` | Gauge | `agent` | Agent 平均耗时 |
| `tool_success_rate` | Gauge | `tool` | 工具成功率 |
| `echomind_chat_requests_total` | Counter | `status` | 已完成聊天请求数量 |
| `echomind_chat_duration_seconds` | Histogram | 无 | 聊天整轮墙钟延迟 |
| `echomind_escalations` | Counter | `reason` | 升级数量和原因 |

`Gauge` 可以上下变化，`Counter` 只递增，Histogram 会产生 bucket、sum 和 count。指标名称并不等于业务质量。比如 `status="ok"` 只说明请求没有被标记为降级，不能证明回答事实正确。

### 1.4 API 怎样暴露两个视角

[`/monitor`](../api/main.py#L257) 返回聚合后的 JSON，适合人工排查。[`/metrics`](../api/main.py#L261) 返回 Prometheus 文本，适合采集系统。

~~~python
@app.get("/monitor", dependencies=protected)
async def monitor(runtime: Resources):
    return runtime.monitor.summary()

@app.get("/metrics")
async def metrics(runtime: Resources):
    return Response(
        generate_latest(runtime.monitor.registry),
        headers={"Content-Type": CONTENT_TYPE_LATEST},
    )
~~~

`/monitor` 受管理员权限保护，`/metrics` 在应用层没有管理员依赖。项目的 [Nginx 配置](../config/nginx/nginx.conf#L115) 拒绝从代理入口读取指标，Prometheus 在 Compose 内网直接采集。独立部署时也应检查应用端口的访问范围。

<a id="collect"></a>

## 2. 采集循环，同时做三种判断

### 2.1 后台循环的边界

[`_loop`](../monitor/performance_monitor.py#L228) 每轮调用 `_collect`。采集异常会被记录，然后继续等待下一个周期。

~~~python
async def _loop(self) -> None:
    while self._active:
        try:
            await self._collect()
        except Exception as ex:
            logger.error(f"Monitor 采集异常: {ex}")
        await asyncio.sleep(self._interval)
~~~

这意味着一次采集异常不会直接终止监控任务。它也意味着指标有采集间隔。请求刚完成时，`/metrics` 的请求计数已经更新，`/monitor` 中的路由惩罚要等下一次 `_collect` 才会变化。

### 2.2 Agent 统计从哪里来

[`BaseAgent.handle`](../agents/agent_orchestrator.py#L155) 在每次 Agent 调用中更新 `AgentStats`。

~~~python
try:
    content = (await self._call_llm(req)).strip()
    if not content:
        raise ValueError("empty agent response")
    ms = (time.perf_counter() - t0) * 1000
    self.stats.success += 1
    self.stats.total_ms += ms
    ...
finally:
    self.stats.total += 1
~~~

成功请求同时增加 `success`、`total_ms` 和 `total`。失败请求只增加 `total_ms` 和 `total`。因此失败会降低成功率，但仍然计入平均延迟。

[`AgentStats`](../agents/agent_orchestrator.py#L61) 的两个派生量如下。

~~~python
@property
def success_rate(self) -> float:
    return self.success / self.total if self.total else 1.0

@property
def avg_ms(self) -> float:
    return self.total_ms / self.total if self.total else 0.0
~~~

新建 Agent 的成功率是 1.0，平均耗时是 0。这种冷启动值适合让未使用的 Agent 参与路由，但它会带来一个统计边界。少量样本不能代表稳定质量。当前实现没有最小样本数保护在路由分数里，Monitor 只在生成建议时要求 `total > 10`。

### 2.3 `_collect` 的执行顺序

[`PerformanceMonitor._collect`](../monitor/performance_monitor.py#L236) 对 Agent 和工具各走一遍。

~~~text
读取 get_stats()
  ↓
Agent 每个指标调用 AnomalyDetector.record()
  ↓
检查阈值并写 active_alerts
  ↓
更新 Prometheus Gauge
  ↓
计算 routing_penalty
  ↓
检查工具连续失败并生成建议
  ↓
写回 Orchestrator.update_routing_penalties()
  ↓
生成 Agent 路由建议
~~~

Agent 部分的核心代码如下。

~~~python
agent_stats = self._orchestrator.get_stats()
tool_stats = self._tool_manager.get_stats()
routing_penalties: Dict[str, float] = {}
self._suggestions.clear()

for agent_key, s in agent_stats.items():
    sr = s["success_rate"]
    ms = s["avg_ms"]
    for metric, value in [("agent_success_rate", sr), ("agent_avg_ms", ms)]:
        anomaly = self._detector.record(f"{metric}:{agent_key}", value)
        if anomaly:
            logger.warning(
                f"异常检测 [{agent_key}] {metric}={value:.3f} z={anomaly['z_score']}"
            )
    self._check_threshold("agent_success_rate", sr, agent_key)
    self._check_threshold("agent_avg_ms", ms, agent_key)
    self._prom["agent_success_rate"].labels(agent=agent_key).set(sr)
    self._prom["agent_latency_ms"].labels(agent=agent_key).set(ms)
    routing_penalties[agent_key] = self._routing_penalty(sr, ms)
~~~

### 2.4 阈值告警和异常检测是两套机制

阈值写在 [`THRESHOLDS`](../monitor/performance_monitor.py#L118)。

| 指标 | 触发条件 | 严重级别 |
|---|---|---|
| `agent_success_rate` | 小于 0.90 | ERROR |
| `tool_success_rate` | 小于 0.95 | WARNING |
| `agent_avg_ms` | 大于 3,000 ms | WARNING |
| `tool_avg_ms` | 大于 5,000 ms | ERROR |

阈值判断回答“是否越过业务红线”。`_check_threshold` 用 `metric:label` 作为告警键。指标恢复时立即删除对应告警。同一个指标在连续采集周期都失败时不会重复创建告警，也不会重复发送 Webhook。

Z-score 检测回答“当前值是否突然偏离自己的历史”。[`AnomalyDetector`](../monitor/performance_monitor.py#L64) 使用固定窗口，窗口不到一半时不检测，标准差为零时也不检测。

~~~python
buf = self._history[metric]
buf.append(value)
if len(buf) < self._window // 2:
    return None
mean = statistics.mean(buf)
stdev = statistics.stdev(buf) if len(buf) > 1 else 0.0
if stdev == 0:
    return None
z = abs(value - mean) / stdev
if z > self._sensitivity:
    return {
        "metric": metric,
        "value": value,
        "mean": mean,
        "z_score": round(z, 2),
        "severity": "high" if z > self._sensitivity * 1.5 else "medium",
    }
~~~

默认窗口为 60，敏感度为 2.5。当前值会先追加到窗口，再参与均值和标准差计算。实验 D 会用 12 个 1 和一个 100 展示这一点，得到 `z_score=3.18`。窗口内数据量不足时没有异常结论，不能把“没有告警”解释为“系统一定正常”。

<a id="routing"></a>

## 3. Monitor 怎样改变 Agent 的选择

### 3.1 先算 Agent 自己的 routing score

[`AgentStats.routing_score`](../agents/agent_orchestrator.py#L77) 把成功率、延迟和监控惩罚合成一个值。

~~~python
def routing_score(self) -> float:
    latency_score = 1.0 / (1.0 + self.avg_ms / 1000)
    base_score = self.success_rate * 0.7 + latency_score * 0.3
    return base_score * max(0.0, 1.0 - self.monitor_penalty)
~~~

公式写成数学形式如下。

~~~text
latency_score = 1 / (1 + avg_ms / 1000)
base_score = success_rate × 0.7 + latency_score × 0.3
routing_score = base_score × (1 - monitor_penalty)
~~~

三个权重表达了当前项目的取舍。成功率占 70%，延迟占 30%，Monitor 的惩罚最后整体折减。`monitor_penalty` 被限制在 0 到 0.9 之间，因此 Agent 不会因为监控惩罚变成负分。

手算一组数据。

| Agent | 成功率 | 平均耗时 | latency_score | base_score | 惩罚 | routing_score |
|---|---:|---:|---:|---:|---:|---:|
| healthy | 1.00 | 200 ms | 0.833 | 0.950 | 0 | 0.950 |
| slow | 0.90 | 4,000 ms | 0.200 | 0.690 | 0 | 0.690 |
| bad | 0.50 | 4,000 ms | 0.200 | 0.410 | 0 | 0.410 |
| penalized | 1.00 | 200 ms | 0.833 | 0.950 | 0.4 | 0.570 |

仅看成功率会漏掉延迟问题。仅看延迟也会漏掉失败问题。最终选择仍依赖路由目标类型，不能让高分的账单 Agent 处理技术意图。

### 3.2 Monitor 如何把表现转换成惩罚

[`_routing_penalty`](../monitor/performance_monitor.py#L302) 使用两个分段规则。

~~~python
@staticmethod
def _routing_penalty(success_rate: float, avg_ms: float) -> float:
    penalty = 0.0
    if success_rate < 0.90:
        penalty += min(0.5, (0.90 - success_rate) * 2)
    if avg_ms > 3000:
        penalty += min(0.4, (avg_ms - 3000) / 10000)
    return min(penalty, 0.9)
~~~

成功率低于 90% 才开始惩罚，最多贡献 0.5。延迟超过 3 秒才开始惩罚，最多贡献 0.4。两个部分相加后再封顶 0.9。

对于成功率 0.5、延迟 4,000 ms 的 Agent：

~~~text
成功率惩罚 = min(0.5, (0.9 - 0.5) × 2) = 0.5
延迟惩罚 = min(0.4, (4000 - 3000) / 10000) = 0.1
总惩罚 = 0.6
~~~

这是一种启发式反馈。它没有做置信区间、指数衰减和按时间窗口重算。面试中可以明确说当前实现适合演示闭环，生产环境要补充样本量、时间窗口和冷启动策略。

### 3.3 回到 Orchestrator 的 `_best_agent`

[`_best_agent`](../agents/agent_orchestrator.py#L684) 只做同类型池内的最大值选择。

~~~python
def _best_agent(self, agent_type: AgentType) -> Optional[BaseAgent]:
    agents = self._pool.get(agent_type, [])
    if not agents:
        return None
    return max(agents, key=lambda a: a.stats.routing_score())
~~~

[`_route`](../agents/agent_orchestrator.py#L611) 先通过意图选择 `AgentType`。`_best_agent` 才在该类型的多个实例里按表现选择。专属 Agent 执行失败后，[`_execute`](../agents/agent_orchestrator.py#L694) 还可以降级到 `GeneralAgent`。设置了可选步骤时限时，备用回答能使用的时间以同一个绝对截止点为准。若追踪里出现 `fallback_budget_exhausted`，说明备用生成没有可用时间或到点仍未完成。结合 `answer_unavailable`、`degraded` 和工单数量判断后续结果，不能只看 HTTP 200。见[连续对话验收](SUPPORT_JOURNEY.md)。

### 3.4 写回惩罚的时机

Monitor 计算完所有 Agent 后调用 [`update_routing_penalties`](../monitor/performance_monitor.py#L296)。

~~~python
updater = getattr(self._orchestrator, "update_routing_penalties", None)
if updater:
    updater(routing_penalties)
self._generate_routing_suggestions(agent_stats)
~~~

[`update_routing_penalties`](../agents/agent_orchestrator.py#L741) 将每个 Agent 的惩罚限制在 0 到 0.9，再写回 `AgentStats.monitor_penalty`。

因此一次失败请求不会立刻改变下一条请求的选择。流程是：

~~~text
Agent 请求失败
  → AgentStats.total 增加，success 不增加
  → 下一轮 Monitor 采集
  → 计算 penalty
  → 写回 monitor_penalty
  → 后续同类型请求重新比较 routing_score
~~~

这条链路有一个延迟窗口。采集间隔越长，路由反馈越慢。采集太频繁则会增加统计和告警开销。

<a id="alert"></a>

## 4. 告警、建议和 Webhook 不是同一个东西

### 4.1 告警如何去重和恢复

[`_check_threshold`](../monitor/performance_monitor.py#L311) 负责单个指标。

~~~python
key = f"{metric}:{label}"
if not triggered:
    self._alerts.pop(key, None)
    return
if key not in self._alerts:
    alert = Alert(
        severity=severity,
        metric=f"{metric}:{label}",
        message=f"{label} 的 {metric} = {value:.3f}，阈值 {threshold}",
        value=value,
        threshold=threshold,
    )
    self._alerts[key] = alert
    logger.warning(f"[{severity.value.upper()}] {alert.message}")
~~~

第一次越线时创建 `Alert`。同一键再次越线时不会重复创建对象。恢复时从字典删除，`summary()` 只返回当前未解决的告警。`Alert.resolved` 字段存在，但当前恢复逻辑采用删除键，返回结果中不会出现一条 resolved 记录。

### 4.2 Webhook 是异步的

如果配置了 Webhook，阈值首次触发后创建后台任务。

~~~python
if self._webhook:
    task = asyncio.create_task(self._send_webhook(alert))
    self._pending.add(task)
    task.add_done_callback(self._pending.discard)
~~~

[`_send_webhook`](../monitor/performance_monitor.py#L365) 使用 5 秒 HTTP 超时，异常只记录类型，不把 Webhook 故障传播到采集循环。`stop` 会等待 `_pending` 中的任务。这个设计让监控不会因为告警接收方变慢而阻塞路由反馈。

### 4.3 工具连续失败会生成可操作建议

工具统计中有 `consecutive_fails` 和 `circuit_state`。连续失败达到 3 次时，Monitor 添加一条优先级 9 的建议。

~~~python
if cf >= 3:
    self._add_suggestion(
        Suggestion(
            title=f"工具 {tool_name} 连续失败 {cf} 次",
            detail=f"成功率 {sr:.1%}，平均延迟 {ms:.0f}ms，熔断状态: {s['circuit_state']}",
            action="1. 检查工具依赖服务是否正常\n2. 查看错误日志\n3. 考虑增加超时时间或降级策略",
            priority=9,
        )
    )
~~~

Agent 建议要求成功率低于 0.85 且总调用数大于 10。两类建议都通过标题去重，最后按优先级降序返回前 5 条。

~~~python
def _add_suggestion(self, s: Suggestion) -> None:
    if not any(x.title == s.title for x in self._suggestions):
        self._suggestions.append(s)
        logger.info(f"优化建议 [P{s.priority}]: {s.title}")
~~~

这里的“建议”没有自动修改提示词、扩容 Agent 或重启依赖。它提供下一步排查动作，路由惩罚才是当前自动生效的动作。

### 4.4 `summary()` 的数据来源

[`summary`](../monitor/performance_monitor.py#L374) 暴露四类数据。

~~~python
return {
    "agent_stats": self._orchestrator.get_stats(),
    "tool_stats": self._tool_manager.get_stats(),
    "active_alerts": [asdict(a) for a in self._alerts.values() if not a.resolved][-10:],
    "suggestions": [
        {"title": s.title, "action": s.action, "priority": s.priority}
        for s in sorted(self._suggestions, key=lambda x: -x.priority)[:5]
    ],
}
~~~

它没有持久化历史告警，也没有返回采集时间、窗口大小或样本数。排查趋势需要配合 Prometheus 时间序列和应用日志。

<a id="eval"></a>

## 5. `/eval/run` 从 API 到评测器

### 5.1 API 先决定用例集

[`/eval/run`](../api/main.py#L267) 接受 `EvalRunInput`，默认使用内置意图和对话用例。

~~~python
cases = (
    DEFAULT_INTENT_CASES
    if body.intent_cases is None
    else [
        IntentTestCase(
            c.message,
            c.expected_intent.value,
            c.context.model_dump() if c.context else None,
        )
        for c in body.intent_cases
    ]
)
dialogs = (
    DEFAULT_DIALOG_CASES
    if body.dialog_cases is None
    else [c.model_dump(exclude_none=True) for c in body.dialog_cases]
)
~~~

演示模式有两个保护。

~~~python
if not cases and not dialogs:
    raise HTTPException(422, "评测集为空")
if settings.mode == "demo" and any(not d.get("expected") for d in dialogs):
    raise HTTPException(422, "演示模式每轮需一个 expected 关键词")
if runtime.eval_lock.locked():
    raise HTTPException(429, "已有评测正在运行")
~~~

同一个 Runtime 同时只允许一项评测。锁只保护当前进程。多副本部署需要把评测任务交给队列或使用分布式锁。

API 给评测设置了 180 秒超时，并返回 `judge` 字段。demo 返回 `keyword`，live 返回 `llm`。

### 5.2 Runtime 为什么创建独立 evaluator

[`Runtime.evaluator`](../api/service.py#L416) 使用同一个知识库客户端，但创建新的编排器和工具管理器。

~~~python
orch = AgentOrchestrator(**self.config, skill_manager=self.skills)
tools = MCPToolManager(**self.config)
tools.register(knowledge_tool(self.kb))
return EndToEndEvaluator(
    Pipeline(orch, tools),
    orch.recognizer,
    **self.config,
    baseline_path=self.settings.baseline,
)
~~~

这样评测不会污染线上聊天实例的 Agent 统计、工具缓存和熔断状态。知识库仍然是共享的，只读检索会观察当前知识内容。评测中的多轮历史由评测器自己保存，不走 `ChatService` 的 Redis 和会话锁。

### 5.3 `EndToEndEvaluator.run` 的五步

[`run`](../evaluation/evaluator.py#L281) 先准备结果容器，然后按顺序执行。

~~~text
1. 有意图用例时，计算 Accuracy 和 Macro-F1
2. 有对话用例时，逐用例逐轮调用 Orchestrator
3. 汇总平均分和通过率
4. 与 baseline 比较，找退化超过 5% 的指标
5. 生成针对低分项的建议
~~~

对应代码的骨架如下。

~~~python
if intent_cases:
    intent_metrics = await self._intent_evaluator.evaluate(intent_cases)
    passed = intent_metrics["accuracy"] >= self.PASS_THRESHOLD and not any(
        c["provider_failed"] for c in intent_metrics["cases"]
    )
    results.append(...)
if dialog_cases:
    for i, case in enumerate(dialog_cases):
        case_results = await self._evaluate_dialog_case(case, i)
        results.extend(case_results)
...
avg_scores = {k: round(statistics.mean(v), 4) for k, v in all_scores.items() if v}
if intent_metrics:
    avg_scores["intent_accuracy"] = intent_metrics["accuracy"]
passed_count = sum(1 for r in results if r.passed)
pass_rate = passed_count / len(results) if results else 0.0
regressions = self._detect_regressions(avg_scores)
recommendations = self._recommendations(avg_scores, intent_metrics)
~~~

`PASS_THRESHOLD` 是 0.75。意图评测以 accuracy 达到阈值为通过条件，对话的每一轮独立产生一个 `EvalResult`。最终 `pass_rate` 是结果条目的通过比例，单个多轮用例可能贡献多条结果。

<a id="quality"></a>

## 6. Demo、live 和多轮评测的差异

### 6.1 意图评测的真实计算

[`IntentEvaluator.evaluate`](../evaluation/evaluator.py#L190) 顺序识别每条用例，保存预测和真实标签。

~~~python
correct = sum(p == g for p, g in zip(predictions, ground_truth))
accuracy = correct / len(predictions) if predictions else 0.0
labels = sorted(set(ground_truth + predictions))
...
macro_f1 = statistics.mean(v["f1"] for v in per_class.values()) if per_class else 0.0
~~~

Accuracy 是总体正确率。Macro-F1 先计算每个标签的 F1，再对标签做等权平均。类别数量不平衡时，Macro-F1 能提醒你某个小类是否被完全忽略。内置 8 条意图用例目前每类一条，Accuracy 和 Macro-F1 都是 1.0 只能说明这组小样本通过。

每条结果还包含 `confidence` 和 `provider_failed`。即使分类结果碰巧正确，供应商失败也会让意图评测结果不通过。

### 6.2 Demo 对话只做确定性关键词判断

[`_evaluate_dialog_case`](../evaluation/evaluator.py#L371) 为每条用例建立 `conv_id`、`user_id` 和本地 `history`。每一轮调用 Orchestrator 后，把回答追加到 `history`。

~~~python
if self.demo:
    expected = case.get("expected") or []
    if len(expected) != len(questions):
        raise ValueError("demo 评测需为每轮提供 expected 关键词")
    matched = expected[turn_idx] in actual_answer
    measures = {"expected_match": float(matched)}
    passed = matched
    judge_failed = False
    judge_error = None
...
passed = passed and not orch_result.degraded
history.append({"role": "user", "content": question})
history.append({"role": "assistant", "content": actual_answer})
~~~

Demo 的优势是没有外部模型费用，结果可重复，失败原因容易定位。它测的是预先指定词是否出现在回答中，以及 Orchestrator 是否降级。它没有理解同义表达、事实细节和语气质量。

多轮 case 的 `expected` 也必须按轮提供。比如两轮退款追问要分别给“审核”和“5-7”。只有第二轮命中并不能让第一轮通过。

### 6.3 Live 使用 LLM-as-Judge

live 模式调用 [`LLMJudge.judge`](../evaluation/evaluator.py#L133)，要求模型从四个维度返回 0 到 1 的 JSON。

| 维度 | 问题 |
|---|---|
| relevance | 回答是否针对用户问题 |
| accuracy | 信息是否准确 |
| completeness | 是否完整解决需求 |
| helpfulness | 用户能否据此行动 |

[`QualityScores.overall`](../evaluation/evaluator.py#L82) 取四项算术平均。总分达到 0.75 且 Judge 没失败才算通过。

Judge 解析时会检查每个字段是整数或浮点数，并且处于 0 到 1。异常、JSON 不完整或字段越界时返回 4 个 0，同时设置 `judge_failed=True`。

~~~text
except Exception as ex:
    logger.warning("LLM Judge 失败 %s", type(ex).__name__)
    return QualityScores(
        0,
        0,
        0,
        0,
        judge_failed=True,
        error=type(ex).__name__,
    )
~~~

这是一种 fail-closed 设计。供应商错误不会被当作高质量回答。它仍然有模型偏差、提示词偏差和随机性，需要人工标注集校准。

### 6.4 评测路径与线上聊天路径不完全相同

评测器在 [`_evaluate_dialog_case`](../evaluation/evaluator.py#L371) 内部维护：

- `history` 的最近 6 条消息
- `context` 的最近 8 条消息格式化文本
- 同一个 case 的 `user_id` 和 `conv_id`

它调用 [`Pipeline`](../api/service.py#L429)，因此保留意图、检索和 Agent 编排逻辑。它没有调用 `ChatService.answer`，不会经过会话锁、Redis `get_context`、`add_turn` 和后台画像任务。

因此有两条结论。

1. `/eval/run` 通过不能证明 Redis 故障恢复、会话串行和压缩写回正确。
2. 存储测试通过不能证明回答内容满足质量要求。

还要单独验证模型实际收到的历史。`/eval/run` 管理的是评测题里的合成历史，跳过 [`_attach_history`](../api/service.py#L224)。[隐私评测](PRIVACY_EVALUATION.md) 因此从 `/chat` 进入，检查意图、改写、重排和回答阶段的模型参数，并另查 HTTP 返回体。只检查最后一条回答会漏掉上游已经收到的资料。

本项目把两类验证分开，使用 [第四讲的记忆测试](LEARNING_04_REDIS_MEMORY_CONTEXT.md#practice) 和本讲的评测实验共同覆盖。

<a id="regression"></a>

## 7. 基线回归和建议怎样帮助定位问题

### 7.1 baseline 只比较已有的共同指标

[`_detect_regressions`](../evaluation/evaluator.py#L476) 读取初始化时加载的上一份报告。

~~~python
for metric, value in current.items():
    if metric in prev and prev[metric] > 0:
        delta = (value - prev[metric]) / prev[metric]
        if delta < -0.05:
            regressions.append(
                f"{metric}: {prev[metric]:.3f} → {value:.3f} (退化 {abs(delta):.1%})"
            )
~~~

判断条件是相对下降超过 5%。因此：

~~~text
baseline = 0.80，current = 0.75
delta = (0.75 - 0.80) / 0.80 = -6.25%
判定为回归
~~~

`prev[metric] == 0` 时跳过，新增指标没有历史值时也跳过。它比较的是 `avg_scores` 中的键，不直接比较每个 case，也不检查样本规模变化。基线文件损坏时记录警告并按没有基线处理。

### 7.2 推荐项来自当前低分

[`_recommendations`](../evaluation/evaluator.py#L492) 用固定阈值生成动作建议。

| 触发条件 | 建议方向 |
|---|---|
| `intent_accuracy < 0.90` | 增加 Few-shot 或补充低 F1 类别数据 |
| `relevance < 0.75` | 检查 system prompt 是否聚焦 |
| `completeness < 0.75` | 要求回答提供完整解决方案 |
| `helpfulness < 0.75` | 要求回答提供具体操作步骤 |
| 没有低分项 | 继续保持 |

低分项可以同时出现，因此一份报告可能有多条建议。只要有任何失败或回归，`run` 会移除“所有指标均达标”的泛化建议。

### 7.3 读取报告要结合三层证据

当 pass rate 下降时，建议按以下顺序定位。

~~~text
评测报告
  ↓
intent_accuracy / Macro-F1
  ↓
每个 EvalResult 的 metadata
  ├── question
  ├── response
  ├── intent
  ├── agent_type
  ├── degraded
  └── trace
  ↓
回到具体模块
  ├── 意图错误 → IntentRecognizer
  ├── sources 或 trace 异常 → Pipeline / ToolManager / KnowledgeBase
  ├── agent_type 不对 → AgentOrchestrator
  ├── degraded=true → 监控、超时或依赖故障
  └── answer 关键词缺失但链路正常 → Agent prompt 或知识内容
~~~

一条 `pass_rate=1` 的小样本报告只能证明这批用例通过。它不能证明线上分布、成本、P95 延迟和安全边界都满足目标。面试时应主动说出评测集规模、是否使用真实模型、是否包含人工标注和是否做重复运行。

### 7.4 当前实现的优化空间

| 当前实现 | 影响 | 可验证的后续改进 |
|---|---|---|
| Agent 统计是进程内累计值 | 多实例之间无法合并 | 写入 Prometheus 或时序数据库，按实例和版本聚合 |
| 路由分数没有样本量和时间衰减 | 新 Agent 可能凭默认 1.0 参与竞争，旧故障影响较久 | 增加最小样本、滑动窗口和 EWMA |
| 告警只保存活动集合 | 重启后历史告警丢失 | 交给 Alertmanager 或事件存储 |
| Demo 对话用关键词判定 | 同义回答可能被误判 | 引入人工标注、规则断言和可校准的 Judge |
| LLM Judge 是单模型 | 评审有偏差 | 多评审、人工抽检、固定温度和版本锁定 |
| baseline 只比较均值 | 尾部退化可能被平均值掩盖 | 增加 P95、分层指标、每类召回与置信区间 |
| 评测绕过 Redis 和 ChatService | 存储与线上链路没有被评估 | 增加 HTTP 级回归和故障演练 |


<a id="labs"></a>

## 8. 九个可独立运行的离线实验

在 **EchoMind 项目根目录**打开 PowerShell。使用项目已有的 `.venv-win`。每个折叠块都包含一条完整命令，复制整个块即可运行。

- HTTP 实验使用真实 FastAPI 生命周期和 ASGI 客户端。
- 监控实验使用独立的 `PerformanceMonitor` 或临时 demo Runtime。
- LLM Judge 实验使用进程内假客户端，不连接付费模型。
- 所有临时 Chroma 集合和数据目录都会在实验结束时清理。
- 实验 C、E 可能出现 Chroma 对 `n_results` 的提示日志，这不是断言失败。



<a id="lab-a"></a>

### A. 观察请求状态和 Prometheus 计数

对应[第 1 节](#request)。发送一条账单、一条技术和一条问候请求，再读取 `/monitor` 与 `/metrics`。

<details>
<summary>展开实验 A 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import chromadb
from core.settings import Settings

sys.path.insert(0, str(Path("tests").resolve()))
from conftest import session

async def main():
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    with tempfile.TemporaryDirectory(prefix="lesson5-") as tmp:
        with patch("mcp.knowledge_base.connect_chroma", return_value=db):
            async with session(Settings(data_dir=Path(tmp))) as (http, rt):
                first = (await http.get("/monitor")).json()
                print("启动时", {k: first[k] for k in ("agent_stats", "tool_stats")})
                for q in ("申请退款", "应用登录报错", "你好"):
                    result = (await http.post("/chat", json={"message": q})).raise_for_status().json()
                    print("chat", q, result["agent_type"], result["latency_ms"], result["degraded"])
                after = (await http.get("/monitor")).json()
                print("监控字段", list(after), "Agent", after["agent_stats"])
                print("Tool", after["tool_stats"])
                metrics = (await http.get("/metrics")).text
                for line in metrics.splitlines():
                    if line.startswith(("echomind_chat_requests_total", "echomind_chat_duration_seconds_count")):
                        print(line)
                assert after["agent_stats"]["billing_0"]["total"] == 1
                assert after["agent_stats"]["technical_0"]["total"] == 1
                assert after["agent_stats"]["general_0"]["total"] == 1
                assert after["tool_stats"]["knowledge_search"]["total"] == 2
                assert 'echomind_chat_requests_total{status="ok"} 3.0' in metrics
                assert "echomind_chat_duration_seconds_count 3.0" in metrics

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　Agent 三类各执行 1 次，知识工具执行 2 次，`echomind_chat_requests_total{status="ok"}` 为 3.0。

<a id="lab-b"></a>

### B. 手算路由分数

对应[第 3 节](#routing)。用四组成功率、延迟和惩罚计算 `routing_score`。

<details>
<summary>展开实验 B 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
from agents.agent_orchestrator import AgentStats
def show(total, success, ms, penalty=0):
    s = AgentStats(total=total, success=success, total_ms=ms * total,
                   monitor_penalty=penalty)
    latency = 1 / (1 + s.avg_ms / 1000)
    base = s.success_rate * .7 + latency * .3
    print(total, success, ms, penalty,
          "success_rate=", round(s.success_rate,3),
          "latency_score=", round(latency,3),
          "base=", round(base,3),
          "routing=", round(s.routing_score(),3))
    return s
healthy = show(20, 20, 200)
slow = show(20, 18, 4000)
bad = show(20, 10, 4000)
penalized = show(20, 20, 200, .4)
penalty = min(.5, (.9 - bad.success_rate) * 2) + min(.4, (bad.avg_ms - 3000) / 10000)
print("monitor penalty bad", round(penalty,3))
assert healthy.routing_score() > slow.routing_score() > bad.routing_score()
assert penalized.routing_score() < healthy.routing_score()
assert round(penalty,3) == .6
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　healthy 为 0.950，slow 为 0.690，bad 为 0.410，惩罚 0.4 的 healthy 为 0.570。

<a id="lab-c"></a>

### C. 模拟 Monitor 告警和恢复

对应[第 2、4 节](#collect)。让 Agent 成功率 0.5、平均耗时 4 秒，再恢复到 1.0 和 2 ms。

<details>
<summary>展开实验 C 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio, json
from types import SimpleNamespace
from monitor.performance_monitor import PerformanceMonitor

async def main():
    stats = {"technical_0": {"total": 20, "success_rate": .5, "avg_ms": 4000,
                            "routing_score": .7}}
    penalties = {}
    orch = SimpleNamespace(get_stats=lambda: stats,
                           update_routing_penalties=penalties.update)
    tools = SimpleNamespace(get_stats=lambda: {})
    monitor = PerformanceMonitor(orch, tools)
    await monitor._collect()
    summary = monitor.summary()
    print("penalty", penalties["technical_0"])
    print("alerts", [(a["metric"], a["severity"]) for a in summary["active_alerts"]])
    print("suggestions", summary["suggestions"])
    assert penalties["technical_0"] == .6
    assert len(summary["active_alerts"]) == 2
    assert summary["suggestions"]
    stats["technical_0"].update(success_rate=1.0, avg_ms=2)
    await monitor._collect()
    print("recovered", penalties["technical_0"], monitor.summary()["active_alerts"])
    assert penalties["technical_0"] == 0 and not monitor.summary()["active_alerts"]
asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　第一次采集得到 ERROR 和 WARNING 两条告警，惩罚 0.6，并生成低成功率建议。恢复后惩罚为 0，活动告警为空。

<a id="lab-d"></a>

### D. 复现 Z-score 异常

对应[第 2.4 节](#collect)。先写入 12 个延迟 1，再写入 100。

<details>
<summary>展开实验 D 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
from monitor.performance_monitor import AnomalyDetector
detector = AnomalyDetector(window=12)
for _ in range(12):
    detector.record("latency", 1)
print("warmup", detector.record("latency", 1))
anomaly = detector.record("latency", 100)
print("anomaly", anomaly)
assert anomaly and anomaly["metric"] == "latency" and anomaly["value"] == 100
assert anomaly["z_score"] > 2.5
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　异常记录的 z-score 为 3.18，严重级别为 medium。

<a id="lab-e"></a>

### E. 运行默认 demo 评测

对应[第 5、6 节](#eval)。通过真实应用接口调用 `/eval/run`。

<details>
<summary>展开实验 E 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import chromadb
from core.settings import Settings

sys.path.insert(0, str(Path("tests").resolve()))
from conftest import session

async def main():
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    with tempfile.TemporaryDirectory(prefix="lesson5-") as tmp:
        with patch("mcp.knowledge_base.connect_chroma", return_value=db):
            async with session(Settings(data_dir=Path(tmp))) as (http, rt):
                report = (await http.post("/eval/run", json={})).raise_for_status().json()
                print("judge", report["judge"], "total", report["total"], "passed", report["passed"],
                      "pass_rate", report["pass_rate"])
                print("scores", report["avg_scores"])
                print("regressions", report["regressions"])
                print("recommendations", report["recommendations"])
                assert report["judge"] == "keyword"
                assert report["total"] == report["passed"] == 8
                assert report["pass_rate"] == 1
                assert report["avg_scores"]["intent_accuracy"] == 1
                assert report["regressions"] == []

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　judge 为 `keyword`，8 条结果全部通过，pass_rate 为 1.0，intent_accuracy 为 1.0。

<a id="lab-f"></a>

### F. 自定义多轮评测和输入保护

传入两轮“你好、申请退款”，再发送空集、缺少 expected 和无 expected 的 demo 用例。

<details>
<summary>展开实验 F 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import chromadb
from core.settings import Settings

sys.path.insert(0, str(Path("tests").resolve()))
from conftest import session

async def main():
    db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    with tempfile.TemporaryDirectory(prefix="lesson5-") as tmp:
        with patch("mcp.knowledge_base.connect_chroma", return_value=db):
            async with session(Settings(data_dir=Path(tmp))) as (http, rt):
                ok = (await http.post("/eval/run", json={
                    "intent_cases": [],
                    "dialog_cases": [{"turns": ["你好", "申请退款"],
                                      "expected": ["您好", "审核"]}]
                })).raise_for_status().json()
                print("custom", ok["total"], ok["passed"], ok["results"][0]["test_id"],
                      ok["results"][1]["metadata"]["turn"])
                assert ok["total"] == 2 and ok["passed"] == 2
                for payload in (
                    {"intent_cases": [], "dialog_cases": []},
                    {"dialog_cases": [{}]},
                    {"dialog_cases": [{"question": "你好"}]},
                ):
                    r = await http.post("/eval/run", json=payload)
                    print("invalid", r.status_code, r.json().get("detail"))
                    assert r.status_code == 422

asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　两轮结果全部通过，错误请求分别返回 422。

<a id="lab-g"></a>

### G. 验证 LLM Judge 的成功与 fail-closed

对应[第 6.3 节](#quality)。假客户端返回合法 JSON，再返回越界字段。

<details>
<summary>展开实验 G 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
from types import SimpleNamespace
from evaluation.evaluator import LLMJudge

class FakeMessages:
    def __init__(self, content):
        self.content = content
    async def create(self, **kwargs):
        print("judge prompt chars", len(kwargs["messages"][0]["content"]))
        return SimpleNamespace(content=self.content)

class FakeClient:
    def __init__(self, content):
        self.messages = FakeMessages(content)

async def main():
    good = await LLMJudge(
        FakeClient([{"type": "text", "text":
                    '{"relevance":0.9,"accuracy":1,"completeness":0.8,"helpfulness":0.7}'}]),
        "test",
    ).judge("退款", "请等待审核", "退款政策")
    print("good", good, good.overall)
    assert not good.judge_failed and round(good.overall, 3) == .85
    bad = await LLMJudge(
        FakeClient([{"type": "text", "text": '{"relevance":2}'}]), "test"
    ).judge("退款", "答复")
    print("bad", bad.judge_failed, bad.overall, bad.error)
    assert bad.judge_failed and bad.overall == 0 and bad.error == "ValueError"
asyncio.run(main())
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　合法评分 overall 为 0.85。越界输入得到 judge_failed=true、overall=0、error=ValueError。

<a id="lab-h"></a>

### H. 复现 baseline 回归和建议

对应[第 7 节](#regression)。准备一份临时基线，让当前 intent_accuracy 从 1.0 降到 0.8。

<details>
<summary>展开实验 H 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import json, tempfile
from pathlib import Path
from types import SimpleNamespace
from evaluation.evaluator import EndToEndEvaluator
from core.intent_recognizer import IntentRecognizer

baseline = {
    "timestamp": "old", "total": 2, "passed": 2, "pass_rate": 1,
    "avg_scores": {"intent_accuracy": 1.0, "relevance": .9, "helpfulness": .8},
    "regressions": [], "recommendations": [], "results": []
}
with tempfile.TemporaryDirectory(prefix="lesson5-") as tmp:
    path = Path(tmp) / "baseline.json"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    ev = EndToEndEvaluator(
        SimpleNamespace(), IntentRecognizer(""), api_key="", baseline_path=path
    )
    current = {"intent_accuracy": .8, "relevance": .86, "helpfulness": .7}
    regressions = ev._detect_regressions(current)
    recommendations = ev._recommendations(
        {**current, "completeness": .6}, {"accuracy": .8}
    )
    print("regressions", regressions)
    print("recommendations", recommendations)
    assert len(regressions) == 2
    assert any("intent_accuracy" in x and "20.0%" in x for x in regressions)
    assert any("意图识别准确率" in x for x in recommendations)
    assert any("完整性偏低" in x for x in recommendations)
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　检测到 20.0% 的意图退化和 12.5% 的 helpfulness 退化，并生成意图、完整性和有用性建议。

<a id="lab-i"></a>

### I. 观察 Monitor 让坏 Agent 降权

给同类技术 Agent 一个健康实例和一个成功率 0.5、延迟 4 秒的实例，让 Monitor 采集一次。

<details>
<summary>展开实验 I 的 PowerShell 代码</summary>

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
from types import SimpleNamespace
from agents.agent_orchestrator import AgentOrchestrator, AgentStats, AgentType
from monitor.performance_monitor import PerformanceMonitor

def agent(total, success, ms):
    return SimpleNamespace(stats=AgentStats(total=total, success=success,
                                            total_ms=ms * total),
                           agent_type=AgentType.TECHNICAL)
good = agent(20, 20, 200)
bad = agent(20, 10, 4000)
orch = AgentOrchestrator(api_key="")
orch._pool = {AgentType.TECHNICAL: [good, bad]}
tools = SimpleNamespace(get_stats=lambda: {})
monitor = PerformanceMonitor(orch, tools)
print("before", [round(a.stats.routing_score(), 3) for a in orch._pool[AgentType.TECHNICAL]])
assert orch._best_agent(AgentType.TECHNICAL) is good
# Feed the same online stats to the monitor under the keys generated by get_stats.
def stats():
    return {
        "technical_0": {"total": 20, "success_rate": 1.0, "avg_ms": 200,
                        "routing_score": good.stats.routing_score()},
        "technical_1": {"total": 20, "success_rate": .5, "avg_ms": 4000,
                        "routing_score": bad.stats.routing_score()},
    }
orch.get_stats = stats
import asyncio
asyncio.run(monitor._collect())
print("after", [round(a.stats.routing_score(), 3) for a in orch._pool[AgentType.TECHNICAL]])
print("selected", orch._best_agent(AgentType.TECHNICAL) is good)
assert good.stats.monitor_penalty == 0
assert bad.stats.monitor_penalty == .6
assert orch._best_agent(AgentType.TECHNICAL) is good
'@ | .\.venv-win\Scripts\python.exe -X utf8 -
~~~

</details>

**核对结果**　坏实例惩罚为 0.6，routing_score 从 0.410 降到 0.164，`_best_agent` 仍选择健康实例。

<a id="practice"></a>

## 9. 断点、回归测试与面试自测

### 9.1 IDE 断点顺序

先运行 [`test_monitor_recovery_and_penalty`](../tests/test_resilience.py#L161)，再运行 [`test_demo_evaluation_read_only`](../tests/test_api_models.py#L243)。两条测试分别对应在线反馈和离线评测隔离。

| 断点 | 观察变量 | 要说明的行为 |
|---|---|---|
| [`ChatService.answer`](../api/service.py#L199) | `status`、`reason`、`elapsed` | 本轮最终状态和墙钟延迟如何确定 |
| [`PerformanceMonitor.observe`](../monitor/performance_monitor.py#L186) | `status`、Prometheus counter | 每个请求如何进入计数器 |
| [`PerformanceMonitor._loop`](../monitor/performance_monitor.py#L228) | `_active`、`_interval` | 后台采集如何持续和停止 |
| [`_collect`](../monitor/performance_monitor.py#L243) | `agent_stats`、`tool_stats` | Monitor 读取哪些累计状态 |
| [`_routing_penalty`](../monitor/performance_monitor.py#L302) | `sr`、`ms`、返回值 | 成功率和延迟如何转成惩罚 |
| [`update_routing_penalties`](../agents/agent_orchestrator.py#L741) | `monitor_penalty` | 惩罚怎样回写 Agent |
| [`_best_agent`](../agents/agent_orchestrator.py#L684) | 每个 Agent 的 `routing_score()` | 同类型池如何选实例 |
| [`/eval/run`](../api/main.py#L267) | `cases`、`dialogs`、`eval_lock` | 评测集和并发限制 |
| [`EndToEndEvaluator.run`](../evaluation/evaluator.py#L281) | `intent_metrics`、`avg_scores` | 评测结果如何汇总 |
| [`_detect_regressions`](../evaluation/evaluator.py#L476) | `prev`、`current`、`delta` | 为什么某指标被判退化 |
| [`LLMJudge.judge`](../evaluation/evaluator.py#L133) | 原始 JSON 和 `QualityScores` | 评分失败为什么归零 |

### 9.2 本讲相关测试

在项目根目录运行下面的命令。

~~~powershell
$tests = @(
  'tests/test_resilience.py::test_monitor_recovery_and_penalty'
  'tests/test_resilience.py::test_judge_fails_closed'
  'tests/test_api_models.py::test_end_to_end_retrieval_and_metrics'
  'tests/test_api_models.py::test_demo_evaluation_read_only'
  'tests/test_orchestrator.py::test_failed_specialist_falls_back_to_general'
)
.\.venv-win\Scripts\python.exe -X utf8 -m pytest -q --tb=short @tests
~~~

第五讲撰写时，专项验证 7 项通过，包含 Judge 失败分支。最新的跨平台全量回归结果及上游警告见[物流实战报告](LEARNING_07_LOGISTICS_IMPLEMENTATION.md)。

测试要分三层看。

| 测试层 | 证明什么 | 不能证明什么 |
|---|---|---|
| 单元测试 | 公式、阈值、fail-closed 和建议分支 | 真实请求链路和部署网络 |
| HTTP 集成测试 | `/monitor`、`/metrics`、`/eval/run` 和请求状态 | 真实供应商的长期质量 |
| Compose 故障演练 | Redis、Chroma、Prometheus 依赖恢复 | 真实生产流量和多副本竞争 |

### 9.3 一分钟面试回答

> 系统把在线运行和离线评测分成两条闭环。聊天结束时，`ChatService.answer` 在 finally 中记录 status、整轮延迟和升级原因。Monitor 每隔 10 秒读取 `AgentStats` 和工具统计，按成功率和平均延迟计算路由惩罚，并把惩罚回写到 `AgentStats`。Orchestrator 在同类型 Agent 中按 `routing_score` 选择实例，专属 Agent 失败时再降级到 `GeneralAgent`。阈值告警负责业务红线，滑动窗口 Z-score 负责突变检测，Prometheus 保存可查询的时间序列。离线评测同时检查意图 Accuracy、Macro-F1 和对话结果。demo 用确定性关键词，live 用四维 LLM Judge，并用 baseline 检查超过 5% 的相对退化。评测器使用独立的 Orchestrator 和工具缓存，因此不会污染线上统计，但它绕过 Redis 和 ChatService，需要额外的 HTTP 与故障测试补足。

### 9.4 面试追问自测

<details>
<summary>1. 为什么请求结束时已经有指标，Monitor 还要每 10 秒采集？</summary>

请求级指标和 Agent 级运行统计用途不同。`observe` 直接记录请求计数与延迟。`_collect` 读取 Agent 和工具累计状态，计算路由惩罚、告警和建议。两者不能互相替代。

</details>

<details>
<summary>2. 一个 Agent 刚启动，为什么 success_rate 是 1.0？</summary>

`AgentStats.success_rate` 在 `total == 0` 时返回 1.0，`avg_ms` 返回 0。它是冷启动默认值。当前实现没有在路由选择中加入最小样本保护，这是生产优化点。

</details>

<details>
<summary>3. 阈值告警和 Z-score 告警各自发现什么？</summary>

阈值发现绝对值越过业务红线，例如成功率低于 0.90。Z-score 发现相对于该指标历史窗口的突变。数据不足或标准差为零时，Z-score 不给结论。

</details>

<details>
<summary>4. 为什么坏 Agent 没有被立即摘除？</summary>

Monitor 只写入惩罚，`_best_agent` 仍会把它留在候选池。成功率和延迟恢复后惩罚可以回到 0。完全摘除需要健康检查、熔断或实例生命周期管理。

</details>

<details>
<summary>5. `pass_rate=1` 能说明 Agent 质量稳定吗？</summary>

不能。它只说明当前评测集的结果条目通过。还要看样本规模、类别分布、真实模型或关键词判定、重复运行、人工标注、P95 延迟、费用和安全测试。

</details>

<details>
<summary>6. 为什么 demo 评测不能替代 LLM Judge？</summary>

demo 只检查 expected 关键词是否出现在回复中，并检查是否降级。它可重复且不产生模型费用，但无法理解同义表达、事实准确性和回答完整性。

</details>

<details>
<summary>7. 为什么 LLM Judge 失败时返回 0 分？</summary>

评分失败会设置 `judge_failed=True` 并返回四个零，调用方不会把供应商异常算成高质量回答。这是 fail-closed 选择，但仍需要人工抽检和模型偏差校准。

</details>

<details>
<summary>8. baseline 下降 5% 是百分点还是相对比例？</summary>

是相对比例。0.80 降到 0.75 的变化是 `(0.75 - 0.80) / 0.80 = -6.25%`，会触发回归。绝对下降 0.05 在不同基线下代表的相对影响不同。

</details>

**下一讲的衔接点**　从 [Runtime.open](../api/service.py#L336) 和 [docker-compose.yml](../docker-compose.yml#L4) 继续，阅读 [第六讲 · Docker Compose、Nginx、健康探针与故障恢复](LEARNING_06_DEPLOYMENT_NGINX_RECOVERY.md)。
