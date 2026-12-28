
# EchoMind 第六讲 · Docker Compose、Nginx、健康探针与故障恢复

[第一讲 · 启动与编排](LEARNING_01_STARTUP_REQUEST_ORCHESTRATOR.md) · [第二讲 · 意图识别](LEARNING_02_INTENT_RECOGNIZER.md) · [第三讲 · 混合检索](LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md) · [第四讲 · 记忆](LEARNING_04_REDIS_MEMORY_CONTEXT.md) · [第五讲 · 监控与评测](LEARNING_05_MONITOR_ROUTING_EVALUATION.md) · [项目首页](../README.md)

> 用户正在追问退款进度，Redis 恰好停了。客服还能回答吗？监控显示 up=1，值班同学能宣布服务恢复吗？

这讲沿部署启动、边缘代理、探针和故障恢复的代码顺序阅读。前半部分先给出本次本机演练结果，后半部分再解释每个结果由哪些文件共同决定。

| 时刻 | GET /health | GET /ready | 用户操作 | 应用结果 | Prometheus |
|---|---:|---:|---|---|---|
| 正常 | 200 | 200 | 申请退款 | 200 · billing · degraded=false | up=1 |
| 停 Redis | 200 | 503 | 退款要多久 | 200 · billing · degraded=true | up=1 |
| Redis 恢复 | 200 | 200 | 那多久能到账 | 200 · billing · degraded=false | up=1 |
| 停 Chroma | 200 | 503 | 热查询后换新查询 | 热查询 200，新查询 503 | up=1 |
| Chroma 仍停 | 200 | 503 | 两次转人工，再查单 | 同一工单号，查到 open | up=1 |
| Chroma 恢复 | 200 | 200 | 重试新查询 | 200 | up=1 |

health 看进程是否还能响应，ready 看运行时和存储探测，up 看 Prometheus 是否抓到指标，degraded 记录本轮是否走了降级路径。四个信号可能同时不同。

| 学习目标 | 阅读入口 |
|---|---|
| 五个容器和镜像构建 | [1. 服务与镜像](#stack) |
| Runtime 的启动顺序和持久化 | [2. 启动与数据](#startup) |
| Nginx 转发、限流和请求编号 | [3. Nginx 链路](#edge) |
| 四种健康信号 | [4. 探针与指标](#probes) |
| Redis、Chroma 中断恢复 | [5. 故障脚本](#recovery) |
| live 配置和安全边界 | [6. 线上配置](#live) |
| 实验与测试命令 | [7. 实践](#labs) |
| 面试回答模板 | [8. 自测](#interview) |

<a id="stack"></a>

## 1. 从一条启动命令拆出五个服务

### 1.1 两个视角画部署图

打开 [docker-compose.yml](../docker-compose.yml#L4)。下图按实际访问方向画。方括号依次是默认端口和本讲实际端口。

~~~text
宿主机                                 Compose echomind-network
客户端 → 127.0.0.1:8080/18161 ───────► nginx:80
脚本   → 127.0.0.1:8000/18160 ───────► echomind:8000
                                            ├─ redis:6379
                                            ├─ chromadb:8000
                                            └─ SQLite 文件
浏览器 → 127.0.0.1:9090/19160 ───────► prometheus:9090
Prometheus ───────────────────────────► echomind:8000/metrics
~~~

同样是 8000，echomind:8000 和 chromadb:8000 属于不同容器。容器间按服务名和容器端口通信，主机映射端口只影响主机发起的请求。参见 [Compose 网络说明](https://docs.docker.com/compose/how-tos/networking/)。

- 要经过 Nginx，演示脚本用 18161。
- 应用访问 Redis 使用 [REDIS_URL](../docker-compose.yml#L99) 的 redis:6379/0。应用容器中的 localhost 指回应用自己。
- Prometheus 使用 [echomind:8000](../config/prometheus.yml#L12) 抓取，不经过 Nginx。

### 1.2 build target 选中了什么

应用服务的 build 段选择 target: production。沿 [Dockerfile](../Dockerfile#L5) 看四个阶段。

| 阶段 | 关键动作 | 作用 |
|---|---|---|
| base | Python 3.12 slim、工作目录、curl | 统一运行环境和探针命令 |
| dependencies | 安装 requirements，预热 ONNX 嵌入模型 | 复用依赖层，避免运行时首次下载模型 |
| sources | 只复制 agents、api、core 等业务目录 | 配合 [.dockerignore](../.dockerignore#L1) 排除环境文件和运行产物 |
| production | 复制依赖、模型缓存和源码，使用 UID 1000 | 生产运行时不需要测试依赖，也不使用 root |

production 镜像和 live 模式是两个独立开关。此次镜像使用 production，容器环境使用 demo，因此没有调用外部 LLM。全新机器首次构建仍可能下载基础镜像、Python 包和模型。可用 [实验 G](#lab-g) 单独验证 ONNX 路径。

<a id="startup"></a>

## 2. 从容器启动跟到 Runtime.open

### 2.1 启动依赖

~~~text
redis 健康 ───────┐
                 ├─► echomind 启动 ─► /ready 通过 ─► nginx 启动
chromadb 健康 ────┘
prometheus 独立启动 ─────────────────────► 周期抓取 echomind
~~~

[echomind 的 depends_on](../docker-compose.yml#L109) 等待 Redis 和 Chroma 的 service_healthy。[Nginx 的依赖](../docker-compose.yml#L132) 再等待应用健康。service_healthy 的启动顺序见 [Docker Compose 官方文档](https://docs.docker.com/compose/how-tos/startup-order/)。

启动等待只保证启动阶段的顺序。运行一段时间后手动停 Redis，应用进程不会因此自动退出。restart: unless-stopped 也不会修复数据或切换请求路径。

### 2.2 Python 入口

[Dockerfile 最后一行](../Dockerfile#L85) 执行 uvicorn api.main:app。模块导入会执行 [app = create_app()](../api/main.py#L305)，进入 lifespan 后才由 [Runtime.open](../api/service.py#L327) 真正打开资源。

建议按这个顺序打断点。

1. [设置模式和模型客户端](../api/service.py#L331)，demo 不创建外部模型客户端。
2. [加载 Skills 和知识库](../api/service.py#L349)，远程 Chroma 使用 chromadb:8000，demo 使用本地嵌入配置。
3. [创建 MemoryManager](../api/service.py#L361)，工作记忆可连接 Redis，情景集合复用 Chroma 客户端。
4. [打开工单、工具和 AgentOrchestrator](../api/service.py#L374)，knowledge_search 绑定当前知识库。
5. [启动监控并 yield runtime](../api/service.py#L404)，请求开始时才能通过 request.app.state.runtime 取得资源。

AsyncExitStack 按注册逆序释放资源。初始化中途失败时，已登记的资源也会执行清理。

### 2.3 哪些数据能跨应用容器替换

| 数据 | 当前存放 | 替换应用容器后 |
|---|---|---|
| 工作记忆和摘要 | Redis AOF、redis-data 卷 | 沿用 Redis，未过期数据可读 |
| 知识、情景记忆和画像 | Chroma、chromadb-data 卷 | 重新连接集合 |
| 工单和审计事件 | runtime-data 卷中的 SQLite | 沿用同一运行模式和路径 |
| FTS5 关键词索引 | 进程内 SQLite | 从 Chroma 分批重建 |
| 工具缓存、锁、Agent 统计 | 应用进程内存 | 新进程重新初始化 |
| Prometheus 历史样本 | prometheus-data 卷 | 历史采样保留，应用内计数会重置 |

工单表是业务数据，关键词索引是可重建的派生数据。两者都叫 SQLite，但恢复策略不同。本次测试先创建随机工单和文档，再替换应用容器，二者仍可读取。



<a id="edge"></a>

## 3. 一条请求怎样穿过 Nginx

### 3.1 先看 Nginx 做了什么

打开 [配置文件](../config/nginx/nginx.conf#L62)。请求进入 `location /` 后，Nginx 做四件事。

1. 用 `limit_req` 按客户端地址限制请求速率，超过 `burst=20` 的短时突发返回 429。
2. 用 `limit_conn` 限制同一客户端最多 10 条并发连接。
3. 用 `proxy_pass http://echomind_backend` 转发到 Compose 网络里的 `echomind:8000`。
4. 把 Host、客户端地址和转发协议写入请求头，并把连接超时、读取超时限制在网关层。

~~~nginx
limit_req_zone $binary_remote_addr zone=api_limit:10m rate=10r/s;
limit_conn_zone $binary_remote_addr zone=conn_limit:10m;

location / {
    limit_req zone=api_limit burst=20 nodelay;
    limit_conn conn_limit 10;
    proxy_pass http://echomind_backend;
    proxy_set_header Host $http_host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_read_timeout 190s;
}
~~~

`rate=10r/s` 只描述稳定速率，`burst` 允许短时间积压。`nodelay` 让突发请求直接处理或拒绝，不在 Nginx 中排队。连接限制针对正在处理的连接，和应用内的会话锁是两层不同的控制。具体语义见 [Nginx 请求限流](https://nginx.org/en/docs/http/ngx_http_limit_req_module.html) 和 [连接限制](https://nginx.org/en/docs/http/ngx_http_limit_conn_module.html)。

`proxy_read_timeout 190s` 表示两次读取上游响应之间允许的最长空闲时间。它不等于整条请求允许执行 190 秒。应用自己的 `CHAT_TIMEOUT` 默认是 45 秒，应用会先结束超时对话。Nginx 的读取超时语义见 [官方文档](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_read_timeout)。

### 3.2 为什么请求编号能串起两层日志

应用中间件在 [中间件入口](../api/main.py#L91) 生成 `request.state.request_id`，响应带上 `X-Request-ID`。Nginx 日志格式在 [日志格式](../config/nginx/nginx.conf#L20) 记录 `$upstream_http_x_request_id`。

~~~text
客户端
  │ POST /chat
  │
  ├─ Nginx access.log: request_id=0014...
  │
  └─ EchoMind response header: X-Request-ID: 0014...
                         └─ ChatResponse.request_id: 0014...
~~~

这里不是 Nginx 自己生成请求编号。Nginx 读取上游应用返回的编号再写日志。若日志中出现 `request_id=-`，先看是否命中了 `deny`、静态错误或上游没有返回该响应头。实测 `/chat` 通过 Nginx 后，响应体、响应头和 Nginx 日志中的编号相同，`/metrics` 被 Nginx 拒绝时日志为 `403` 且没有上游编号。

### 3.3 /metrics 为什么直连能用，Nginx 却拒绝

应用路由 [没有管理员依赖](../api/main.py#L261)，所以 `127.0.0.1:18160/metrics` 返回 200。Nginx 为了避免把指标接口暴露给普通入口，在 [精确匹配](../config/nginx/nginx.conf#L115) 中直接 `deny all`。Prometheus 位于同一 Compose 网络，按 [配置目标](../config/prometheus.yml#L12) 直连 `echomind:8000`，不经过 Nginx。

这体现了应用权限和网络暴露边界需要同时配置。若未来把应用端口发布到公网，Nginx 的 403 就不再是完整防线。更稳妥的部署应让应用端口只绑定内网或回环地址，让 Prometheus 通过专用网络抓取，并在 TLS 终止层配置认证和访问控制。

<a id="probes"></a>

## 4. /health、/ready、up 和 degraded 各自回答什么

### 4.1 逐行读两个探针

~~~python
@app.get("/health")
async def health():
    return {"status": "ok", "mode": settings.mode}

@app.get("/ready")
async def ready(runtime: Resources):
    try:
        await asyncio.wait_for(runtime.memory.ping(), timeout=3)
    except Exception as exc:
        raise HTTPException(503, "存储服务未就绪") from exc
    return {
        "status": "ready",
        "mode": settings.mode,
        "redis": "connected" if settings.redis_url else "local",
        "chroma": "server" if settings.chroma_host else "embedded",
    }
~~~

代码在 [api/main.py](../api/main.py#L133)。

- /health 只需要路由进程和应用对象能响应。它不会调用 Redis 或 Chroma。
- /ready 要求运行时已装配，并且 MemoryManager.ping() 在 3 秒内完成。当前 ping 会先探测 Redis，再调用 Chroma heartbeat。
- /ready 的 503 不会自动把已经运行的进程杀掉。Compose 的健康检查和上层编排器是否摘除它，取决于部署平台。

所以 Redis 停止时 /health=200 与 /ready=503 是设计结果。它告诉调用方，进程还活着，但依赖不完整。

### 4.2 up=1 只说明抓取成功

Prometheus 的 `up{job="echomind-app"}` 由抓取器生成。值为 1 表示 Prometheus 最近一次访问 /metrics 成功，不能证明 Redis 可用，也不能证明回复内容正确。

业务指标则来自 [PerformanceMonitor.observe](../monitor/performance_monitor.py#L186)。

~~~python
self._prom["requests_total"].labels(status=status).inc()
self._prom["latency"].observe(seconds)
if reason:
    self._prom["escalations"].labels(reason=reason).inc()
~~~

本次演练中，Chroma 停止后 up 仍为 1，但 `echomind_chat_requests_total{job="echomind-app",status="degraded"}` 从 2 增到 4。两条时间序列需要一起看。

### 4.3 degraded 是本轮结果的业务信号

ChatService.answer 在 [finally](../api/service.py#L215) 中记录最终状态。Pipeline 会在知识检索失败时把 retrieval_failed 合并到 result.degraded。MemoryManager 在 Redis 写入失败时保留有限的本地快照并返回降级标记。

~~~text
Redis 停止
  → ready 的 ping 失败，返回 503
  → 记忆读写转到有界本地快照
  → ChatService 仍可使用本轮知识结果
  → response.degraded = true
  → Monitor 记录 status="degraded"

Chroma 停止
  → ready 的 heartbeat 失败
  → 已有检索缓存仍可能命中
  → 新的知识查询返回工具失败
  → 普通对话返回 degraded=true
  → 直接转人工与工单查询仍可走优先路径
~~~

注意，缓存命中属于工具缓存的正常返回，不能当成 Chroma 仍然健康。应同时读取 /ready 和工具统计。



<a id="recovery"></a>

## 5. 逐步阅读故障恢复脚本

### 5.1 先看脚本怎样保证只操作实验项目

[scripts/check_stack.py](../scripts/check_stack.py#L33) 只接受 echomindci、echomindreview、echomindtest 三个项目名。Compose 命令固定带 --env-file .env.example 和 -p project，并且使用回环端口。入口参数还强制要求 --exercise-recovery。

这几个约束的意义是把演练限制在专用项目中。脚本不会执行全局 docker stop、volume prune 或删除其他项目的卷。真实运行前仍应查看 ps 和项目名，确认使用的是自己的测试栈。

### 5.2 应用重启证明了什么

脚本先写入一份随机标题的知识文档，创建一张人工工单，并完成一次聊天。接着执行：

~~~python
compose("restart", "echomind")
wait_until(ready, "应用重启后未就绪")
check(api.get("/tickets/" + ticket_id).raise_for_status().json()["status"] == "open")
hits = api.post("/search", params={"query": topic}).raise_for_status().json()["results"]
check(hits and hits[0]["title"] == topic)
~~~

代码在 [应用重启检查](../scripts/check_stack.py#L74)。

这一步把“进程重启”和“数据丢失”拆开验证。SQLite 工单从 runtime-data 卷读取，知识文档从 Chroma 卷读取。只有响应重新变成 ready 还不够，还要用业务读取证明数据仍在。

### 5.3 Redis 停止时为什么仍能回答

脚本停止 Redis 后检查三件事。

~~~python
check(
    api.get("/health").status_code == 200
    and api.get("/ready").status_code == 503
)
check(chat(questions[1])["degraded"], "未标记 Redis 降级")
~~~

对应 [Redis 故障注入](../scripts/check_stack.py#L94)。MemoryManager 在 [snapshot](../memory/conversation_memory.py#L206) 读取 Redis 失败时返回有界本地快照，在 [append](../memory/conversation_memory.py#L263) 写入失败时把消息放入 pending。Redis 恢复后再次写入，演练还检查了消息顺序、TTL 和摘要。

这不是无限离线队列。进程内快照有大小上限，Redis 恢复前进程如果被杀掉，尚未写回的数据不具备持久性。面试时要把“可降级”与“可丢数据的边界”同时说清楚。

### 5.4 Chroma 停止时为什么热查询和新查询不同

脚本在 Chroma 停止前先完成一次知识查询。之后再做两次搜索。

~~~text
同一个已查询过的词
  → MCPToolManager 的成功缓存命中
  → /search 仍返回 200

全新的随机词
  → 缓存没有该键
  → Chroma handler 失败
  → /search 返回 503
~~~

工具管理器只有成功结果才写入缓存，缓存键还包含工具参数、重排参数和 generation。相关代码在 [call](../mcp/tool_manager.py#L210) 和 [search_with_rewrite](../mcp/tool_manager.py#L368)。本次 Nginx 入口实验观察到 cache_hits 增加 1，热查询为 200，冷查询为 503。

### 5.5 优先路径为什么能转人工和查单

[ChatService._turn](../api/service.py#L244) 先调用 priority_intent。转人工请求不会读取长会话上下文，Pipeline 也会在检索前跳过普通知识检索。Orchestrator 对 escalation 直接返回结果，ChatService 再通过 TicketStore.register 写入工单。

TicketStore 用 active_conversation 唯一索引和 BEGIN IMMEDIATE 保护并发建单。相同用户和会话的两次转人工返回同一工单号。复制回执中的固定查单指令时走 `ticket_status`，按用户查 SQLite，不依赖 Chroma 或模型。自然语言查询仍可经由只读工具。

本次实测 Chroma 停止期间连续两次转人工，两个响应的 ticket_id 相同。随后查询得到 open，返回没有再次创建工单。它是“业务优先级高于非关键依赖”的具体证据。

### 5.6 监控证据要怎样保存

演练最后通过 Prometheus API 查询：

~~~text
up{job="echomind-app"} = 1
echomind_chat_requests_total{job="echomind-app",status="degraded"} >= 1
~~~

前者证明指标抓取链仍通，后者证明应用把降级请求记录为业务状态。计数器是累计值，重启应用可能让当前进程的计数归零，所以排查时要带上时间范围和重启事件，不能只看一个瞬时数字。

<a id="live"></a>

## 6. live 配置和线上安全边界

### 6.1 从容器渲染到运行时验证

[Settings.check_credentials](../core/settings.py#L66) 在 live 模式要求模型、API key、管理员令牌、用户令牌和 ALLOWED_HOSTS。

旧版本的 Compose 未传入 ALLOWED_HOSTS、MAX_REQUEST_BYTES 和 EVAL_BASELINE_PATH。传给 Compose 的 --env-file 参与变量插值，容器环境需要显式映射。当前 [应用 environment](../docker-compose.yml#L74) 已补齐三项和模型提供商配置。

物流改造后，用一次性容器和合成配置验证了 Settings.from_env() 的读取结果，包括 openai、四个允许主机、2 MiB 测试上限和基线路径。本项只检查配置，外部模型验证见[物流实战报告](LEARNING_07_LOGISTICS_IMPLEMENTATION.md)。

下面摘录仓库中已生效的三项映射。

~~~yaml
services:
  echomind:
    environment:
      ALLOWED_HOSTS: "\${ALLOWED_HOSTS:-}"
      MAX_REQUEST_BYTES: "\${MAX_REQUEST_BYTES:-11534336}"
      EVAL_BASELINE_PATH: "\${EVAL_BASELINE_PATH:-}"
~~~

实际部署时应根据反向代理、健康检查和 Prometheus 使用的主机名设置白名单，并确保容器可读基线文件。不要把令牌写进讲义、命令历史或镜像层。

### 6.2 demo 和 live 的边界

demo 允许无令牌演示，使用确定性 Agent 和关键词评测。live 要求独立的管理员和用户令牌，用户令牌至少 16 位 ASCII 字符，Host 白名单也必须显式配置。应用中间件会限制请求体大小，返回安全头，live 通过 X-Forwarded-Proto=https 时加入 HSTS。

这些保护仍有范围。

| 已有保护 | 仍需补充 |
|---|---|
| Host 白名单、令牌比较、管理员依赖 | 企业 SSO、多租户授权、令牌轮换 |
| 请求体限制、文件类型限制 | 内容审核、恶意文档隔离和病毒扫描 |
| Nginx 限流、连接数限制 | TLS 终止、WAF、真实公网审计 |
| SQLite 事务和版本冲突 | 坐席系统、备份保留、跨实例协调 |
| 工具超时、缓存、熔断 | 分布式缓存、任务队列、容量预算 |
| LLM 超时和错误脱敏 | 成本限额、隐私脱敏、提示注入防护 |

Nginx 当前只绑定宿主机回环地址，配置文件也明确写着公网接入前需要单独配置 TLS。面试中应主动说明，Compose demo 栈不是完整公网生产方案。

### 6.3 线上排障顺序

遇到用户说“接口失败”，按下面顺序缩小范围。

1. docker compose ... ps，确认哪个服务不是 healthy。
2. /health，判断应用进程是否还能回答。
3. /ready，判断 Redis 和 Chroma 探测是否通过。
4. logs echomind，用 request_id 对照应用异常。
5. Redis、Chroma 各自健康检查和日志。
6. 检查容器内服务名、端口、环境变量注入。
7. 最后检查 Nginx 限流、上游解析和 Prometheus 抓取。

不要先重启所有容器。先记录状态、时间、请求编号和指标值，再重启单个故障服务，便于解释恢复效果。



<a id="labs"></a>

## 7. 实践路线

### 7.1 先做无 Docker 代码实验

这条路线不需要 Docker。它验证 FastAPI、请求模型和记忆降级，适合先熟悉代码。

~~~powershell
$env:ECHOMIND_MODE = 'demo'
.\.venv-win\Scripts\python.exe -X utf8 -m pytest -q --tb=short `
  tests/test_api_models.py::test_no_lifespan_ready `
  tests/test_api_models.py::test_probes_and_invalid_requests `
  tests/test_api_models.py::test_security_headers_host_policy_and_body_limit `
  tests/test_memory_fallback.py
~~~

读测试时按下面断点走。

1. test_no_lifespan_ready 验证没有进入 lifespan 时 /ready 返回 503。
2. test_probes_and_invalid_requests 把存储 ping 替换成异常，观察 /health 不受影响、/ready 返回 503。
3. test_security_headers_host_policy_and_body_limit 验证安全头和 413。
4. test_redis_recovery_and_order 用 FakeRedis 断连，验证本地快照、恢复后的顺序和持久性。

再读 [test_priority_handoff_avoids_model_and_retrieval_even_on_long_sessions](../tests/test_provider.py#L322)。它把 memory.get_context 替换成必然失败的函数，连续发起转人工请求仍只能创建一张工单。这是优先路径的单元级证据。

### 7.2 启动独立 Compose 演示栈

必须显式指定项目名和示例配置，端口可根据空闲情况修改。

~~~powershell
docker compose --env-file .env.example -p echomindreview up -d --build --wait --wait-timeout 180
.\.venv-win\Scripts\python.exe -X utf8 scripts/demo.py --port 8080
docker compose --env-file .env.example -p echomindreview ps
~~~

如果用本讲的端口实验，先在当前 PowerShell 中设置：

~~~powershell
$env:ECHOMIND_PORT = '18160'
$env:NGINX_PORT = '18161'
$env:PROM_HOST_PORT = '19160'
docker compose --env-file .env.example -p echomindtest up -d --build --wait --wait-timeout 180
.\.venv-win\Scripts\python.exe -X utf8 scripts/demo.py --port 18161
~~~

不要在第一次学习时使用默认生产项目名。执行前先检查 docker compose ... ps，确认没有同名栈。

### 7.3 实验 A：三种入口和请求编号

~~~powershell
$direct = Invoke-WebRequest -Uri 'http://127.0.0.1:18160/health'
$edge = Invoke-WebRequest -Uri 'http://127.0.0.1:18161/health'
$metrics = Invoke-WebRequest -Uri 'http://127.0.0.1:18161/metrics' -SkipHttpErrorCheck
$direct.StatusCode
$edge.StatusCode
$metrics.StatusCode
$edge.Headers['X-Request-ID']
~~~

预期是 200、200、403。再用 demo 脚本观察 Nginx 日志中的同一个 request_id。

### 7.4 实验 B：请求体和 Host 边界

~~~powershell
$body = @{message = '申请退款'; user_id = 'lab-user'} | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:18161/chat' -Method Post `
  -ContentType 'application/json' -Body $body

Invoke-WebRequest -Uri 'http://127.0.0.1:18161/health' `
  -Headers @{Host = 'unexpected.example'} -SkipHttpErrorCheck
~~~

demo 没有 ALLOWED_HOSTS，所以第二个请求不用于证明 live 的 Host 策略。要验证 live，请运行 test_configured_host_policy_rejects_unknown_host，避免把真实密钥放进命令行。

### 7.5 实验 C：应用重启和数据保留

~~~powershell
.\.venv-win\Scripts\python.exe -X utf8 scripts/check_stack.py `
  --project echomindtest --exercise-recovery
~~~

该脚本会重启应用、停止 Redis、恢复 Redis、停止 Chroma、恢复 Chroma，并查询 Prometheus。它是有状态演练，执行前确认项目名、端口和数据都是演示数据。

### 7.6 实验 D：只停 Redis

需要先有一个独立测试栈。手动执行时用 try/finally 思维，恢复命令不能遗漏。

~~~powershell
docker compose --env-file .env.example -p echomindtest stop redis
Invoke-WebRequest -Uri 'http://127.0.0.1:18161/health'
Invoke-WebRequest -Uri 'http://127.0.0.1:18161/ready' -SkipHttpErrorCheck
$body = @{message = '退款要多久'; user_id = 'redis-lab'} | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:18161/chat' -Method Post `
  -ContentType 'application/json' -Body $body
docker compose --env-file .env.example -p echomindtest start redis
~~~

预期 health=200、ready=503、chat=200 且 JSON 的 degraded=true。生产环境不要直接在共享栈做此操作，应使用隔离演练环境。

### 7.7 实验 E：只停 Chroma，观察缓存边界

先查询一个热词，再停止 Chroma。换一个随机冷词，才能避免已有缓存干扰。

~~~powershell
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:18161/search?query=退款申请流程'
docker compose --env-file .env.example -p echomindtest stop chromadb
Invoke-WebRequest -Uri 'http://127.0.0.1:18161/ready' -SkipHttpErrorCheck
Invoke-WebRequest -Uri 'http://127.0.0.1:18161/search?query=退款申请流程' -Method Post
Invoke-WebRequest -Uri 'http://127.0.0.1:18161/search?query=冷查询随机值' -Method Post -SkipHttpErrorCheck
docker compose --env-file .env.example -p echomindtest start chromadb
~~~

PowerShell 的 HTTP 命令可能因 503 抛异常，使用 SkipHttpErrorCheck 读取状态。停止后必须等待 ready 恢复 200，再运行后续演练。

### 7.8 实验 F：配置渲染检查

先不启动 live，仅检查容器环境变量名。避免在终端展示完整的渲染配置。

~~~powershell
$config = docker compose --env-file .env.example -p echomindtest config --format json | ConvertFrom-Json
$config.services.echomind.environment.PSObject.Properties.Name
docker compose --env-file .env.example -p echomindtest config --quiet
~~~

核对 echomind.environment 中是否有 ALLOWED_HOSTS、MAX_REQUEST_BYTES、EVAL_BASELINE_PATH 以及 ECHOMIND_MODEL_PROVIDER。变量名存在后仍要单独核实运行值。

<a id="lab-g"></a>

### 7.9 实验 G · ONNX 检索和全量门禁

~~~powershell
docker compose --env-file .env.example -p echomindtest exec -T echomind `
  python -m evaluation.retrieval --neural

.\.venv-win\Scripts\python.exe -X utf8 -m ruff check .
.\.venv-win\Scripts\python.exe -X utf8 -m ruff format --check .
.\.venv-win\Scripts\python.exe -X utf8 -m pytest -q --cov --cov-fail-under=85
~~~

本次容器中的 ONNX 检索报告为 23 个问题、19 个可回答问题，Hit@1、Recall@3 和 MRR@3 都为 1.0，4 个库外问题全部为空。



<a id="testing"></a>

## 8. 测试证据与故障定位

### 8.1 本讲已经跑过的结果

| 层次 | 命令或动作 | 结果 |
|---|---|---|
| 配置 | Compose config、Nginx -t、Prometheus promtool | 全部通过 |
| 业务演示 | scripts/demo.py 经 Nginx | 退款追问、复合路由、并发建单、版本冲突、查单、评测 8/8 |
| 容器恢复 | check_stack.py | 应用重启、Redis 和 Chroma 恢复、Prometheus 降级指标通过 |
| Nginx 故障 | 入口停 Redis、停 Chroma | Redis 时 health=200、ready=503、chat degraded=true。Chroma 时热查询 200、冷查询 503、工单可用 |
| ONNX | evaluation.retrieval --neural | 23 个问题，19 个可回答，三个排序指标 1.0，库外问题全部为空 |
| Python | 第六讲专项 | 17 passed |
| 本讲原始回归 | pytest | 62 passed，36 条 Chroma 上游弃用警告。物流改造后的数字见[实战报告](LEARNING_07_LOGISTICS_IMPLEMENTATION.md) |

警告来自依赖中访问 Pydantic model_fields 的上游代码，没有造成测试失败。升级 Chroma 或 Pydantic 前要单独做兼容性回归。

### 8.2 用测试结果回答三个常见问题

**问：Redis 断了，系统算不算挂？**

答：进程仍然存活，/health 为 200，/ready 为 503。对话可以在有限本地快照上继续，响应 degraded=true，Redis 恢复后 pending 消息按顺序写回。这个设计保护可用性，但进程在恢复前被杀时尚未写回数据不能保证持久。

**问：Chroma 断了，为什么有些搜索成功？**

答：工具管理器只复用成功且未过期的上下文无关缓存。已命中的查询可返回 200，新查询没有候选时返回 503。/ready 仍为 503，所以缓存命中不代表 Chroma 健康。

**问：Prometheus up=1，为什么业务仍有问题？**

答：up 只表示抓取 /metrics 成功。应同时查询 chat requests 的 degraded 标签、应用日志的 request_id、/ready 和工具统计。指标抓取链和业务依赖链是不同层次。

### 8.3 测试的边界

当前测试没有证明真实供应商的长期稳定性、公网 TLS、真实流量容量、分布式多副本下的评测锁、跨区域恢复和人工坐席系统。因此简历中应写成“完成隔离 Compose 故障演练和核心 HTTP/单元测试”，不要写成“已验证完整生产高可用”。

<a id="interview"></a>

## 9. 面试自测

### 9.1 一分钟项目讲解

EchoMind 是一个 FastAPI 客服后端和 Agent 编排项目。请求进入后先由中间件生成 request_id 并校验输入，再由 ChatService 按优先规则处理转人工和查单。普通问题经过 IntentRecognizer、混合 RAG 检索和 AgentOrchestrator，结果带来源、trace、置信度和 degraded 标记。Redis 保存工作记忆，Chroma 保存知识和情景记忆，SQLite 用事务和版本号保证工单一致性。Compose 用 Redis、Chroma、应用、Nginx 和 Prometheus 组成可运行栈，Nginx 负责入口限流和边界，Prometheus 记录在线状态。项目重点不是堆组件，而是把请求链、降级路径、数据一致性和评测证据连起来。

### 9.2 被追问故障演练时的回答顺序

1. 先说隔离项目名和回环端口，避免误伤其他环境。
2. 展示 /health、/ready 和 Prometheus up 三个结果。
3. 说明 Redis 中断时的本地快照和 degraded 标记。
4. 说明 Chroma 中断时缓存命中和冷查询失败的差异。
5. 展示工单优先路径仍能创建和查询。
6. 展示恢复后 ready=200、业务数据仍可读、降级指标已记录。
7. 补充本演练没有覆盖真实多副本和公网 TLS。

### 9.3 设计题：如何把 demo 栈推向生产

可以按风险排序回答。

- 先补齐 Compose 到应用的 live 配置映射，并在 CI 检查最终环境。
- 把公网 TLS、证书轮换、WAF、身份认证和审计交给明确的边缘层。
- 把进程内缓存、Agent 统计和评测锁改造成多副本可协调的组件。
- 为 Redis、Chroma、SQLite 设计备份、恢复和数据保留演练。
- 把模型调用加入成本预算、超时、重试退避、敏感信息脱敏和提示注入防护。
- 通过压测建立 p50、p95、p99、错误率和并发上限基线。
- 增加人工金标集，把离线评测和在线业务指标放进发布门禁。

### 9.4 代码定位题

| 面试问题 | 先打开 |
|---|---|
| 为什么 /health 和 /ready 不同 | api/main.py 第 133 行 |
| 请求如何生成追踪编号 | api/main.py 第 91 行 |
| 依赖健康后才启动应用 | docker-compose.yml 第 107 行 |
| Nginx 如何转发和限流 | config/nginx/nginx.conf 第 51、59、79 行 |
| Redis 断连如何保留消息 | [读取快照](../memory/conversation_memory.py#L206)和[写回](../memory/conversation_memory.py#L263) |
| Chroma 断连为何能热查询 | mcp/tool_manager.py 第 200 行 |
| 转人工为何不依赖检索 | [优先路径](../api/service.py#L249) |
| 工单为何不会重复创建 | tools/tickets.py 第 42、75 行 |
| 降级如何进入 Prometheus | monitor/performance_monitor.py 第 186 行 |
| live 配置为何启动失败 | core/settings.py 第 64 行和 docker-compose.yml 第 74 行 |

### 9.5 最后的自测题

1. 为什么 Compose 服务名能访问容器端口，不能直接访问宿主机发布端口？
2. /ready 返回 503 后，为什么 /health 仍可能为 200？
3. Nginx 的 /metrics 403 和应用路由没有管理员依赖是否矛盾？
4. Redis 断连期间哪类数据最容易丢失？
5. Chroma 停止时热查询 200 能否说明数据库健康？
6. 为什么工单查询不走普通知识检索？
7. up=1 和 degraded=true 同时出现时，下一条排查命令是什么？
8. 怎样确认 Host 白名单、请求体大小和基线路径都已从 Compose 传给运行中的服务？
9. 跨两个应用副本时，哪些状态不能继续只放在进程内存？
10. 你会怎样证明一次恢复没有只恢复探针，而是恢复了业务数据？

答题时至少引用一个文件、一个状态码和一个测试证据。能把这三项连起来，说明你已经掌握了部署链路，而不是只记住了组件名称。

---

## 本讲结论

这套部署的核心价值是把“服务能启动”推进到“能解释它在故障中如何工作”。Compose 负责依赖和卷，Nginx 负责入口边界，FastAPI 负责业务探针与降级，Redis 和 Chroma 分别承载不同记忆层，SQLite 保护工单一致性，Prometheus 保存在线证据。当前结果足以作为面试演示栈，live 配置映射、TLS、身份体系、多副本协调和容量基线仍需在正式上线前补齐。

**下一讲的衔接点**　从 [scripts/demo.py](../scripts/demo.py#L20) 和 [scripts/check_stack.py](../scripts/check_stack.py#L33) 出发，阅读 [第七讲 · 结业改造、物流支持与项目答辩](LEARNING_07_CAPSTONE_LOGISTICS_DEFENSE.md)。
