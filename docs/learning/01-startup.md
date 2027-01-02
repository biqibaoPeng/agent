# 第一讲　从进程启动到第一个 HTTP 请求

**目标**　能在白板上区分模块导入、应用启动、单次请求和进程关闭四个阶段，并能定位每个资源由谁创建和释放。

## 1　先看最短的入口

在[快速启动](../../README.md)的环境中运行 `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`。冒号左边是 Python 模块，右边是模块中导出的 ASGI 对象。打开 [api/main.py](../../api/main.py)，关键语句只有 `app = create_app()`。同一个文件里的 `cli()` 是终端入口，可通过 `python -m api.main --cli` 体验。它也会构造 `AgentRequest` 并进入 `runtime.chat.answer`，但不经过 HTTP 鉴权层。

跟进 [api/factory.py](../../api/factory.py) 的 `create_app`。它加载配置、定义 lifespan、装配中间件、挂载六组路由。此时可以生成 OpenAPI。真正进入 lifespan 后，才通过 `async with Runtime.open(...)` 初始化资源并把引用放进 `app.state.runtime`。退出时把这个引用清空。测试能传入自定义 Settings、模型客户端和 Chroma 客户端。

一个实用问题是“为什么不在模块顶层连接 Redis”。导入模块也发生在生成接口文档、测试收集和命令行帮助期间。将连接放进 lifespan 能让异常明确发生在启动阶段，也给关闭过程提供成对的出口。

## 2　配置如何生效

阅读 [Settings.from_env 和 check_credentials](../../echomind/config.py)。

1. `.env` 与进程环境合并，重名项由进程环境覆盖。先选择模式，再读取具体参数。明确设置 `ECHOMIND_MODE=demo` 后，Demo 只读取进程参数，避免误连本机文件中的 Live 服务。
2. Demo 不创建模型客户端，可用本地存储。Live 校验模型、密钥、主机白名单、管理员令牌和用户映射。访问业务 API 的令牌与上游模型密钥是两类凭证。
3. 重排、编码器和检索策略有组合条件。光设置 `ECHOMIND_KNOWLEDGE_ANSWER_RANKING=local` 不能让普通本地库自动拥有长文索引。可用组合见[运行手册](../OPERATIONS.md)。

## 3　Runtime 是应用装配点

按 [echomind/bootstrap.py](../../echomind/bootstrap.py) 的 `Runtime.open` 顺序设置断点。

| 顺序 | 源码与动作 | 为什么在这里处理 |
| --- | --- | --- |
| 1 | [open_provider](../../echomind/providers/factory.py) 按模式构造连接 | 仅为自己创建的客户端登记关闭动作，调用者注入的连接归调用者所有 |
| 2 | [SkillManager.load](../../echomind/agents/skills.py) 读取技能，再由 [open_knowledge](../../echomind/retrieval/factory.py) 选择编码器和知识库 | 同步文件、模型和索引工作通过线程卸载，减少事件循环阻塞 |
| 3 | [MemoryManager](../../echomind/memory/manager.py) 借用知识库的 Chroma 客户端，按配置使用 Redis | 共享客户端，知识文档和个人记忆的集合、查找规则仍分开 |
| 4 | [TicketStore](../../echomind/support/tickets.py) 初始化模式对应的 SQLite 文件 | 写操作有真实可追踪的状态及归属 |
| 5 | 构造工具、可选意图样本库、编排器、监控、Pipeline 和 ChatService | 在线聊天和评测采用同一套装配规则 |
| 6 | 初始化评测锁和导入锁，启动监控，再 `yield runtime` | 防止请求拿到只初始化了一半的服务 |

`AsyncExitStack` 按注册相反顺序退出。完整启动后先收尾聊天后台任务，再停止监控、关闭记忆、知识库和自建模型连接。假如工单库初始化失败，此时已经注册了记忆和知识库的清理函数，仍会依次调用。可直接阅读[故障注入测试](../../tests/architecture/test_modules.py)的 `test_partial_startup_unwinds_resources_in_reverse_order`。

## 4　跟踪第一个 POST /chat

发出一个请求，记下响应头里的 `X-Request-ID`。

```python
import httpx

body = {"message": "物流还没到，退款可以吗", "conv_id": "lesson-01"}
r = httpx.post("http://127.0.0.1:8000/chat", json=body, timeout=50)
r.raise_for_status()
reply = r.json()
assert r.headers["X-Request-ID"] == reply["request_id"]
print(reply["agents"], reply["trace"], reply["ticket_id"])
```

- [middleware.trace](../../api/middleware.py) 为每个请求生成新编号。已声明的 Content-Length 超过默认 11 MiB 时返回 413。单文件上传另有 10 MiB 实读限制。边缘代理也要配置体积上限。
- [ChatRequest](../../api/schemas.py) 去掉首尾空格，要求消息为 1 到 4,000 个字符，拒绝未知字段和非法控制字符。错误返回保留字段位置和类型，避免把原始输入回显给客户端。
- [get_runtime、user、admin](../../api/dependencies.py) 从应用状态获取依赖。配置了用户映射后，Bearer 令牌决定实际用户。没有有效身份返回 401，拿甲的令牌声称自己是乙返回 403。
- [chat](../../api/routes/chat.py) 使用传入的 `conv_id` 或生成一个。无身份的匿名用户按 `guest:会话号` 隔离。构造领域请求后进入 `ChatService.answer`。此处将超时转换为 HTTP 504。
- [ChatResponse](../../api/schemas.py) 约束输出。`request_id` 关联一次请求，`conv_id` 串联多轮，`ticket_id` 指向业务工单。三者不可互换。

## 5　从旧工程到现在

原来的单文件入口同时处理 HTTP 细节和各类业务路由，服务模块同时管理资源、对话和检索。现在六个路由模块只依赖接口模型、依赖注入及应用服务。内层 `echomind` 不反向导入 FastAPI 路由。评测通过 `Runtime.evaluator()` 新建编排器和工具实例，避免共享统计和缓存，同时复用知识库。

这是工程职责调整。验证方式是保存重构前的 [OpenAPI 快照](../../tests/architecture/openapi.json)，逐字段比较 14 个路径、15 个操作的模式，再做资源释放和请求行为测试。接口一致可以防止意外破坏客户端，无法单独证明业务准确率。

## 6　亲手验证

```shell
python -m pytest -q tests/architecture/test_modules.py tests/api/test_api_models.py tests/api/test_provider.py tests/api/test_chroma_lifetime.py
```

将请求体的 `message` 换成三个空格，观察 422。再比较 `GET /health` 与 `GET /ready`，在 [health.py](../../api/routes/health.py) 中找到唯一需要限时检查存储的接口。若只停 Redis，前者能保持 200，后者在配置了 Redis 时应返回 503。完整故障练习留到第七讲。

**自测**　如果为每个请求新建一个 Runtime，会重复加载技能、创建连接和监控，进程内锁也失去共享意义。相反，如果把用户对话历史放在 Runtime 的单个公共列表中，又会破坏会话隔离。正确的生命周期边界是应用共享服务，请求独占本轮状态，持久数据按用户和会话查找。

[学习地图](../README.md) · [下一讲　对话与编排](02-orchestration.md)
