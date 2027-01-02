# 整理前后的代码与文档迁移表

本次选择模块化单体。部署和运行保持一个 FastAPI 服务，代码按职责拆包，研究实验与真实服务分开。可回溯的上一版是 [3415fb9](https://github.com/biqibaoPeng/agent/tree/3415fb9d7a78ad18a6ce4c0b5916e1a2e37c3271)。历史实验应按它当时的代码版本解释。

## 仍可直接使用的入口

- ASGI 使用 `api.main:app`。在测试里可从 [api.factory](../api/factory.py) 导入 `create_app`。
- 命令行保留 `python -m api.main --cli` 和 `python scripts/demo.py --port 8000`。
- v2.1.0 HTTP 契约保持 14 条路径和 15 个操作，见[完整快照](../tests/architecture/openapi.json)。
- 环境变量名、默认数据目录、知识集合与工单库保持兼容。本次仅因 Python 目录变化无需迁移 Redis、SQLite 或重建 Chroma。切换编码器另有迁移要求。

## Python 内部导入变化

| 旧位置或职责 | 新入口 |
| --- | --- |
| `api/main.py` 的 HTTP 细节 | [factory.py](../api/factory.py)、[middleware.py](../api/middleware.py)、[dependencies.py](../api/dependencies.py)、[六组路由](../api/routes/) |
| `api/service.py` | [bootstrap.Runtime](../echomind/bootstrap.py)、[application.chat.ChatService](../echomind/application/chat.py)、[application.pipeline.Pipeline](../echomind/application/pipeline.py) |
| `core/settings.py`、模型接入 | [config.py](../echomind/config.py)、[providers](../echomind/providers/) |
| `agents/agent_orchestrator.py` | [orchestrator.py](../echomind/agents/orchestrator.py)、[models.py](../echomind/agents/models.py)、[base.py](../echomind/agents/base.py)、[specialists.py](../echomind/agents/specialists.py) |
| `core/intent_*.py`、客服识别 | [intent](../echomind/intent/)，从 `recognizer.py` 开始 |
| `mcp/tool_manager.py` | [ToolRegistry](../echomind/tools/registry.py)、[ToolManager](../echomind/tools/manager.py)、[工具对象](../echomind/tools/contracts.py) |
| `mcp/knowledge_base.py` 和各检索器 | [retrieval](../echomind/retrieval/)，分开存储、召回、融合、编码器、商品和长文 |
| `memory/conversation_memory.py` 及个人回忆逻辑 | [memory/manager.py](../echomind/memory/manager.py)、[personal_recall.py](../echomind/memory/personal_recall.py)、[episode_paths.py](../echomind/memory/episode_paths.py) |
| `core/shipping.py`、`tools/tickets.py` | [support](../echomind/support/)，只承载实际业务能力 |
| `core/shipping_state.py`、公开语料模拟器 | [shipping/state.py](../benchmarks/shipping/state.py)、[grounding](../benchmarks/grounding/)，只参与实验 |
| `monitor/performance_monitor.py` | [observability/performance.py](../echomind/observability/performance.py) |
| `evaluation/evaluator.py` | [evaluation/evaluator.py](../echomind/evaluation/evaluator.py)，保留服务内使用的评测功能 |
| `evaluation/datasets/` | [fixtures](../fixtures/)，14 份可复用输入 |
| 旧研究命令和临时脚本混放 | [benchmarks](../benchmarks/) 按实验主题组织，[scripts](../scripts/) 只留运行、部署、资产和检查入口 |
| `pytest.ini`、`ruff.toml`、`.coveragerc` | [pyproject.toml](../pyproject.toml) 集中配置 |
| 根目录可选依赖文件 | [requirements/](../requirements/)，基础安装和开发安装文件仍在根目录 |

内部旧包名不再作为兼容 API 发布。外部 Python 脚本若导入旧路径，请按表更新。旧研究脚本的模块名可通过 `python -m benchmarks --list` 查看。以 `scripts.verify_shipping` 为例，新入口是 `python -m benchmarks.shipping.verify_shipping --help`。

## 依赖方向

```mermaid
flowchart TD
    HTTP[api 路由与中间件] --> B[echomind.bootstrap]
    B --> APP[application]
    B --> E[evaluation]
    APP --> A[agents]
    APP --> M[memory]
    APP --> S[support]
    A --> I[intent]
    I --> S
    B --> T[tools]
    T --> R[retrieval]
    A --> V[evidence]
    S --> V
    B --> OBS[observability]
    A --> P[providers]
    R --> P
    BM[benchmarks] --> APP
    TEST[tests] --> HTTP
```

图中简化了共享类型和注入关系。运行时包不导入研究驱动、测试或运维命令。`Runtime` 创建服务和资源，`Pipeline` 在请求中使用注入的实例。公共的证据决策对象独立放到 [evidence.py](../echomind/evidence.py)，避免业务规则反向依赖 Agent。长文工厂从布局类抽离，避免父类模块再导入其子类。

[架构测试](../tests/architecture/test_modules.py) 用 Python AST 同时检查模块导入和业务包依赖环，并验证评测隔离、启动失败释放及完整 OpenAPI。它检查的是静态导入，运行时动态加载仍依靠集成测试。

## 清理与回溯

以前的阶段课程、逐轮总结、重复论文索引和可生成的逐题 Markdown 已由[八讲课程](README.md)、[结果表](RESULTS.md)与[参考资料](REFERENCES.md)替代。旧版文件可在[原始文档目录](https://github.com/biqibaoPeng/agent/tree/3415fb9d7a78ad18a6ce4c0b5916e1a2e37c3271/docs)查阅。需要查看逐题路由说明，可运行 `python -m benchmarks.routing.report_routing --folder docs/evidence/routing/release`。

保留 [docs/evidence](evidence/) 下用于复算的精简记录、失败组、补测组和基线。它们为 95 项离线检查提供对照，如果只保留最好一次，会丢失错误率、重试成本和失败路径。原始运行日志、本机环境、凭证、模型缓存和本地数据不纳入版本发布。

```shell
python -m scripts.check_docs
python -m pytest -q tests/architecture tests/api/test_walkthrough.py
python -m benchmarks archives
```

[学习地图](README.md) · [运行手册](OPERATIONS.md)
