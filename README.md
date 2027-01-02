# EchoMind 智能客服

一个可本地演示的 Python 后端与 Agent 项目。以“物流还没到，退款可以吗”为例，系统识别两个诉求，查找可用依据，分派给多个专业 Agent，最后检查答复是否引用了正确资料。要登记人工工单，还需要单独判断是否获得授权。

- **后端**　FastAPI、异步资源管理、会话串行化、SQLite 工单事务、Redis、Chroma、Prometheus 和 Docker Compose。
- **Agent**　意图路由、受限工具、Skill、混合检索、证据核验、个人记忆与故障降级。
- **验证**　接口契约、真实存储集成测试、离线评测复核和可选的 Live 对照。公开数据增强配置的分数与本机默认配置分开报告。

[从第一讲开始](docs/learning/01-startup.md) · [学习地图](docs/README.md) · [实验结果](docs/RESULTS.md) · [论文与代码](docs/REFERENCES.md) · [部署及排障](docs/OPERATIONS.md) · [面试讲解](docs/INTERVIEW.md)

## 跑通一次对话

在项目根目录用 Python 3.11 或 3.12 新建虚拟环境。首次安装需要访问依赖源。Demo 无需模型密钥、Redis 服务或外部向量库。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
$env:ECHOMIND_MODE = "demo"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Linux 或 macOS 可用 `source .venv/bin/activate` 和 `export ECHOMIND_MODE=demo`。只运行服务可安装 `requirements.txt`。在另一个已激活环境的终端运行下面的演示。

```shell
python scripts/demo.py --port 8000
```

脚本验证多意图、工单幂等、版本冲突、查单、默认评测与物流评测。会向演示实例写入数据。也可以打开 [交互式 API](http://127.0.0.1:8000/docs) 访问 `POST /chat`。

```json
{"message":"物流还没到，退款可以吗","conv_id":"demo-001"}
```

观察 `agents`、`trace`、`sources`、`degraded` 和 `ticket_id`。Demo 使用确定性回复，适合检查分支和状态变化。验证真实模型效果需单独配置 Live。系统能创建本地客服工单，物流改址和催派的外部写操作只在隔离评测环境中模拟。

## 读代码

| 位置 | 负责什么 |
| --- | --- |
| [api/](api/) | HTTP 入口、鉴权、参数和六组路由 |
| [echomind/bootstrap.py](echomind/bootstrap.py) | 装配资源、复用配置、失败时回收 |
| [echomind/application/](echomind/application/) | 单轮对话和流程控制 |
| [echomind/intent/](echomind/intent/) · [agents/](echomind/agents/) | 识别意图、调度和执行专业 Agent |
| [echomind/tools/](echomind/tools/) · [retrieval/](echomind/retrieval/) | 工具权限、检索、融合和重排 |
| [echomind/memory/](echomind/memory/) · [support/](echomind/support/) | 记忆、物流、转人工和工单 |
| [echomind/providers/](echomind/providers/) · [observability/](echomind/observability/) | 模型协议、性能监控与指标 |
| [echomind/evaluation/](echomind/evaluation/) | 在线评测接口复用的运行时能力 |
| [skills/](skills/) · [fixtures/](fixtures/) | Skill 定义和固定回归样本 |
| [benchmarks/](benchmarks/) · [tests/](tests/) | 研究实验、证据复核和自动化测试 |
| [scripts/](scripts/) · [requirements/](requirements/) | 演示、运维、资产准备和可选依赖 |

## 验证当前版本

```shell
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m scripts.check_docs
python -m pytest -q --cov --cov-report=term --cov-fail-under=85
python -m benchmarks --jobs 2
```

`python -m benchmarks --list` 展开离线命令。只关注一个方向时可以运行 `python -m benchmarks intent` 或 `python -m benchmarks retrieval ranking`。这些命令复算已存证据，不能产生新的 Live 分数。版本范围、样本量、失败条件和实测记录见[结果说明](docs/RESULTS.md)。

部署前阅读[运行手册](docs/OPERATIONS.md)。请将真实密钥保留在本机环境变量或忽略提交的 `.env` 中。Demo 默认允许无令牌操作，仅适合可信的本地环境。
