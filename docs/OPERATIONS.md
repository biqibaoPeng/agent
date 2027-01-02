# EchoMind 运行、复测与回退手册

以下命令在仓库根目录运行。服务依赖和研究复现依赖分开管理。先用 Demo 打通 HTTP 和状态，再按目标启用外部服务。

## 1　依赖选择

| 用途 | 安装方式 |
| --- | --- |
| 仅运行 HTTP 服务 | `python -m pip install -r requirements.txt` |
| 单测、覆盖率、离线复核 | `python -m pip install -r requirements-dev.txt`，已包含服务依赖 |
| 可选本地排序和相关测试 | 在开发环境加装 `python -m pip install -r requirements/reranker.txt`，根据硬件选择相容的 PyTorch 构建 |
| 构建公开检索索引 | 加装 `python -m pip install -r requirements/retrieval-bench.txt`，已引用排序依赖 |
| 动态标签原型、记忆参考、RAGRouter、BGE 转换 | 分别在独立环境使用 [official-dynamic.txt](../requirements/official-dynamic.txt)、[memory.txt](../requirements/memory.txt)、[ragrouter.txt](../requirements/ragrouter.txt)、[bge-export.txt](../requirements/bge-export.txt) |

服务测试支持 Python 3.11 和 3.12。研究环境有不同版本的 transformers 和 tokenizers，不要直接叠装到运行服务的环境。完成安装后执行 `python -m pip check`。使用模块方式运行依赖项目包的运维脚本，例如 `python -m scripts.prepare_retrieval_assets --help`，可避免 Python 模块搜索路径差异。

## 2　本机 Demo 和五服务栈

[本机启动](../README.md)默认监听回环地址。只运行 Demo 时请显式设置模式，避免继承已有 Live 配置。在已有项目中保留原有 `.env`。

Docker Compose 示例使用仓库中的无密钥模板。确保当前终端没有覆盖模板的 Live 环境变量。名称 `echomindci` 预留给新的、无客户数据的演练实例。若同名项目已被占用，请先选择其他空闲的测试项目名并同步修改所有命令。

```shell
docker compose --env-file .env.example -p echomindci config --quiet
docker compose --env-file .env.example -p echomindci up -d --build --wait --wait-timeout 180
docker compose --env-file .env.example -p echomindci ps
python scripts/demo.py --port 8080
docker compose --env-file .env.example -p echomindci exec -T echomind python -m echomind.evaluation.retrieval --neural
```

首次构建会获取基础镜像、依赖和 MiniLM ONNX 权重。应用直连端口 8000，Nginx 入口 8080，Prometheus 9090，默认绑定本机回环。[Compose](../docker-compose.yml) 提供 Redis 和 Chroma 内部地址。Nginx 默认体积限制 11 MiB，每 IP 每秒 10 个请求，允许突发 20 个，请求超额返回 429。

| 检查点 | 预期 |
| --- | --- |
| `GET /health` | 应用存活及运行模式 |
| `GET /ready` | 存储可用。服务栈应显示 Redis connected、Chroma server |
| `GET /monitor` | 管理员查看应用摘要 |
| `GET /metrics` | 由内部 Prometheus 直连应用采集，Nginx 路径禁止访问 |
| `GET /skills` 和 `POST /skills/reload` | 管理员查看或重载，解析失败时保留上一份技能 |
| `GET /knowledge/stats` | 管理员核对知识块数量 |

只在独立测试栈运行以下故障演练。脚本会写入合成数据、重启应用并短暂停止 Redis 与 Chroma，确认恢复后再验证指标。它限制项目名为 `echomindci`、`echomindreview` 或 `echomindtest`。

```shell
python scripts/check_stack.py --project echomindci --exercise-recovery
docker compose --env-file .env.example -p echomindci down
```

普通 `down` 保留数据卷。不要在有业务数据的项目中使用删除卷选项。故障后先检查 `ps`、探针和服务日志，恢复依赖后再确认文档、最近历史与工单状态。

## 3　真实模型服务

复制 [环境模板](../.env.example) 为本机 `.env` 时只在文件尚不存在的工作区进行。使用本机密钥管理方式填入以下参数，禁止把实际密钥放进源码、命令行参数、报告和截图。若凭证曾出现在聊天或提交历史中，请在提供方撤销并轮换。

| 配置 | 作用 |
| --- | --- |
| `ECHOMIND_MODE=live`、`ECHOMIND_MODEL_PROVIDER=openai` | 启用 Responses 适配器 |
| `ECHOMIND_OPENAI_BASE_URL` | 可信 HTTPS API 根地址，例如以 `/v1` 结尾，由客户端附加 `responses`。仅本地回环测试允许 HTTP |
| `ECHOMIND_OPENAI_MODEL`、`ECHOMIND_OPENAI_API_KEY` | 网关提供的实际模型名和相应的项目密钥 |
| `ECHOMIND_ADMIN_KEY` | 自行生成的管理令牌，用于知识导入、技能重载、任务队列及评测 |
| `ECHOMIND_USERS` | 用户标识到独立随机令牌的 JSON 对象。格式可参考模板中的 alice，令牌长度至少 16 个 ASCII 字符且彼此不同 |
| `ALLOWED_HOSTS` | 允许访问的主机名，逗号分隔。按部署包含实际访问域名和健康检查使用的主机名 |
| `REDIS_URL`、`REDIS_PASSWORD`、`CHROMA_HOST`、`CHROMA_PORT` | 本机运行时按需配置。Compose 自行注入服务地址 |

在本机通过 `python -c "import secrets; print(secrets.token_urlsafe(32))"` 生成一个新的随机令牌，每个身份单独生成一次，妥善保管终端输出。客户端使用 `Authorization: Bearer <对应用户或管理员令牌>`。上游 API 密钥只给模型客户端。使用 Anthropic 时改选 `anthropic` 并配置对应服务字段。

启动时确保当前终端没有继续覆盖 `ECHOMIND_MODE=demo`。先跑 [verify_shipping.py](../benchmarks/shipping/verify_shipping.py) 的 `--probe`。该命令会产生一次真实调用。物流脚本为测试自动生成用户令牌和管理令牌，只从同一组环境变量或同一份 `.env` 读取 OpenAI 基地址、模型名和密钥。进程内若只设置其中一项，会要求同时提供另外两项。完整 API 服务仍需配置业务身份。

## 4　可选能力开关

| 场景 | 关键配置 | 回退 |
| --- | --- | --- |
| 默认意图 | `ECHOMIND_INTENT_STRATEGY=retrieval`，服务复核与恢复默认开启 | 可独立关闭 `ECHOMIND_INTENT_SERVICE_RECOVERY`，重测少数类 |
| 增强意图 | 设置 `ECHOMIND_INTENT_SUPPORT_PATH`，需要时启用 `ECHOMIND_INTENT_CONTRAST=true` | 关闭竞争样例后移除支持库路径 |
| 客服 FAQ | `ECHOMIND_KNOWLEDGE_FUSION=confidence`、`ECHOMIND_RETRIEVAL_ROUTING=auto`、`ECHOMIND_EVIDENCE_POLICY=verified` | `full` 恢复完整检索路径。重新检查答复失败分支 |
| 英文长文 | Live、`passage`、E5 目录及重排器目录，领域质量开启，`ECHOMIND_KNOWLEDGE_ANSWER_RANKING=local` | 先从 `live` 降至 `local`，再按需设为 `off` |
| 中文商品 | Live、`catalog`，`ECHOMIND_KNOWLEDGE_CATALOG_DIR` 指向两套 CoROM 模型的父目录 | 不与独立 BGE、E5 或独立重排器目录混用 |
| 个人关系记忆 | Live、`temporal`、`verified` 及 `ECHOMIND_MEMORY_LINKS=true` | 关闭 links 即可回到基础选择器 |
| 画像与摘要 | 画像默认关闭，`ECHOMIND_MEMORY_SUMMARY=adaptive` | 将摘要改为 `standard` 比较输入与延迟 |

`docker-compose.ranking.yml` 以 CPU 运行排序，在宿主机准备专用模型目录，按只读方式挂到容器 `/app/data/models`。例如准备长文权重后，使用 `python -m scripts.prepare_retrieval_assets e5 reranker --bundle data/ranking-new`，将 `ECHOMIND_RANKING_MODELS_DIR` 指到新目录。配置容器内的 E5 和重排器路径。基础文件与覆盖文件一起传给 Compose。BGE 单编码器的独立覆盖文件为 [docker-compose.bge.yml](../docker-compose.bge.yml)。

**索引迁移**　更换编码器前暂停导入，备份原库并记录集合名、数量和版本。对照 [reindex_knowledge.py](../scripts/reindex_knowledge.py) 的 `--help` 选择独立源与目标。脚本按已存区块复制并校验正文和元数据，遇到冲突停止。需要重新切块的 V2 长文库应从原始文档构建新集合。先验证已知查询、范围外查询和引用，再切换服务。回退时保留旧集合与匹配的原配置。

## 5　独立重跑公开数据

下面是重新生成结果的路径。只读复核请用[第八讲](learning/08-evaluation.md)的离线命令。运行前准备可用空间、新报告目录及对应硬件。资产脚本不带 `--fetch` 时只校验本地已有文件。首次构建意图向量可能还需获取 Chroma MiniLM 权重。

```shell
git submodule update --init --recursive
python -m pip install -r requirements-dev.txt -r requirements/retrieval-bench.txt
python -m scripts.prepare_retrieval_assets fineec bitext fiqa ecom catalog e5 reranker --fetch
python -m scripts.build_intent_support --public --output data/models/intent-support-v1.npz
```

已有支持库时跳过最后一行，构建器会拒绝覆盖。公开 HINT3 划分由固定的 `third_party/official_dynamic` 子模块提供。以下命令以 CPU 和新目录为例。在匹配硬件环境中，可将 `--device cpu` 换成 `--device cuda`，并为 `retrieval_corpus` 增加 `--cuda`。

```shell
python -m benchmarks.retrieval.retrieval_corpus ecom --neural --catalog-dir data/models/nlp_corom_sentence-embedding_chinese-base-ecom
python -m benchmarks.retrieval.passage_index --device cpu
python -m benchmarks.ranking.answer_quality fiqa_dev --measure --device cpu --report logs/study-new/fiqa_dev.json --check-code --check-splits
python -m benchmarks.ranking.answer_quality fiqa --measure --device cpu --report logs/study-new/fiqa.json --check-code --check-splits
python -m benchmarks.ranking.answer_quality ecom --measure --device cpu --report logs/study-new/ecom.json --check-code --check-splits
```

**复测耗时**　另起进程将上面两份完整结果 `fiqa.json` 与 `ecom.json` 分别重新测到 `logs/study-repeat/` 下。用下面的命令核对成对题号、候选变化和时间。`--reference-dir` 指向本次首轮输出。省略这个参数会去读取历史归档，不能用来打包新结构产生的复测。

```shell
python -m benchmarks.retrieval.verify_rag_repeat --answers --reference-dir logs/study-new --pack logs/study-repeat --report logs/study-repeat/comparison.json
```

以下三条会向授权网关发送公开问题或候选片段，可能产生大量计费请求。设置好费用上限并确认可发送的数据范围后再执行。历史报告不能直接用作新版本 `--check-code` 的输入。

```shell
python -m benchmarks.intent.intent_focus --recovery --live --batch 4 --report logs/study-new/intent.json --check-code --check-splits
python -m benchmarks.intent.contact_generalization --live --first logs/study-new/intent.json --report logs/study-new/generalization.json --batch 4 --check-code --check-splits
python -m benchmarks.ranking.answer_live --live --source logs/study-new/fiqa.json --report logs/study-new/fiqa_live.json --parallel 4 --check-code
```

## 6　常见故障

- **401 或 403**　区分客服接口还是上游模型返回。先检查本次使用的是用户令牌、管理令牌还是网关凭证，以及当前进程是否覆盖了 `.env`。
- **检索无命中**　先看 `/ready` 和 `/knowledge/stats`，再查编码器、集合、有效政策范围、是否需要重建关键词索引以及缓存代次。
- **误建单**　核对 `intent`、`trace`、`escalated`、工单真实状态和事件数量。保留现场编号，避免在真实系统重复制造工单。
- **报告无法续跑**　比较输入摘要、模型、端点、代码指纹和题号顺序。不同实验另开目录，避免覆盖旧检查点。归档文件的历史身份由 [archives](../benchmarks/archives/) 维护。
- **需要定位版本差异**　查看[迁移表](MIGRATION.md)和 [CI](../.github/workflows/ci.yml)。若用浅克隆验证历史提交，先取得对应的 Git 对象。

[学习地图](README.md) · [测试结果](RESULTS.md) · [答辩练习](INTERVIEW.md)
