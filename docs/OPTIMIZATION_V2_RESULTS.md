# EchoMind 第二轮优化结果与复现记录

更新时间：2026-12-29。代码分支为 `codex/module-optimization-checkpoint`，最新提交会在最终同步后补充。

## 结论

本轮取得了三类可复核收益。

| 模块 | 改动 | 结果 |
|---|---|---|
| 意图识别 | 保留 Retrieval，在边界冲突处增加动态细化与转人工同意校验 | 主集 1,022 题准确率 83.37% → 86.69%，+3.3268 个百分点。Macro-F1 79.1195% → 81.2448%，+2.1252 个百分点。纠正 38，退步 4，McNemar 精确 p=5.65e-8 |
| 知识检索 | 保留默认 MiniLM，增加可选 BGE-small-zh ONNX 索引和重排配置 | EcomRetrieval Hit@1 29.6% → 39.8%，Recall@10 58.2% → 72.1%，nDCG@10 0.4314 → 0.5554。FiQA Hit@1 22.53% → 34.26%，Recall@10 36.66% → 41.38%。两组配对检验 p<1.2e-11 |
| MiniLM 批处理 | 按 token 长度选择 32、96、256 桶，共享一份 ONNX 模型，保持单条路径不变 | 4,081 条输入、132 批向量逐项完全相同，编码累计 149.505 秒 → 20.892 秒，约 7.2 倍。这里只代表编码阶段 |
| 个人记忆关联 | owner-scoped subject key、最多两跳、最多三条原始证据、失败回退到时间检索 | 旧 50 题 39/50 → 48/50，纠正 9、退步 0，p=0.00390625。12 道链题 1/12 → 12/12，8 道控制和 30 道回归保持全对 |
| 引文安全 | 完整关系才允许逐字引用，缺失、冲突、业务问题和敏感信息拒答 | 关联证据不完整时不自动补值。新增 40 题固定旧输入重放得到 31/40 → 32/40，纠正 3、退步 2，p=1.0，因此未把这项称为统计显著优化 |
| 物流和端到端 | 物流 Skill 的未覆盖海外配送指引，物流状态评测、混合服务和 Redis 恢复 | 物流独立意图 10/10，14 轮对话模型评分 13/13。14 轮端到端 Redis+SQLite 流程通过，30 次请求全部完成 |
| 转人工 | 区分明确转人工、仅询问信息、拒绝和普通问题 | Live 85/85 → 72/72，误建单 16 → 0，漏转 1 → 0 |
| 部署 | 测试镜像复制证据文件，生产镜像不复制 tests、scripts、.env，BGE 以只读可选挂载 | Linux Python 3.12 生产镜像以 UID 1000 运行。五服务栈健康，Redis 中断后 ready=503 且 chat.degraded=true，恢复后上下文和 TTL 正常 |

意图、物流、公开检索和 50 题记忆结果使用了真实 Responses 网关配置的冻结记录。没有把本地生成模型的结果混入 Live 指标。

## 关键设计

### 精确个人历史读取

默认 `ECHOMIND_MEMORY_LINKS=false)。打开后，用户必须是认证用户，且问题明确表示回忆自己的记录。对类似“我之前说的志愿小组的例会是哪天”这种明确字段路径，系统先从本人 owner-scoped Chroma 记录中逐字段查找。

`memory/episode_subjects.py` 的 `requested_path` 只接受两到三段明确字段。 `exact_history` 对每一段执行同一用户过滤、字面字段匹配、最新记录选择和冲突检测。缺证据时 `api/service.py` 设置 `missing_recall_path`，`AgentOrchestrator` 在调用模型前返回“不清楚”。完整证据才交给 `core/personal_recall.py` 的 JSON 摘录提示，并由 `checked_answer` 检验序号和值必须逐字匹配。

旧的向量关联逻辑仍保留用于不满足精确路径的英文或普通问题。任何二级查询失败都回退到原有时间排序。

### 检索和模型边界

BGE 只负责知识向量，不负责生成回答。默认配置继续使用 MiniLM。切换 BGE 需要先用 `scripts/export_knowledge_encoder.py` 导出固定 revision，再用 `scripts/reindex_knowledge.py` 建新 collection，不覆盖旧 collection。生产 Compose 的 `docker-compose.bge.yml` 以只读目录挂载。

### 测试策略

离线测试包含单元、权限、负面样本、评测归档指纹和 Docker 配置校验。Live 测试记录 provider、model、请求完成数、token 和响应摘要哈希，不提交 API 密钥或模型正文。所有长实验都有 checkpoint，可以从中断处继续。

## 已验证命令

在仓库根目录执行：

```powershell
python -m pytest -q --cov --cov-fail-under=85
python -m scripts.verify_live_intent --details retrieval
python -m scripts.verify_handoff_consent
python -m scripts.verify_service_journeys
python -m scripts.check_memory_writes --redis
python -m scripts.verify_tau_evidence --first docs/evidence/tau_shipping_chat_live_first.json --second docs/evidence/tau_shipping_chat_live_second.json
python -m evaluation.retrieval --neural
python -m scripts.check_minilm_batches
python -m scripts.replay_linked_reader
docker compose --env-file .env.example config --quiet
docker compose --env-file .env.example -f docker-compose.yml -f docker-compose.bge.yml config --quiet
```

Live 物流使用：

```powershell
python -m scripts.verify_shipping --live
```

它要求同一组 `ECHOMIND_OPENAI_BASE_URL`、`ECHOMIND_OPENAI_MODEL`、`ECHOMIND_OPENAI_API_KEY`，不会将 key 写入报告。

## 局限和下一步

- 公开数据和自编日程题都不是全新盲测。50 题记忆对照复用了已冻结输入，新增 20 道日程题只用于回归，不能代表真实用户分布。
- 物流关键词 11/13，模型独立评分 13/13。关键词未命中包含合法改写，因此两种口径必须分开。
- 固定历史输入的 40 题重放为 31/40 → 32/40，安全校验引起两道降级，尚未达到既定“零退步”门槛。精确路径改造已经加入 70 题完整服务验收，但新的 Live 70 题运行仍在最后的核验阶段，报告不会提前填入未完成数字。
- Nginx 默认每个来源 10 请求/秒、burst 20。压测突发 48 请求时出现 429，这是保护行为。应用随机端口的 48 请求、并发 4 为中位 17.4 ms、P95 25.0 ms、217.6 req/s。
- Docker 镜像构建首次因禁网无法下载基础 apt 包，恢复标准网络后构建成功。Linux 测试镜像专项 45/45，覆盖率 90.93% 的全量测试曾发现旧归档与当前共享依赖的固定指纹差异，现已修正复现逻辑并通过专项回归。

面试表述应强调“保留回退、先冻结输入、严格校验、分离检索与生成、按失败样本继续定位”，不要把自编回归题或单机延迟写成线上 SLA。

## 精确个人历史读取的最终 Live 结果

在加入 `requested_path` 和 `exact_history` 后，冻结 `exact-service-src` 对 70 道完整服务题进行两套独立服务对照。每道题都走认证 HTTP `/chat`，两臂交替先后，模型仍为 `gpt-6.1-sol`。

| 组别 | temporal | linked | 纠正 | 退步 | McNemar p |
|---|---:|---:|---:|---:|---:|
| 24 道完整关系链 | 1/24 | 24/24 | 23 | 0 | 2.38e-7 |
| 20 道日程题 | 8/20 | 20/20 | 12 | 0 | 4.88e-4 |
| 16 道缺失、无关和跨账号控制 | 16/16 | 16/16 | 0 | 0 | 1 |
| 30 道既有历史回归 | 29/30 | 30/30 | 1 | 0 | 1 |
| 全部 70 道 | 46/70 | 70/70 | 24 | 0 | 1.19e-7 |

两臂历史输入完全按各自检索结果记录。linked 组 16 道控制题在证据不足时没有调用模型，最终回答“不清楚”，没有降级、泄漏或业务写入。这个结果来自自编合成回归集，不代表公开盲测，公开 50 题结果仍按原报告中的 39/50 → 48/50 记录。

## 最终回归与部署验收

精确路径改动后的 Windows 全量回归为 1,160 passed，覆盖率 90.65%，运行时间 376 秒。Linux Python 3.12 镜像中的专项回归为 45 passed。生产镜像构建成功，UID 1000 运行，四个固定 digest 依赖镜像均可用。独立五服务 Compose 栈通过健康检查、Nginx 访问、48 请求应用端口压测、Chroma 检索、工单乐观锁、Redis 重启恢复、Chroma 停止降级和 Prometheus 采集，随后脚本移除了本次创建的容器和卷。Nginx 的 48 次并发突发请求触发了预期的 429 限流，应用端口同样 48 请求并发 4 的中位 17.4 ms、P95 25.0 ms、217.6 req/s 已单独记录。
