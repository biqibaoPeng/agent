# EchoMind 第二轮优化结果与复现记录

更新于 2026-12-29，分支为 `codex/module-optimization-checkpoint`。[验收方案](OPTIMIZATION_V2_PLAN.md)记录各轮对照设计，[记忆失败样本与复测](MEMORY_RELIABILITY.md)记录这次修复和逐题核验方法。

## 本次结论

**原来失败的 16 道记忆题在最终 Live 复测中全部通过。** [修复前](evidence/memory/reliability_before.json)和[最终版](evidence/memory/reliability_service.json)都启用关联检索，原 50 题严格通过率从 68% 升至 100%，提高 32 个百分点，没有新增失分。最终 70 题中，24 道关系链、16 道缺链及跨账号对照、30 道历史题全部通过。16 道控制题无需调用模型，其余 54 次模型请求全部完成。

这组题是项目自编回归集，历史版本也曾一次达到 70/70。不能由此推断线上准确率或稳定性。原 50 题的 P95 从 10.757 秒升至 13.954 秒。端到端混合流程首次只通过 8/14 轮，同一代码在独立 Redis 上复测为 14/14。首轮故障和后续成功均已归档。

## 模块改进和验证结果

下表中除本次记忆复测和部署验收外，均为该模块此前冻结的实验结果。本次重新运行离线核验命令，新发起的 Live 对照集中在记忆和跨模块混合流程。向量编码和公开检索指标不使用生成模型。

| 模块 | 出发点和处理方法 | 可复核结果与限制 |
| --- | --- | --- |
| 意图识别 | 默认保留 Retrieval，在容易混淆的边界细化判定。对同题交替先后顺序并复用相同请求，保留调用失败 | 主集 852/1,022 → 886/1,022，准确率 83.37% → 86.69%，Macro-F1 79.12% → 81.24%。纠正 38 题、退步 4 题，配对 p = 5.65×10⁻⁸。新增 34 个净正确中的 26 个来自 SofMattress。中文客服 96/100 → 97/100，物流维持 10/10 |
| 转人工与工单 | 区分明确授权、了解流程、拒绝和一般提问。检查 SQLite 工单与事件表 | [同一批 54 题](evidence/handoff_live.json)通过 37 → 54，误建单 16 → 0，漏转 1 → 0。85 → 72 是模型请求数 |
| 知识检索 | 中文与英文使用固定语料及可选的 BGE 索引与重排配置。默认保留 MiniLM，避免无新索引时切换 | [EcomRetrieval](evidence/rag/v2/ecom_profiles.json) 1,000 题 Hit@1 为 29.6% → 39.8%，Recall@10 为 58.2% → 72.1%，nDCG@10 为 0.4314 → 0.5554。[FiQA](evidence/rag/v2/fiqa_profiles.json) 648 题 Hit@1 为 22.53% → 34.26%，Recall@10 为 36.66% → 41.38%。两组 Hit@1 配对 p 均小于 1.2×10⁻¹¹ |
| 批量编码 | 将短文本按 32、96、256 token 分桶，减少填充，共用 ONNX 模型，保留单条编码路径 | [4,081 个输入、132 批](evidence/rag/v2/minilm_batches.json)的向量逐项相同。累计编码耗时 149.505 秒 → 20.892 秒，约 7.2 倍。该倍率只适用于这次批量编码 |
| 个人记忆检索 | 时间排序处理当前值和指定日期。遇到多跳关系时，在同一用户的记录中最多补两跳，用至多三条原文作证据 | 公开 MemoryAgentBench 多跳迁移子集 300 题的 Any@3 为 19 → 169，去重后 18/274 → 153/274。单跳迁移 295/300 不变。LongMemEval 419 题为 383/419 不变 |
| 个人记忆作答 | 将检索到的关联记录交给模型，独立核验最终答案是否正确 | 公开多跳读取实验 60 题精确匹配 1 → 30。该实验是既有阅读器对照，和下面自编中文服务集各自计分。公开集仍有 30 题未精确答对 |
| 物流 Skill 与服务集成 | 独立检查意图、回答、工单回读及跨模块状态，避免总分掩盖单项退步 | [物流](evidence/round2_shipping.json)意图 10/10、对话评审 13/13，原始关键词 11/13，模型请求 110 次。[混合旅程](evidence/round2_journey.json)为 14/14 轮，30/30 次模型请求完成 |

意图主集另含 FineEC 185/200 → 185/200，CureKart 372/459 → 379/459，SofMattress 189/253 → 215/253。去重后合并为 847/1,017 → 881/1,017。含 64 题边界诊断的完整实验发出 1,060 次模型请求，完成 1,059 次。中文和物流收益有限，不能把总提升直接推广到生产客服。

## 记忆评测的时间线

| 实验 | 指标 | 结论 |
| --- | --- | --- |
| [早期 50 题](evidence/memory/linked_chat.json) | temporal 39 → linked 48，纠正 9、退步 0，p = 0.003906 | 12 道关系链的答案严格正确 1 → 10，完整证据 1 → 12。另有 8 道控制和 30 道常规题 |
| [旧输入重放](EPISODE_LINKS.md) | 同一份 40 题上下文，31 → 32，纠正 3、退步 2，p = 1 | 没通过零退步要求，无法据此认定单改提示有效 |
| [精确查找的历史记录](evidence/memory/linked_service.json) | temporal 46/70 → linked 70/70，24 道关系链 1 → 24，16 个缺链控制不调用模型 | 同版代码重跑时原 50 题的 linked 仅 34/50。历史满分没有稳定复现 |
| [读出分离](evidence/memory/reliability_reader.json) | 同为 linked，34/50 → 46/50。纠正 13、退步 1，50 题检索上下文相同 | 4 道整句引用与所问的字段值不一致。该版[独立 70 题](evidence/memory/reliability_reader_service.json)为 63/70 |
| [单字段展示](evidence/memory/reliability_value_service.json) | 69/70，原 50 题为 49/50 | 唯一失败的 `m08` 出现了历史查询异常 |
| [最终验收](evidence/memory/reliability_service.json) | 默认时间排序 44/70，开启关联检索 70/70 | 差距包括 23 道关系题和 3 道默认配置下请求未完成的控制题。固定 linked 对比 34/50 → 50/50，双侧精确 McNemar p = 0.00003052 |
| [HNSW 备用读取](evidence/memory/neighbor_recovery.json) | 6 次独立建库，旧版在 144 次有答案的检索中覆盖 130 次，修复版为 144 次 | 对 24 道题反复建库，在相同索引上比较前后代码。最终 Live 对照未触发该备用路径，单独列出存储测试 |

50 题和 70 题均为仓库自编的中文合成测试。70 题包含原 50 题和 20 道日程题。不能将不同运行的样本数量直接相加，也不能拿检索覆盖率代替回答正确率。跨版本比较固定 linked 配置，同一版本内才比较 temporal 和 linked。

## 运行条件和失败回退

- 默认使用 `ECHOMIND_INTENT_STRATEGY=retrieval`、`ECHOMIND_MEMORY_RETRIEVAL=temporal`、`ECHOMIND_EVIDENCE_POLICY=verified`。关联检索默认关闭。完整对照中的 linked 需要打开 `ECHOMIND_MEMORY_LINKS=true`，并使用认证用户和 Live 模式。单条引用核验与字段提取也适用于默认时间检索的本人回忆请求。
- [记忆读取](../api/service.py)先核对问题类型、用户范围及数据来源。[路径查找](../memory/episode_subjects.py)只允许字面关系完整、无歧义的路径。明确缺链且没有最近对话可用时，返回“不清楚”。[摘录](../core/recall_reader.py)不携带工具或业务文档，[引用校验](../core/personal_recall.py)保留序号、正文和链尾精确匹配。检索出错时仍可降级，业务操作不能借回忆绕过权限。
- 知识库启用 BGE 时，先用 `scripts/export_knowledge_encoder.py` 导出固定版本，再用 `scripts/reindex_knowledge.py` 建独立索引。Compose 的 BGE 叠加配置将目录只读挂载。原 MiniLM 索引保留，切换失败可以回退。

## 本次工程验收

应用快照为 [da0bcad](https://github.com/biqibaoPeng/agent/commit/da0bcadec62776d68f74ea78a24f5dbcc52acd62)。[1f19163](https://github.com/biqibaoPeng/agent/commit/1f19163c6a46f2188b2aca86314c447e8646f07e) 补齐两轮混合流程归档及中断测试，生产应用未变。下表记录最后一次本机运行结果。

| 环境或项目 | 结果 | 验证范围 |
| --- | --- | --- |
| Windows，Python 3.11 | 1,263 项通过，覆盖率 90.81%，155.72 秒 | pytest 全集，覆盖率门槛 85% |
| Linux 容器，Python 3.12.16 | 1,263 项通过，覆盖率 91.06%，90.73 秒 | 由同一提交构建，禁用外网执行 pytest 全集 |
| 代码与离线证据 | 198 个 Python 文件通过 Ruff 检查与格式验收，37/37 条离线命令通过 | [CI 配置](../.github/workflows/ci.yml)列出的 Python 模块，包括意图、路由、知识、记忆、权限、物流和状态化工具 |
| 本机临时 Redis | 16/16 组并发写回，16/16 组同时间戳场景，336 条记录丢失 0 条 | 消息顺序、隔离、归档、重试、TTL |
| 真实模型混合流程 | [首次](evidence/memory/mixed_first.json)为 8/14 轮，调用完成 18/25 次。[独立复测](evidence/memory/mixed_repeat.json)为 14/14 轮，调用完成 29/29 次 | 两轮均保留。首次出现一次 HTTP 504，会话没到压缩阈值，后续跨会话读取缺少证据。复测使用同一代码和全新存储 |
| Docker 与监控 | 五个服务健康，标准和 BGE 两份配置校验通过 | 应用、Nginx、Redis、Chroma、Prometheus。生产镜像使用 UID 1000，未包含密钥、测试或评测归档，脚本目录只保留重建知识索引所需文件 |

两端均将资源泄漏和未处理的析构异常视为失败。仍有 Chroma 调用 Pydantic 旧接口产生的弃用告警。Windows 记录 303 条，Linux 记录 7,263 条，告警过滤参数和平台不同，计数不可直接比较。

在临时五服务栈内，应用重启后可以读取工单和知识索引。停止 Redis 时存活检查返回 200、就绪检查返回 503，聊天标记为降级。恢复后保留前三轮，8 轮后生成摘要并保留最近 6 条消息，TTL 有效。停止 Chroma 后知识查询降级，仍可创建和查询工单，Prometheus 采集到降级事件。结束后移除了临时服务和卷。

本机热缓存演示模式经应用端口发送 48 个请求，并发 4，中位 19.5 毫秒，P95 为 26.2 毫秒，吞吐 208.3 请求/秒。这里没有计入外部模型推理。此前 Nginx 并发突发访问触发过 429，网关限流和服务吞吐应分开解释。

## 复核方法

从仓库根目录执行下列命令即可检查单元测试和已归档证据。完整 Live 重测的命令与用量见[记忆复测报告](MEMORY_RELIABILITY.md)。真实 Redis 验证需要 Docker。

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest -q --cov --cov-report=term --cov-fail-under=85 -W error::ResourceWarning -W error::pytest.PytestUnraisableExceptionWarning
python -m scripts.verify_memory_reliability
python -m scripts.verify_memory
python -m scripts.check_memory_neighbors
python -m scripts.benchmark_linked_recall --service
python -m scripts.verify_live_intent --details retrieval
python -m evaluation.intent_boundary_benchmark
python -m scripts.check_handoff_consent
python -m evaluation.retrieval_profiles
python -m scripts.check_minilm_batches
python -m scripts.benchmark_episode_subjects
python -m scripts.read_indexed_episodes
python -m scripts.verify_service_journeys
python -m scripts.verify_tau_evidence --first docs/evidence/tau_shipping_chat_live_first.json --second docs/evidence/tau_shipping_chat_live_second.json
python -m scripts.check_memory_writes --redis
python -m scripts.check_memory_identity --redis
docker compose --env-file .env.example config --quiet
```

`scripts.benchmark_linked_recall --service` 不加运行名时读取旧的 70 题存档。本次各轮的分组分数、实际调用和失败题由 `scripts.verify_memory_reliability` 独立重算。

## 简历和面试中如何说明

可以在项目经历中写“针对多轮客服中的记忆误答与引用失效，实现用户隔离的关联检索、可验证摘录及近邻查询异常回退。基于自建 50 题配对回归，严格通过率从 68% 提升至 100%，同时增加跨用户、超时和工单副作用测试。”

面试时可以用一条失败样本展开。用户问的是浏览器名称，模型却引用了包含浏览器名称的整个句子。后端先确认序号和正文，再对明确的单字段声明提取原文字段值。随后说明数据存储也会影响答题结果，例如 HNSW 在用户过滤后偶尔返回不足。只在识别出该异常且本人分区规模受控时，才做限定范围的精确向量排序。最后交代证据覆盖、端到端正确率和网关完成率各自的分母。
