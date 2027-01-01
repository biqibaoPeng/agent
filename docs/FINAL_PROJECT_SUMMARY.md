# EchoMind 最终项目总结

## 项目定位

EchoMind 是一个面向客服场景的后端 Agent 系统，包含请求鉴权、意图识别、知识检索、个人记忆、工具调用、物流 Skill、工单状态管理、Redis 多层记忆、Chroma 向量存储和 Prometheus 监控。

最新检索实现、Live 对照、回退和复现见[第七轮 RAG 报告](INTENT_RAG_V7.md)。意图识别和第一轮长文优化见[第六轮报告](INTENT_RAG_V6.md)。各模块均使用同一轮对照，避免把模型输出波动和索引重建差异计入收益。

## 相较最初版本的主要优化

| 模块 | 最初问题 | 最终方案 | 结果 |
| --- | --- | --- | --- |
| AgentOrchestrator 与请求链路 | Agent、工具和状态耦合，异常边界不清晰 | 明确请求阶段、状态对象、工具权限和统一降级路径 | 物流、工单、知识和记忆流程可以独立验证 |
| 意图识别 | 联系失败、间接找人、投诉和咨询容易混淆 | 在 Retrieval 上复核找人语义、拼写与办理动作，间接找人先确认 | 增强配置 Live 主集 949/1,022 → 960/1,022，Macro-F1 88.25% → 90.15%。转人工 16/25 → 21/25，误报均为 1。投诉 49/57 不变，误报 8 → 4。另测默认配置转人工 15/25 → 16/25 |
| 知识库与 RAG | 相关资料已召回但被截掉，或排在第 2～10 名 | V2 长文库使用双指令召回、来源去重、BGE 重排，可选 Live 比较 48 篇候选 | FiQA 全部 648 题，V6 → V7 本地 → V7 Live 的首位命中 49.23% → 50.93% → 66.98%，前十命中 75.31% → 76.39% → 84.88%。Live 工具 P50 为 5.26 秒 |
| 批量向量编码 | 大量短文本逐条编码，填充浪费明显 | 按 token 长度分桶批量编码，共用 ONNX 模型 | 4,081 个输入的编码耗时 149.505 秒降到 20.892 秒，约 7.2 倍 |
| 个人记忆 | 只按时间排序，关系链超过三条就断链 | 用户范围内的实体关系选择，支持有界第四跳，冲突时停止 | 公开 60 道多跳 Live exact 从 30/60 提升到 40/60 |
| 记忆安全 | 旧格式、跨账号和向量过滤异常可能影响回答 | 用户隔离、旧格式兼容、惰性 Schema 检查、异常回退 | 跨账号测试没有泄漏，Redis 和 Chroma 故障均可降级 |
| 个人记忆阅读 | 模型可能引用整句，字段值不精确 | 序号、原文和字段值三重校验 | 记忆服务集 50 题严格通过率从 68% 提升到 100% |
| 转人工与工单 | 一般咨询可能误建单，明确授权可能漏转 | 区分咨询、授权、拒绝和状态查询，增加 SQLite 事件校验 | 同一批 54 题从 37 题通过提升到 54 题，误建单从 16 降到 0 |
| 物流 Skill | 物流回答、工单和状态链路缺少专项验证 | 增加物流 Skill、状态化工具和专项评测 | 物流意图 10/10，物流对话评审 13/13，混合旅程 14/14 |
| Redis 与多层记忆 | 并发写回、同时间戳和恢复行为缺少验证 | 乐观锁、重试、TTL、摘要和故障测试 | 并发写回 16/16，同时间戳 16/16，336 条记录无丢失 |
| 部署与可观测性 | 服务中断时状态不透明 | 健康检查、就绪检查、Prometheus 降级指标和 Docker 栈恢复 | 五服务栈通过 Redis、Chroma、应用重启恢复测试 |

## 意图识别与检索的版本演进

第七轮在 648 道 FiQA 测试题上定位了 V6 的 329 道首位失败。169 题已在前十，另 160 题前十完全漏掉。显式启用 Live 列表排序后，首位纠正 145 题、退步 30 题，前十纠正 66 题、退步 4 题，宏平均 Recall@10 提高 13.44 个百分点，nDCG@10 从 0.49085 提高到 0.65154。当前保留本地默认排序，首轮检索 P50 从 188.12 ms 降至 170.04 ms。商品库 1,000 道题只新增 1 道命中，预留的 800 题完全相同。

第六轮重新测量 V5 和 V6。主集新增正确 12 题、退步 1 题，查询与办理互相误判从 24 次降至 18 次。转人工主集只有 25 个正例，召回的配对检验 p=0.0625。新抽取的 800 条 Bitext 中有 300 个找人请求，命中从 268 条提高至 288 条。长文检索的三项主要指标在 648 道 FiQA 测试题上均有提升，配对差值的 95% 区间均高于零。商品检索的三个区间均包含零。

第五轮在相同的 1,022 道主集上重新运行 V4 和 V5。准确率 91.68% → 92.37%，纠正 7 题、退步 0 题。转人工精确率 100% → 94.12%，对新增的间接请求先询问是否创建工单。下表保留前几轮的独立实验，数字仅在同一轮内相减。

同源的公开 Bitext 既有 540 条从 460 条正确提高到 490 条，新抽的 500 条专项从 284 条正确提高到 410 条。新抽投诉识别 90/100 → 97/100，转人工 5/100 → 83/100。对新增的 101 条找人请求，走真实 HTTP 和隔离数据库共 303 轮，确认前零工单，确认后登记 101 张，再次确认均复用。首轮分类网关 15 个异常请求另行复核，全部完成，三组准确率增幅不变。

| 指标 | V3 起点 | V3 历史结果 | 第四轮重新跑 V3 | V4 |
| --- | ---: | ---: | ---: | ---: |
| 主集意图准确率 | 86.50% | 90.12% | 90.02% | 91.98% |
| 主集 Macro-F1 | 81.57% | 84.85% | 85.05% | 85.98% |
| 商品 Hit@1 | 40.00% | 48.90% | 48.90% | 56.10% |
| 商品 Recall@10 | 72.10% | 76.00% | 76.00% | 84.70% |
| 商品 nDCG@10 | 0.55638 | 0.62398 | 0.62398 | 0.70350 |
| FiQA Hit@1 | 34.26% | 39.51% | 39.35% | 43.83% |
| FiQA Recall@10 | 41.50% | 45.94% | 45.71% | 52.18% |
| FiQA nDCG@10 | 0.35756 | 0.39377 | 0.39174 | 0.44775 |

前两列来自[第三轮配对](INTENT_RAG_V3.md)，后两列来自[第四轮配对](INTENT_RAG_V4.md)。第五轮同轮对照中，商品的 Hit@1、Recall@10、nDCG@10 在优化前后均为 56.10%、84.70%、0.70350，FiQA 均为 44.14%、52.39%、0.45013。第五轮收益在耗时，跨轮波动不算排序提升。

## 最终公开记忆评测

主实验使用 Live API、gpt-6.1-sol、同一批 60 道多跳题和作者评分器。

| 口径 | 基线 | 最终版 |
| --- | ---: | ---: |
| 主多跳 60 题 | 30/60 | 40/60 |
| 三条证据等预算对照 | 30/60 | 32/60 |
| 单跳 15 题 | 14/15 | 15/15 |
| 失败补测后的重复配对 | 31/60 | 43/60 |
| 独立补充 30 题 | 13/30 | 16/30 |

主实验净增 10 题，12 胜 2 负，精确 McNemar p=0.0129。独立 30 题净增 3 题，p=0.25，只能作为方向性验证。

离线 1,300 道选择回放结果如下。

- 迁移多跳证据覆盖从 169/300 提升到 213/300
- 三条证据限制下为 183/300
- 单跳整体保持 295/300
- 单跳首条命中从 257/300 提升到 287/300
- LongMemEval 500 道选择结果没有变化
- 作者标签审计统计为 730 match、52 different、18 missing_edge

## 全量验证

### 第七轮

- [同模型改写对照](evidence/rag/v7/rewrite.json)覆盖 648 题。旧版让模型生成改写，首位 330、前十 489。新版让模型比较候选，首位 434、前十 550。分别提高 16.05 和 9.41 个百分点。工具中位数从 4.49 秒升至 5.26 秒，回执中的输入 token 总数约为旧版的 3.89 倍。
- [FiQA 引用对照](evidence/rag/v7/citations.json)按题号固定 100 题。V6 原问题检索与 V7 Live 的前三相关覆盖从 64 增至 81，最终回答引用标注相关文档从 47 增至 64。这个指标不能代表答案事实准确率。
- [转人工复测](evidence/rag/reads/contact.json)覆盖 56 个场景和 168 轮聊天。确认前没有建单，确认后登记 56 张工单，再次确认全部复用。三组搜索与回答接口各 4/4，合计完成 48 次模型请求。
- [并发复现](evidence/rag/reads/concurrent.json)定位到 Chroma 事件队列竞争，停用该组件后，4 线程 3,000 次读取的异常从 23 次降至 0 次。重新检索 1,648 题，前十顺序全部保持一致。另从[真实故障](evidence/rag/reads/incident.json)发现回答失败会误建单，将工单保护与 FAQ 快速检索分开。四组故障注入中，用户确认前误建单从 4 张降至 0 张。
- [物流连续验收](evidence/rag/reads/shipping.json)保留了同一版服务的两次运行。首次仅 99/105 次模型请求完成，2 轮降级，验收失败。中间一次[分批恢复](evidence/rag/reads/shipping_continuation.json)仅作独立评测。最后从空白存储重跑，110/110 次请求均完成，实际对话关键词 13/13，独立意图 10/10、回答评审 13/13，业务隔离通过。一次成功不足以证明上游稳定性。
- Windows Python 3.11 和含 PyTorch 的 Linux Python 3.12 均通过 2,014 项，覆盖率分别为 87.77% 和 87.93%。Linux 基础镜像通过 2,004 项，跳过 10 项可选依赖用例，覆盖率 86.46%。两个平台各通过 93 条离线复算命令。
- 复现与延迟、资源代价见[第七轮报告](INTENT_RAG_V7.md)。

### 第六轮

- Windows Python 3.11 与 Linux Python 3.12 含 PyTorch 的环境均为 1,895 项通过、0 跳过，覆盖率分别为 87.46% 和 87.63%。Linux 基础镜像通过 1,885 项，跳过 10 项依赖 PyTorch 的测试，覆盖率 86.07%。相比 V5，新增 231 项，覆盖率有所下降，仍通过 85% 门槛。
- 首次 Linux 回归有 2 项归档校验失败。将开发和 CI 的 NumPy 版本固定为实验使用的 2.4.6 后，两套系统重算的分层抽样计数和置信区间一致。两套系统分别通过 73 条离线检查。Ruff、依赖检查和五服务故障恢复演练均通过。
- 意图首批完成 2,429/2,429 次 Live 请求，独立追加 449/449 次。另测默认和增强配置 67/67 次。56 个新增找人判定经过 168 轮接口验证，用户确认前零写入，重复确认未多建工单。
- FiQA 随机抽样 100 题完成 200/200 次 Live 调用，引用标注相关来源的从 37 题增加至 48 题，输入 token 增加约 37%。商品 Live 两轮首位命中分别净增 1 题和净减 1 题，最终复测的改写调用从 89 次降至 24 次，旧路径有 1 次请求未完成。
- 商品和长文接口联调 8/8 通过。物流复测完成 110/110 次调用，独立评测 14/14，实际对话关键词 11/13。原始分母、失败原因、启用条件和复现命令见[第六轮报告](INTENT_RAG_V6.md)。

### 第五轮

- Windows Python 3.11 和 Linux Python 3.12 含 PyTorch 的环境均为 1,664 项通过、0 跳过，覆盖率分别为 89.73% 和 89.92%。Linux 基础镜像通过 1,654 项，跳过 10 项依赖 PyTorch 的测试，覆盖率 88.17%。
- 本机复跑 CI 的 60 条离线评测和校验全部通过，Ruff、依赖与三套 Compose 配置检查通过。五服务栈完成演示流程、应用重启、Redis 和 Chroma 故障恢复及监控检查。
- Live 意图配对共 2,126 个评测位置，首次有 15 个网关调用未完成，单独重试 15/15 完成，三组准确率增幅不变。新增 101 个间接找人样本均在用户确认前零写入，重复确认复用工单。增强检索 8/8 题联调通过。
- 物流最终网关调用完成 108/108，独立意图 10/10、逐轮评审 13/13。实际对话关键词 11/13。初次网关失败、第二次超时、修复及复测数据见[第五轮报告](INTENT_RAG_V5.md)。

### 第四轮历史记录

- Windows Python 3.11 含 PyTorch，1,457 项全部通过，覆盖率 89.61%。上一轮为 1,365 项、88.81%，本轮净增 92 项，覆盖率提高 0.80 个百分点。
- Linux Python 3.12 断网容器含 CPU PyTorch，1,457 项全部通过，覆盖率 89.82%。基础测试镜像 1,451 项通过，6 项依赖 PyTorch 的测试跳过，覆盖率 88.48%。
- 在本机复跑 CI 的 51 条离线评测与校验命令，51/51 通过。Ruff、依赖检查和三组 Compose 配置校验通过。
- 真实网关意图评测包含 1,626 个输入。八题增强服务联调全部通过，32 次网关请求完成，未意外建单。默认镜像 HTTP 演示的常规 8 题、物流 14 题及工单生命周期检查通过。
- 独立 Docker 五服务栈完成 Nginx 全流程、应用重启、Redis 与 Chroma 断连及恢复、Prometheus 降级采集验证。容器内神经检索复测 19 题首位命中，4 题按预期返回空列表。

## 其他模块的历史验证

下列记录来自此前的专项实验，本轮只对归档做了离线校验。

- Redis 并发和同时间戳测试各 16/16
- 最终 Live /chat 账号隔离测试答对第四跳记录
- 另一个账号的冲突记录没有进入模型上下文
- 测试没有创建工单副作用

## 当前仓库保留内容

- 生产源码和配置
- tests/ 下的单元、集成和安全测试
- docs/ 下的设计文档、学习讲义和最终报告
- docs/evidence/ 下的脱敏评测归档
- scripts/ 下的离线验证、Benchmark 和复现脚本
- third_party/ 下的官方代码引用，下载和校验公共数据的脚本
- Docker、CI 和依赖配置

本地保留虚拟环境、公开 Benchmark 原始数据和已校验的权重。`data/`、`logs/`、密钥和运行期数据库不随仓库提交。

## 需要在面试中主动说明的限制

意图主集参与过多轮错误分析。第六轮主集转人工仅有 25 个正例，召回变化的配对 p=0.0625。独立 800 条验证了同源 Bitext 上的改善，专项类别占比无法代表实际流量，且下单和修改地址两类仍无增益。主实验加载了公开示例库与竞争示例，默认部署未加载它们。间接找人只会触发确认。

FiQA 新路径只对符合条件的 V2 长文问答生效。V1 库不会自动迁移，示例 FAQ 不使用重模型。Live 重排需要把问题和候选片段传给服务商，延迟受网络和模型负载影响。商品模型有同源训练背景，无法证明跨域泛化。纯本地检索计时不含意图和回答生成。

公开 Benchmark 存在标签与最新事实不一致的样本。记忆专项中的独立 30 题也参与过检查，不能当作未见盲测。历史 Live 网关的未完成请求保留在各自主实验的分母中。检索覆盖率无法单独证明生成式阅读准确率。记忆关联检索默认关闭，只对已认证用户的明确只读历史问题启用。

## 关键复现入口

- python -m scripts.verify_v7_archive
- python -m scripts.verify_intent_defaults --check-code
- python -m scripts.verify_answer_reader
- python -m scripts.verify_rag_repeat --quality
- python -m scripts.audit_rag_changes --quality
- python -m scripts.verify_shipping_snapshot --report docs/evidence/rag/v7/shipping.json
- python -m scripts.verify_shipping_snapshot --report docs/evidence/rag/reads/shipping.json --check-code
- python -m scripts.resume_shipping_eval --report docs/evidence/rag/reads/shipping_continuation.json
- python -m scripts.verify_contact_flow --first docs/evidence/intent_recovery.json --extension docs/evidence/intent_generalization.json --report docs/evidence/rag/reads/contact.json --check-code
- python -m evaluation.intent_focus --recovery
- python -m evaluation.contact_generalization --check-code
- python -m scripts.verify_contact_flow --first docs/evidence/intent_recovery.json --extension docs/evidence/intent_generalization.json --report docs/evidence/rag/v7/contact.json
- python -m evaluation.answer_quality fiqa
- python -m evaluation.answer_quality ecom
- python -m evaluation.answer_live
- python -m scripts.check_answer_rewrite
- python -m scripts.verify_rag_repeat --answers
- python -m scripts.audit_answer_changes
- python -m scripts.verify_v6_archive
- python -m scripts.verify_retrieval_service --folder docs/evidence/rag/reads --check-code
- python -m scripts.verify_retrieval_service --folder docs/evidence/rag/reads --listwise --check-code
- python -m scripts.verify_rag_repeat --answers --report docs/evidence/rag/reads/repeat.json
- python -m evaluation.intent_focus
- python -m scripts.recheck_intent_failures
- python -m scripts.verify_contact_flow
- python -m scripts.audit_service_focus
- python -m evaluation.rag_latency
- python -m scripts.verify_rag_repeat
- python -m scripts.benchmark_passage_index
- python -m scripts.verify_retrieval_service --folder docs/evidence/rag/v5
- python -m evaluation.intent_revision
- python -m scripts.audit_intent_changes
- python -m evaluation.rag_revision
- python -m scripts.audit_rag_changes --stress-checks
- python -m scripts.verify_retrieval_service
- python -m scripts.verify_memory
- python -m scripts.benchmark_episode_paths --release
- python -m scripts.read_episode_paths
- python -m scripts.audit_episode_paths --selection docs/evidence/memory/path_release.json
- python -m pytest -q --cov --cov-fail-under=85
