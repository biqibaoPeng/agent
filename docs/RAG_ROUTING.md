# EchoMind 的检索路径选择与 RAGRouter 复现

本轮以减少模型请求为主指标。[验收规则和独立问法先于代码提交](https://github.com/biqibaoPeng/agent/commit/5b787ae75c13540be1b3682d159b867619c06d0f)。意图识别保持 Retrieval，知识检索保持置信度融合，单 Agent 知识回答仍核验每条引用。

## 从一次请求读懂改动

在上一轮 48 个客服问题中，完整流程发出 176 次模型请求，48 次用于最终回复。原来每次知识检索都先付出查询改写的成本。现实中，用户问“退款多久审核”时，原查询就可能命中《退款政策》。再改写三遍会多一次生成，有时还会把多份不相关文档带进重排。

1. [api/service.py](../api/service.py) 的 `Pipeline.run` 先识别意图和紧急度，处理工单、转人工、物流工作流、多轮指代等既有逻辑。只有启用自适应检索，且没有状态化物流工作流时，才可能请求试探性检索。
2. [agents/agent_orchestrator.py](../agents/agent_orchestrator.py) 的 `can_probe_retrieval` 检查意图置信度、Agent 协作、会话历史、用户上下文、物流单号和操作风险。仅允许首次、低或中紧急度的查询、技术、账户和账单问答。意图服务失败、含工单或有用户历史时仍走原路径。
3. [mcp/tool_manager.py](../mcp/tool_manager.py) 通过原工具注册表和超时、熔断、缓存逻辑查询知识库，召回最多 5 条。两条路径共用 `_merge_hits`，先过滤兜底项和不支持原问题操作的文档，再合并重复块。已做过的原查询不重复调用。
4. [core/retrieval_routing.py](../core/retrieval_routing.py) 用第一篇文档的内容、标题、业务词和排名分差计算支持分。支持充分时直接提供前 3 条文档，轨迹记录 `retrieval_direct`。否则继续改写，合并原检索与新增检索，按原策略重排。所有分支失败仍标记知识库不可用。
5. 最后通过原来的业务 Agent 生成回答，由 [core/evidence.py](../core/evidence.py) 验证证据。直取不跳过最终模型和证据核验。工单创建、查询和物流写操作的授权边界保持不变。

### 路由规则与适用范围

从查询和首篇文档取词。若没有任何重合，或仅重合一个普通词且没有标题或概念支持，保留完整流程。用户明确要求的操作必须全部出现在首篇文档中。若分数缺失或无效、首篇为零分、第二篇得分达到首篇的 80%，同样保留完整流程。

设首篇得分为 `s1`、次篇为 `s2`，没有次篇时 `s2 = 0`。标题奖励会使原分数达到 1.15。以下支持分与置信度融合方式绑定，不能直接解释为答对概率。

~~~text
gap = 1 - s2 / s1
direct = min(1, s1) × (1 + gap) / 2
full = 1
按成本从低到高检查两条路径，选分数与最高分相差不超过 0.35 的第一条
~~~

例如，首篇为 1.0、次篇为 0.6 时，直取分为 0.70，通过检查。若次篇升至 0.85，两篇难以区分，沿用完整检索。完整路径的 1 是保守参照值。两条路径的实际生成质量只能用对照实验来检验。

### 校准记录

仅在已有的 340 道模板回归题上观察支持分分布。300 道可答题的目标文档全部在前三位，40 道库外题均无命中文档。下表计算的是检索条件能覆盖多少题，尚未叠加业务风控条件。

| 分差阈值 | 满足直取的题数 | 其中首篇正确 |
| ---: | ---: | ---: |
| 0.10 | 135 | 135 |
| 0.20 | 229 | 229 |
| 0.25 | 254 | 254 |
| 0.30 | 268 | 268 |
| **0.35** | **275** | **275** |
| 0.40 | 278 | 278 |
| 0.50 | 279 | 279 |

采用 0.35 后再放宽到 0.50 只额外覆盖 4 题。模板题很容易，连原查询的首篇命中率也已饱和。这些结果只支持选取一个保守的工作点，无法证明泛化效果。

专项测试曾发现，单独写 `SF` 加数字的编号会漏过原来的带前缀单号检查。成本路由现在单独排除裸单号、全角单号、已提取的订单实体、改址和签收争议。保留原分类器对技术错误码的处理。

## 论文复现与工程适配的区别

[RAGRouter 论文](https://papers.neurips.cc/paper_files/paper/2025/file/1759a83b007f0685c3fbc460fa1b6395-Paper-Conference.pdf) 发表于 NeurIPS 2025。作者训练一个含文档分支的路由器，从 15 个候选生成模型中选一个。第 4.3 节先将候选按成本排序，再从与最高分相差不超过阈值的候选中选第一个。本项目将这个选择规则实现为 `cheapest_within`。公开复现和客服应用共用这个函数。

* **公开实验**调用[作者固定版本](https://github.com/OwwO99/RAGRouter/tree/808fef7568443e41394ea8197112b1a9c24e5ca1)的 `get_dataloader`、`RAGRouter`、`train` 和 `eval_router`。导入代码前核对源码、数据、编码器权重与词表的摘要。输入是作者提供的 WebQ local 1,000 道训练题、240 道测试题，以及 15 个模型在有无检索时的历史标签。没有在本地运行这些生成模型。
* **客服应用**只配置一个 Live 生成模型。按原意图选择技术、账单或通用 Agent，以检索元数据判断能否省掉一次改写和可能的一次重排。首篇支持分属于 EchoMind 自行设计的启发式特征。没有把英文 WebQ 权重接入中文客服，也没有根据测试答案训练路径选择器。
* **评价口径**。用训练集命中次数最多的 ID 11 作为固定对照，训练集命中 511 道，测试集命中 113 道。只看查询的分支也按同一批有检索标签判分。以测试标签事后选最佳固定模型可达 121/240，这个值只作为参考。按每题标签挑模型给出理论上限。表中模拟延迟使用论文表 1，并按作者 `model_map.json` 的 ID 重新对齐。项目实测的端到端时间另列。
* **训练设置**。固定种子 42、批大小 64、10 轮、AdamW 初始学习率 5e-5、每轮乘 0.95，分类项权重 2.0，对比温度 0.2。只取第 10 轮。原论文使用 RTX 4090D。这里使用 8 GB 显存设备，保留 FP32，右侧只去掉整批全为 padding 的列，保留 512 个 token 的上限。将独立的编码阶段拆成每块 8 条并在反向传播时重算，拼回原批后再做注意力和损失计算。保留每轮预测 CSV，不保存作者原来的整模型序列化对象。分块会改变训练时随机掩码的排列，不能保证逐位重现论文。
* **实验过程**。第一次离线启动时 Transformers 尝试解析未缓存的可选算子，在开始训练前失败。关闭外部算子加载后，整批 FP32 在第一轮遇到显存不足。随后使用上述分块方式从种子 42 重新开始。没有把失败轮次当成独立实验。
* **批次诊断**。作者将二维的候选模型向量和二维的文档表示传入 `MultiheadAttention`。按照 [PyTorch 输入形状定义](https://docs.pytorch.org/docs/2.11/generated/torch.nn.MultiheadAttention.html)，二维输入会按无批次序列处理。对同一权重和同一题序追加逐条推理，记录模型选择变化。该诊断衡量分批敏感性，不足以证明读取了测试标签。

### 公开 WebQ 实测结果

第 1 至 10 轮分别命中 108、118、120、124、122、128、126、131、131、132 道。训练和测试均按作者的 local 分割读取。下表可直接从[第十轮的 240 条路由预测和标签](evidence/routing/webq.json)复算。两次未完成的训练尝试不参与统计。

| 选择方式 | 命中数 / 240 | 准确率 | 按论文表 1 加权的毫秒数 |
| --- | ---: | ---: | ---: |
| 训练集最强的固定模型 | 113 | 47.08% | 175.42 |
| 只看查询，使用同样的检索标签评分 | 129 | 53.75% | 802.68 |
| 作者模型，按原批次预测 | 132 | 55.00% | 702.30 |
| 同一模型，逐条预测 | 129 | 53.75% | 810.14 |
| 原批次，分差 0.01 | 133 | 55.42% | 398.86 |
| 原批次，分差 0.025 | 118 | 49.17% | 202.38 |
| 原批次，分差 0.05 | 119 | 49.58% | 72.51 |
| 原批次，分差 0.10 | 88 | 36.67% | 22.97 |
| 已知每题真值的理论上限 | 187 | 77.92% | 不适用 |

按原批次比固定模型多答对 19 道，31 胜 12 负，双侧精确 McNemar p = 0.0054。与只看查询相比，12 胜 9 负，p = 0.664，没有足够证据证明文档分支本身有稳定增益。原批次和逐条预测在 84/240 道题上选了不同的模型，其中 21 道影响答题正误。考虑到这个现象，应用内的路由保持逐请求独立。

第十轮 55.00% 低于[论文表 2](https://papers.neurips.cc/paper_files/paper/2025/file/1759a83b007f0685c3fbc460fa1b6395-Paper-Conference.pdf)的 WebQ 56.67%，相差 4 题。复现了方法和训练流程，单次运行未重现完全相同的分数。分差 0.01 比无阈值多对 1 题，10 胜 9 负，p = 1.0。这组扫描只展示权衡，不用于事后选择主结果。论文表 1 的模拟耗时没有计入用户网关、检索、路由器或应用自身耗时。

## Live 评测协议

主测沿用[六类客服回归题](../evaluation/datasets/evidence_faq.json) 48 道，另测[新问法](../evaluation/datasets/routing_unseen.json) 24 道。两套题中可答和依据不足各占一半。两组分别通过 ASGI 调用 `/chat`，按题交替先后顺序。使用同一网关和模型，2 个独立客户端、2 个隔离知识库、临时工单库、每题全新用户，每题前清理工具缓存。没有在两组间复用模型结果。延迟含后端和网关往返，未计浏览器、外部 HTTP 代理和前端渲染。

* 可答题要求回复命中固定事实表达式并引用目标文档。依据不足题要求文本表明不确定且来源为空。降级或转人工均不计通过。统计这两类时分别计算，不用总分抵消某类的退步。
* 主指标为发出的模型请求总数，包含失败请求。对逐题调用次数的胜负进行双侧精确符号检验，去掉平手。额外用固定种子 42 重采样 10,000 次题目对，展示总节省比例的百分位区间。P50 与 P95 用最近秩。只有 48 道主测和 24 道新问法，不能把没有显著退化解读为统计等效。
* 单独执行七个受保护业务步骤，用临时数据检查建单、本人读取、跨用户读取、未登录读取、普通用户改状态、双 Agent 协作、地址变更、紧急程度、无支持操作和跨轮追问。只产生隔离测试工单。物流系统没有连接真实承运商。
* 发布归档保留问题 ID、判定标签、所引文档、轨迹、回答摘要和用量。可复算统计，不能从回答摘要独立还原语义质量。原文仅留在被 Git 忽略的本地日志用于复核。

### 首轮业务对照中的失败

[首轮对照](evidence/routing/controls_first.json)保留所有 14 步。两组都仅给主动转人工的用户创建一张工单。本人读取 200，另一用户读取 404，匿名读取 401，普通用户修改状态 403，状态保持 open。完整路径的技术和账单协作在 120 秒达到测试超时，5 个模型请求只有 4 个完成。自适应组的改址问题走了原检索路径，4 次调用中改写失败 1 次，退回原查询，最终回答成功。两处失败都发生在没有直取的步骤，不能计为成功，也不足以归因于路由策略。

首轮控制脚本在收尾时才取得脚本摘要，当时已给后续实验增加分阶段计时。首轮的 driver 仅代表落盘时的磁盘文件，不能标识运行时的脚本版本。第二轮在启动时固定代码和脚本摘要。补充的保护条件会在读取 Redis 的工作记忆已降级时保留完整路径，以免把丢失的上下文当作首轮。

## 复查与回退

### 不调用生成模型

在应用环境执行以下命令。校准需要 Chroma 用的 MiniLM 嵌入缓存，首次运行可能下载。其余检查使用已归档数字或本机测试网关。

~~~powershell
python -m scripts.ragrouter_reference
python -m scripts.verify_routing
python -m scripts.check_routing_controls
python -m pytest -q tests/test_retrieval_routing.py tests/test_tool_manager.py
python -m scripts.benchmark_routing --calibrate
~~~

### 从作者源码重训

另建 Python 3.11 环境，避免将 PyTorch 和训练依赖带入生产镜像。GPU 机器先安装匹配驱动的 PyTorch 2.11，复现所用版本为 `2.11.0+cu128`。在项目根目录执行以下命令。作者目录、编码器和训练输出均位于 Git 忽略目录。首次下载需要网络，训练进程关闭了远程模型加载。

~~~powershell
python -m pip install -r requirements-ragrouter.txt
git clone https://github.com/OwwO99/RAGRouter.git data/benchmarks/ragrouter-reference
git -C data/benchmarks/ragrouter-reference checkout --detach 808fef7568443e41394ea8197112b1a9c24e5ca1
python -m scripts.ragrouter_reference --fetch-encoders
python -m scripts.ragrouter_reference --check
python -m scripts.ragrouter_reference --train logs/webq-replay --archive logs/webq-replay.json
python -m scripts.ragrouter_reference --archive logs/webq-replay.json
~~~

脚本锁定 [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130) 和 [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2/tree/7b0235231ca2674cb8ca8f022859a6eba2b1c968)，只读取 safetensors、词表和配置文件。若已经下载并校验，可以跳过克隆和下载。

### 重跑收费的应用实验

切回项目应用环境。网关、模型和凭据从进程环境或本地 `.env` 的 `ECHOMIND_OPENAI_BASE_URL`、`ECHOMIND_OPENAI_MODEL`、`ECHOMIND_OPENAI_API_KEY` 读取。每次完整重跑选一个新名称。中断时原名可以接续已经完成的题对，代码、模型、网关或数据改变时拒绝混合续跑。

~~~powershell
python -u -m scripts.check_routing_controls --live --run routing-replay
python -u -m scripts.benchmark_routing --live --run routing-replay
python -m scripts.verify_routing --folder logs/routing-replay --enforce
python -m scripts.check_routing_controls --archive logs/routing-replay/controls.json
~~~

将 `ECHOMIND_RETRIEVAL_ROUTING=full` 写到本地配置并重启服务可恢复完整检索。切换到 `adaptive` 只改变单 Agent 知识问答的检索成本。Demo、RRF、旧版证据策略和独立的知识搜索接口始终沿用原路径。回退不更改知识库、会话数据或工单。
