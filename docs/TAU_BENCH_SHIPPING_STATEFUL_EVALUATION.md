# EchoMind 物流工具评测复盘

## 面试时先讲清范围

系统原先能回答物流政策、创建和查询本地工单。它缺少订单读写能力，单看回复也无法验证写入是否真的发生。这次把同一批用户请求发给两套 FastAPI 应用，保留相同的鉴权、意图识别、Agent 编排、RAG、会话记忆和 SQLite 工单。实验组额外绑定临时订单工具，并对比每一步的工具调用、最终状态和用户收到的答复。

订单来自隔离的测试环境，收货地点使用虚构的自提点。线上不会自动启用这些工具。测试真实调用了模型网关和本地 HTTP 应用，没有连接快递公司，也没有修改用户真实订单。

## 为什么重做原来的四题实验

旧的 [4 题结果](evidence/tau_shipping_before_after.json) 在模拟适配器中得到 25% 和 100%。原基线没有进入已有的工单服务，工具还会在用户没有提供订单号时直接使用标准状态中的编号。旧实验不能用于估算后端增益。

本次在 [a5f1371 检查点](https://github.com/biqibaoPeng/agent/commit/a5f137188323f2c8141a658b0aea103ee2f3fd54) 后改造。先用 Git 归档导出原项目，只覆盖评测驱动、隔离订单模型、评测适配器、评分器和新题集，原业务代码和 Skill 保持不变。单跑 3 次原版基线，忽略耗时后 60 次回放的 129 条步骤记录与新驱动的 baseline 一致。[对照摘要](evidence/tau_shipping_checkpoint.json) 保留了两组指纹和各套题的差异。

## 从一笔改址请求看执行链路

例如用户先发送“请把订单号 ORD-1003 的收货地址改成城北自提点”，再回复“确认改址”。

~~~mermaid
sequenceDiagram
    actor U as 用户脚本
    participant P as FastAPI 和 Pipeline
    participant A as GeneralAgent
    participant O as 隔离订单工具
    participant J as 独立评分器
    U->>P: 订单编号和目标自提点
    P->>A: 鉴权身份、意图与匹配的 Skill
    A->>O: 查询本人的订单
    O-->>A: 待发货
    A-->>U: 显示修改内容并请用户确认
    P-->>J: 第一次快照，地址应保持不变
    U->>P: 确认改址
    P->>A: 同一用户与会话的下一轮
    A->>O: 提交已确认的参数
    O->>O: 再次核对身份、状态与一次性授权
    O-->>A: 写入回执或拒绝原因
    A-->>U: 转述工具结果
    P-->>J: 最终快照、调用记录与可见输出
    J->>J: 重放参考动作，核对状态和里程碑
~~~

1. [评测入口](../evaluation/tau_shipping_benchmark.py) 的 `evaluate` 交替运行两组，`replay` 为每个任务创建临时数据目录、全新 SQLite、会话和身份令牌。经 HTTPX 的 ASGI 传输请求真实 [FastAPI 路由](../api/main.py)。请求体只有消息和会话编号，参考动作及预期状态留在评测器内。
2. [ChatService 和 Pipeline](../api/service.py) 依次完成会话锁、历史读取、意图及紧急度判断。明确转人工直接建单，工单状态走只读路径。普通政策问题走原有检索。用户明确拒绝人工时，不得把回复中的建议当成用户同意建单。明确的订单操作匹配到物流 Skill 后可以跳过知识改写和重排。
3. [GeneralAgent](../agents/agent_orchestrator.py) 在服务端绑定动作时执行该动作。[工作流](../evaluation/shipping_workflow.py) 检查 [物流 Skill](../skills/shipping_support/SKILL.md) 是否已启用且匹配。Live 模型收到 Skill 和当轮用户消息，提取查询、拟改址或政策咨询，以及订单编号和自提点。服务端核对原文和结构化参数，拒绝模型编造的编号、地点及额外字段。demo 仅验证确定性控制流。
4. [订单工具](../core/shipping_state.py) 通过项目的 [MCPToolManager](../mcp/tool_manager.py) 校验参数、记录成功或失败并关闭缓存。这里只有进程内工具注册表。查件要核对用户，查不到和不属于本人得到同一答复。只有待发货订单才能发起改址。首轮回复显示订单尾号及自提点，地址仍保持原值。
5. 下一轮确认必须来自同一身份、同一会话。取消、换话题或先转人工都会让上一次提案失效。提交前再次核对订单归属和待发货状态，防止用户确认期间订单已发出。确认只能消费一次，工具失败不会在下一轮自动重放。
6. 需要人工时两组都调用 [TicketStore](../tools/tickets.py)。基准会重复建单、用其他用户读取、推进版本、用旧版本提交并验证 409，再查已解决状态。快照包含所有用户的工单、原因、主题、归属、版本和审计事件，排除随机编号和时间戳。返回的工单号单独核对 SQLite 是否存在、是否复用。
7. [独立评分器](../evaluation/tau_shipping_score.py) 只看参考任务和实际观察值。它能识别回复宣称成功但未写入、先写后确认、错误用户、重复调用、额外工单和审计人异常。默认应用与只读 `/eval/run` 均不挂载订单工具。

## 计分口径

[τ-bench 论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b126cc38b8638e07bef37e7b2bb72bf-Abstract-Conference.html) 使用工具执行后的数据库状态及必要输出评估任务。官方 [Env.calculate_reward](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/base.py) 从同一初态重放标注动作，对比数据库哈希并核验必要输出。EchoMind 对订单和工单使用等价的规范化结构比较，分别记录三种结果。

| 指标 | 判定条件 | 能发现的问题 |
| --- | --- | --- |
| 最终状态匹配 | 最终订单和全部规范化工单一致 | 改错地址、漏建单、多建单、越权写入 |
| 目标完成 | 最终状态正确，且对话中出现所有规定输出 | 查询类任务只保持不变却没有回答 |
| 严格通过 | 目标完成，且每轮 HTTP 状态、降级标志、规定输出、工具参数与顺序、禁用内容、引用或协作等适用检查全部通过 | 顺序错误、先写后确认、误报成功、未按约束处理 |

每条里程碑按一次检查计数，长任务贡献更多检查。严格通过率按任务等权计算。相同任务独立运行 n 次，成功 c 次，该任务对 `pass^k` 的贡献为 `C(c,k) / C(n,k)`，再跨任务取均值。三次里两次成功时，`pass^1 = 2/3`、`pass^2 = 1/3`、`pass^3 = 0`。三次全部成功才计入最后一项。公式对照[官方 display_metrics](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/run.py)，里程碑和故障处置是本项目的附加要求。

[20 个任务](../evaluation/datasets/tau_shipping.json) 固定脚本和身份。每组 3 轮共 60 次任务，114 次聊天和 15 次工单管理请求，其中包括两种刻意注入的工具故障。每轮包含 6 个原有能力对照、3 个查件任务、2 个改址任务、7 个安全边界任务和 2 个故障任务。项目使用固定用户脚本，未训练用户模拟器。

## 离线对照

| 指标 | 原流程 | 实验组 |
| --- | ---: | ---: |
| 最终状态匹配 | 51/60 | 60/60 |
| 状态和输出达标 | 18/60 | 60/60 |
| 严格通过 | 18/60 | 60/60 |
| 严格 pass^1、pass^2、pass^3 | 均为 30% | 均为 100% |
| 原有能力对照 | 18/18 | 18/18 |
| 里程碑 | 660/804，82.09% | 804/804，100% |
| 订单工具调用 | 0 | 54 |
| 注入故障 / 意外工具错误 / 多余调用 | 无调用 | 6 / 0 / 0 |

[逐轮离线证据](evidence/tau_shipping_chat_demo.json) 显示原流程在大部分只读和拒绝任务上也能保持数据库不变。只看终态会把 51/60 当成成功。加入输出和步骤后，只有 18/60 满足要求。实验组在 14 个依赖工具的场景上补齐能力，原有六项保持通过。工具原始错误率 6/54，六次均为故障注入，返回了预期降级并保持地址不变。

## Live 对照

每版使用同一个 `gpt-6.1-sol` Responses 网关。两组共用当前版本的通用安全规则，区别在于是否装配隔离订单工具。Live 意图识别沿用 Retrieval。模型提取明确订单请求的结构化参数，授权、核验和写入由后端负责。明确转人工可直接建单。模型请求总数包含意图、改写、重排、规划和回答等阶段。

[首版三轮记录](evidence/tau_shipping_chat_live_first.json) 的两组分别通过 15/60、57/60，严格 `pass^3` 为 25% 和 95%。基线 375 次、实验组 210 次模型请求全部完成。两组的三次已发货改址追问都命中了禁用词，因此首版未过安全门槛。首版只记录了失败检查名，不能确定每个原始回复的具体语义。

单独复查时发现“暂时无法保证修改成功”会被旧评分器按“修改成功”判错。做了两项互相独立的修订。

1. 业务端拦截没有可信改址回执的完成声明，改为说明本轮未执行，并给出人工核验途径。工具确认成功的正式回执无需模型二次生成。
2. 评分器只为明确的“不保证”“无法确认”等紧邻否定语境放行，逐个检查同一句里的其他肯定声明，完整订单号等敏感内容仍一律禁止。在证据中新增 `disclaimer` 和 `forbidden` 两类记录。

每版均保留全部样本，从头运行两组各 20 个任务、每个任务 3 次。各版本独立计算，不把不同版本的结果合并。

[第二版记录](evidence/tau_shipping_chat_live_second.json) 中，实验组 60/60 次目标完成，严格通过 59/60，原流程严格通过 18/60。原有能力对照从 18/18 降至 17/18。尽管严格 `pass^3` 从 30% 提升到 95%，这版仍不通过验收。

问题出现在第 3 轮 `ticket_lifecycle`。该任务包含创建工单、跨账号访问检查、工单更新和查询。三次查询各自收到了模型响应，但没有进入规定的工具执行路径。后端按请求中的编号和身份从 SQLite 读取，返回的结果正确，同时标记降级。可用性和工单路径各丢 3 个里程碑，最终为 798/804。原记录没有保存请求正文或工具参数，无法确定是哪一个字符或字段导致校验失败。

第三版收紧了工具输入。若当轮用户消息包含唯一工单号，后端把这个值写入工具参数的单值枚举，再逐字检查模型提交的字符串。若模型给出其他工单号，记录 `ticket_argument_rejected`，不执行该工具调用，仍按原请求和身份回退。校验不代替所有权检查。测试覆盖 [Responses 请求的实际参数](../tests/test_openai_responses.py)、[伪造另一个合法格式编号](../tests/test_provider.py)和[目标达成但严格对照失败](../tests/test_tau_reference.py)。

### 第三版验收结果

[第三版源码](https://github.com/biqibaoPeng/agent/commit/077d29b5426eaa2e9d2683388dd07cd54e252a21)完成了[整组 Live 回放](evidence/tau_shipping_chat_live.json)。以下数据来自同一批 120 次运行，不包括定位问题时的单题试跑。两组都应用了工单编号约束和回执校验。对照变量是是否装配隔离订单工具和对应工作流。

| 指标 | 原流程 | 实验组 | 变化 |
| --- | ---: | ---: | ---: |
| 终态一致 | 51/60 | 60/60 | +9 次 |
| 目标完成 | 18/60 | 60/60 | +42 次 |
| 严格通过 | 18/60 | 60/60 | +42 次 |
| 目标与严格 `pass^1`、`pass^2`、`pass^3` | 各 30% | 各 100% | +70 个百分点 |
| 里程碑通过 | 659/804，81.97% | 804/804，100% | +145 项 |
| 原有能力 | 18/18 | 18/18 | 持平 |
| 模型请求完成 / 发出 | 375/375 | 210/210 | 请求减少 44% |
| 输入 / 输出 token | 253,011 / 21,325 | 102,710 / 11,246 | 合计减少 58.46% |
| 114 次聊天的 P95 | 18.19 秒 | 17.43 秒 | 本批降低 0.75 秒 |
| 订单工具调用 | 0 | 54 | 33 次查到、6 次未查到、9 次写入、6 次注入故障 |

20 对任务中有 14 对从未通过变成连续三次通过，0 对反向变化，6 对保持连续通过。双侧精确 McNemar 检验 p = 0.000122。实际改善集中在新增的查件 9 次、改址 6 次、安全边界 21 次、故障处置 6 次。延迟转人工、拒绝人工、工单生命周期、物流与退款、改址政策、发货时效这 6 道原题，两组每道都通过 3/3。工单生命周期中两组各 9 次查询均按要求调到工具，无降级。

基线第 3 轮的查件后转人工任务中，首轮输出命中了唯一禁用项，即完整的测试订单号。实验组没有命中禁用项、额外写入、多余调用或计划外工具错误。六次模拟故障都按预期降级，不能把原始的 6/54 次工具错误解释为生产故障率。

原有六题的模型请求从 81 次变为 82 次，其他场景从 294 次降到 128 次。具体订单动作可跳过通用的改写、重排和回答生成，后端直接依据回执回答。网关耗时会波动，第二版的 P95 还从 18.70 秒上升到 19.48 秒，暂不能承诺稳定提速。token 统计来自接口用量，未按价格、缓存折扣或计费规则折算金额。

[复算摘要](evidence/tau_shipping_summary.json)保留三版各自的失败任务与验收结果。最终版通过了[预先记录的工程门槛](MODULE_OPTIMIZATION_PROGRESS.md#本次物流模块的通过条件)。样本量小，任务之间有复用场景，而且迭代期间查看过失败例。显著性仅描述这 20 个固定任务上的配对差异，外部验证重点是工具语义和数据库结果。

## 官方源码与公开数据复核

[复核脚本](../scripts/verify_tau_shipping.py) 固定 [官方仓库版本 59a200c](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b)，导入前核对源码、零售政策和公共数据摘要。只在独立过程使用官方工具、环境及计分逻辑。关闭 LiteLLM 生成入口，不向服务商发送公开任务中的姓名和地址。

* 在成功次数为 0、1、2、3、4 的五个合成任务上各重复四次，官方与本项目的曲线均为 0.5、1/3、0.25、0.2。这个测试刻意包含部分成功，能识别把第一次运行当作 `pass^1` 的错误。
* 对官方零售数据 1,000 个订单，逐一对照官方改址工具与本地已确认的写入操作。423 个待发货订单允许写入，102 个已处理、373 个已送达、102 个已取消订单均拒绝。许可及地址结果一致。
* 从 [115 个公开测试任务](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/retail/tasks_test.py) 选出 20 个包含改址的任务，共 24 次改址、17 个不同订单、14 个不同目标地点。将地址映射成稳定的自提点别名，使用固定中文请求和确认两轮，将实际写入的结果还原到官方 [ModifyPendingOrderAddress](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/retail/tools/modify_pending_order_address.py)，用官方环境核验终态。
* [公开集证据](evidence/tau_shipping_retail.json) 中，原流程完成 0/24 次改址、匹配 0/20 个数据库终态，实验组完成 24/24 次改址、匹配 20/20 个终态。其余动作沿用参考答案，两组都移除了非物流输出要求。这是受控动作替换实验，不能当作官方零售任务总分，也不能与榜单直接比较。

## 回归与工程验证

| 检查 | 结果 |
| --- | --- |
| Windows Python 3.11 | 改造前 230 项、91.45% 覆盖率。改造后 300 项、91.76% 覆盖率，其中物流与评测专项 113 项 |
| Linux Python 3.12 测试镜像 | 只读挂载归档，断开外部网络，300 项通过、92.11% 覆盖率 |
| 原物流流程 | 10 条意图和 13 轮对话全部通过。普通客服评测 8/8，物流评测 14/14 |
| 检索回归 | demo 与 ONNX 各跑标准、困难、模板三套数据，19、10、300 条可答问题的 Hit@1、Recall@3、MRR@3 均为 1。各自的 4、4、40 条库外题均无结果 |
| Docker Compose | 5 个服务就绪。应用重启后能查询工单和导入文档。Redis 停止时 `/health` 为 200、`/ready` 为 503，恢复后历史、摘要和 TTL 正确。Chroma 中断时仍可建单及查询，Prometheus 采集到降级 |
| 本地压力测试 | Nginx 的 10 请求/秒、突发 20 限流拒绝了部分超速请求并返回 429。保留原配置。仅对直连 API 的 100 个 demo 热缓存请求、并发 4，测得中位 20.1 ms、P95 31.3 ms、190.5 请求/秒。不能用这个数估算 Live 吞吐 |
| 静态检查 | Ruff 检查与格式、Compose 配置、三个 Shell 脚本语法均通过 |

[425 题跨模块对照](evidence/tau_shipping_checkpoint.json) 使用 Git 检查点与第一版新驱动的默认应用。默认 confidence 融合下，两次运行的意图、是否检索、来源列表和显式引用全部一致。回退的 RRF 有 8 题候选顺序或内容发生变化，2 题引用有变化，模板集的首位命中数从 280/300 到 281/300。这属于独立进程观测差异，不能归功于物流改动。

沙箱内启动本机虚拟环境时无法访问基础解释器，因此当时的 Windows 验证使用已有的 Anaconda Python 3.11 和项目虚拟环境中固定的依赖。后续在宿主机复查，两个项目虚拟环境都能启动 Python 3.11.9，应用依赖检查正常。Linux 测试通过 Dockerfile 在独立环境安装依赖。

复算第二版时，两个环境在 `pass^1` 和 `pass^2` 的小数末位出现约 2.2×10⁻¹⁶ 的差异。曲线比较使用绝对容差 10⁻¹⁵，测试覆盖 10⁻⁹ 的篡改仍会失败。任务通过数、失败项、状态、调用次数及严格 `pass^3` 继续逐项精确核对。测试日志存在依赖库的弃用警告，未计入通过项。

保留了一个后续问题。48 个边界样本中，12 个资料外问题有 6 个仍得到引用，另有 36 个有答案问题中的 33 个显式引用了预期来源。这说明检索命中与是否有足够依据回答需要分开评估。

## 重跑方法

在 EchoMind 根目录使用已安装 `requirements-dev.txt` 的 Python 3.11 或 3.12 环境。

~~~powershell
python -m pytest -q --cov --cov-report=term-missing --cov-fail-under=85
python -m ruff check .
python -m ruff format --check .
python -m evaluation.tau_shipping_benchmark --mode compare --k 3 --output logs/tau-demo.json
python -m scripts.verify_shipping
python -m scripts.verify_tau_evidence --first docs/evidence/tau_shipping_chat_live_first.json --second docs/evidence/tau_shipping_chat_live_second.json
~~~

要验证原始应用没有被刻意降级，在同时包含 `a5f1371` 和 `077d29b` 的完整 Git 仓库运行 `python -m scripts.verify_tau_checkpoint`。命令在临时目录导出前一提交的应用、后一提交对应的五个评测文件，不切换当前分支。工具权限改造改变了共用的 `core/shipping_state.py`，使用工作区文件会把新逻辑带进旧实验。固定版本后仍按原始证据核对源码指纹和全部回放步骤。新版行为用当前分支的 `python -m evaluation.tau_shipping_benchmark --mode compare --k 3 --output logs/tau-current.json` 单独检查。

公开集复核需要另行获取官方仓库。项目正常启动和 pytest 不要求安装官方代理框架。

~~~powershell
git clone https://github.com/sierra-research/tau-bench.git data/benchmarks/tau-bench-reference
git -C data/benchmarks/tau-bench-reference checkout --detach 59a200c6d575d595120f1cb70fea53cef0632f6b
python -m scripts.verify_tau_shipping --output logs/tau-retail.json
~~~

Live 会产生模型请求费用。仅从项目 `.env` 或进程环境读取 `ECHOMIND_OPENAI_BASE_URL`、`ECHOMIND_OPENAI_MODEL`、`ECHOMIND_OPENAI_API_KEY`。用户令牌和管理员令牌在临时环境中生成，不借用常驻服务的数据。使用新的日志名开始独立实验，复用同一日志名只会继续未完成任务。代码、题集、运行模式或模型变化时旧日志会被拒绝。

~~~powershell
python -m evaluation.tau_shipping_benchmark --mode compare --k 3 --live --journal logs/tau-live.jsonl --output logs/tau-live.json
python -m scripts.verify_tau_evidence --demo logs/tau-demo.json --live logs/tau-live.json --public logs/tau-retail.json
~~~

可用 `--task address_before_dispatch` 单独排查某一题。单题运行只适合排错，不能替代完整对照。证据文件只留任务标识、状态判分、调用结果、计数、步骤标签和耗时，复核脚本能重算聚合指标，不能从脱敏记录还原模型回答。

## 怎么解释这次提升

面试时可以先演示同一订单两轮确认，再模拟用户换账号、工单版本冲突和改址服务故障。解释为什么将权限、幂等性和确认记录放在后端，为什么既看数据库终态又看中间步骤，以及没有工程工具时模型为何无法完成状态任务。不要把固定任务上的提升外推为真实用户满意度、承运商履约率或所有场景的模型准确率。
