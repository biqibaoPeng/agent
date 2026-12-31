# EchoMind 物流专项 · 真实模型验证报告

本文记录历史版本。当前 [V5 验证流程](INTENT_RAG_V5.md)把 10 条独立意图拆为 3、3、3、1，10 段对话仍各用一批，合计 14 批。汇总时仍按 1 个意图结果和 13 个逐轮结果计分。

[返回改造复盘](LEARNING_07_LOGISTICS_IMPLEMENTATION.md) · [脱敏原始回答与评分](evidence/shipping_live.json) · [固定用例](../evaluation/datasets/shipping.json) · [验证入口](../scripts/verify_shipping.py#L349)

本文保留首次运行当时的行为和分数。下文行号用于定位当前的对应实现，评审上下文、工单回执和查单分支都已发生变化。后续可对照[独立评审复测](PRIVACY_EVALUATION.md#物流专项的三处关键词差异)与[连续会话验收](SUPPORT_JOURNEY.md)。

**本次跑完了完整流程，质量门禁未通过。** 2026 年 12 月 21 日，Tasksetly 网关返回的模型名为 `gpt-6.1-sol`。120 次 Responses 请求都取得了完整结果，13 轮业务对话无降级。独立评测有 5 轮低于 0.75。原脚本还报告了一次评测隔离异常，后续复现实验见第 5 节。

| 面试时常被问到的问题 | 这次实测能回答什么 |
|---|---|
| 能把问题分给合适的 Agent 吗 | 10 条独立意图中正确 9 条，Macro-F1 为 0.7333。物流加退款的主标签错了，协作路由仍调用了两个 Agent |
| 检索到了该用的资料吗 | 需要资料的 11 轮都在前三条来源里找到了预期文档。海外配送返回空来源，转人工跳过检索 |
| 回答质量怎么样 | 评委通过 8/13 轮，平均分 0.7725。按整段对话每轮都通过计算为 5/10 段。样本均为合成问题 |
| 后端能可靠处理人工工单吗 | 本次验证了显式转人工、重复请求去重、其他用户读取返回 404、两次工具查询、状态流转和结单 |
| 响应有多快 | 12 轮调用模型的对话中位耗时 13.49 秒，最慢 24.77 秒。显式转人工只走后端，耗时 4.28 毫秒 |
| 是否能直接查快递 | 项目提供配送政策、查件引导和客服工单查询。尚未接入真实订单、承运商、改址或退款执行系统 |

## 1. 怎么跑的

本次只进行了一次通过预检的完整外部实验。较早的一次交互预检收到 HTTP 401，脚本当即停止，未启动物流用例。那次请求单独记录，不计入本次 120 次。无法仅凭 401 判断当时的具体认证原因。

1. 运行 `python -m scripts.verify_shipping --live --tasksetly --report <新文件>`，终端隐藏输入独立项目密钥。[预检](../scripts/verify_shipping.py#L341) 用标准 Bearer 向 `https://tasksetly.com/v1/responses` 发一条短文本请求，收到 `OK` 后再启动应用。网关只对外报告了一个模型名，无法据此核实底层路由。
2. [验证脚本](../scripts/verify_shipping.py#L165) 在 Windows Python 3.11.9 进程内通过 HTTPX ASGI 请求 FastAPI，调用真实外部模型。使用临时 SQLite、嵌入式 Chroma、缓存的 ONNX 嵌入模型、两个临时用户和一个管理员，加载了 4 个 Skill。Redis、Nginx 和独立 Chroma 服务在此前的部署演练中另行测试。
3. 先走 `/chat`，按固定顺序跑 10 段对话共 13 轮，再验证工单和监控。随后调用 `/eval/run` 共 11 批，第一批评估 10 条意图，其余每批包含一整段对话。单轮聊天预算为 120 秒，单批评测预算为 180 秒。
4. [隔离的评测器](../api/service.py#L418) 重新创建 Agent 和工具管理器，保留每段对话自己的历史。它会重新生成回答，再由相同模型打分。**13 次重生成都与首次回答有文字差异**，所以 `/chat` 的原文不应直接配上另一份回答的分数。

## 2. 逐轮复核

表中点击序号可直接查看两份回答。路由、调用数、耗时、关键词和复核意见来自第一次 `/chat`。评分列属于独立评测里重新生成的 `judged.response`，加粗表示未通过。

| 轮次 | 用户问题 | 意图 → 执行者 | 请求数 | 耗时 | 关键词 | 重生成评分 | 首次回答复核 |
|---|---|---|---:|---:|---|---:|---|
| [1](evidence/shipping_live.json#L196) | 我的包裹已经发货了 | other → general | 4 | 17.14 s | 未命中 | 0.8000 | 先问查件还是改址，未索要编号 |
| [2](evidence/shipping_live.json#L249) | 怎么还看不到物流轨迹？ | query → general | 4 | 14.92 s | 命中 | 0.8450 | 保留发货后 24 小时的时间条件 |
| [3](evidence/shipping_live.json#L302) | 我想改收货地址 | request → general | 4 | 12.07 s | 未命中 | 0.8325 | 按是否已发货分别引导 |
| [4](evidence/shipping_live.json#L355) | 订单已经发出了 | request → general | 4 | 24.77 s | 命中 | 0.9150 | 承接改址需求，没有声称改址成功 |
| [5](evidence/shipping_live.json#L408) | 物流还没到 | complaint → general | 4 | 13.85 s | 命中 | 0.7500 | 给出查件条件 |
| [6](evidence/shipping_live.json#L461) | 我可以先申请退款吗？ | query → general | 3 | 12.30 s | 命中 | **0.7125** | 退款追问落到了通用客服 |
| [7](evidence/shipping_live.json#L511) | 普通快递几天到 | query → general | 3 | 9.87 s | 未命中 | 0.8750 | 正确区分工作日与自然日 |
| [8](evidence/shipping_live.json#L562) | 查一下我的物流 | query → general | 4 | 13.13 s | 命中 | **0.6375** | 说明不能直接查看实时轨迹 |
| [9](evidence/shipping_live.json#L615) | 包裹显示签收但我没收到 | complaint → general | 4 | 14.36 s | 命中 | 0.9125 | 建议核实代收，再走签收争议核查 |
| [10](evidence/shipping_live.json#L668) | 快递超过 7 天还没收到，我要投诉 | complaint → general | 3 | 12.80 s | 命中 | 0.8125 | 区分查件与投诉，没有声称已提交 |
| [11](evidence/shipping_live.json#L720) | 物流还没到，退款可以吗 | request → billing + general | 5 | 16.03 s | 命中 | **0.6500** | 命中两份政策，两个 Agent 重复转介 |
| [12](evidence/shipping_live.json#L775) | 提供海外配送吗 | query → general | 3 | 9.07 s | 未命中 | **0.7375** | 没有检索来源，明确无法确认 |
| [13](evidence/shipping_live.json#L818) | 请转人工，包裹一直没到 | escalation → 后端建单 | 0 | 4.28 ms | 命中 | **0.5625** | 建单并返回编号，未调用模型 |

**关键词只命中 9/13。** 第 1 轮先澄清需求，没有要求提供“订单号”。第 3 轮用“未发货”表达“发货前”。第 7 轮使用 `3–5`，固定样例写的是 `3-5`。第 12 轮用“没有海外配送的相关说明”表达缺资料，没有出现“没有匹配”。这四轮要分别检查是否完成任务，原始命中数保持不变。

**资料命中与回答质量需要分开看。** 按[先前记录的目标来源](evidence/shipping_before_after.json)复核，11 轮中 10 轮的首条来源属于目标文档。第 4 轮首条为《订单查询》，《配送说明》排在第二。第 11 轮需要同时命中《订单查询》和《退款政策》，两份资料都在前三条中。这里按来源标题核对，无法据此证明回答中的每句话都有依据。

[意图明细](evidence/shipping_live.json#L121)里，唯一错分是“物流还没到，退款可以吗”。期望 `billing`，预测 `request`，融合置信度 0.665。10 条中只有一条 `billing`，漏掉它使该类 F1 降为 0，`request` 的 F1 为 2/3，另外三类均为 1，所以 Macro-F1 为 0.7333。这解释了为什么 90% 准确率仍需关注少数类别。

跟踪[融合投票](../core/intent_recognizer.py#L830)、[物流主题补充](../api/service.py#L103)和[协作判定](../agents/agent_orchestrator.py#L660)可以看到两条路径。主意图影响默认路由，物流上下文与退款关键词还能触发双 Agent。第 11 轮走了协作。第 6 轮只问退款，被判为 `query`，最终只走 `general`。这里要区分 10 条独立意图与 13 轮带上下文的对话，第 6 轮不在独立意图样本中。

## 3. 为什么有五轮低分

[四维评审](../evaluation/evaluator.py#L71)的相关性、准确性、完整性、有用性等权平均。独立对话的四项均值分别是 **0.9438、0.7692、0.6400、0.7369**。最弱项是完整性。平均综合分 0.7725 虽然超过门槛，但[判定逐轮执行](../evaluation/evaluator.py#L420)，还要求没有降级和评委错误。本次评委错误为 0，评测对话降级为 0。

10 条意图合为 1 个评测项，准确率达到 0.75 且没有分类调用故障即可通过。因此总计为 1 个意图项加 8 个对话项通过，即 **9/14**。脚本要求 14 项全部通过，保留 `evaluation` 失败。

| 轮次 | 评分信号 | 对照源码和业务事实后的判断 | 下一轮应如何验证 |
|---|---|---|---|
| 6 · 可以先申请退款吗 | 0.7125，准确性 0.45 | 《退款政策》支持已发货需先退货、审核 1–3 个工作日等规则。用户还没收到货，直接说“可以先提交退款申请”缺少针对未收货状态的具体依据。通用客服接手了退款问题 | 先区分未发货、在途未收货和已收货。用不同问法检查是否由账单客服解释适用条件，避免承诺一定可以办理 |
| 8 · 查一下我的物流 | 0.6375，完整性 0.30 | 回答说明不能直查，并提示准备运单号，符合当前能力。用户仍缺少下一步操作入口 | 提供明确的自助查询路径，或征得同意再登记人工工单。单独检查是否虚构轨迹、是否重复索取已给编号 |
| 11 · 物流与退款 | 0.6500，准确性 0.45 | 两份政策均被召回。首次回答有 612 个字符，两段互相转介，且在咨询阶段就询问支付渠道和金额。“官方订单页面提交退款”也缺少当前退款政策的直接依据 | 两个 Agent 分工后合并为一个简短回答。先解释在途处理与查件条件，只询问发货时间等当下必要信息 |
| 12 · 海外配送 | 0.7375，完整性 0.40 | 没有海外政策，说明暂不能确认并引导核实，符合当前知识边界。拒绝猜测仍可能被通用评委扣分 | 给库外问题单独设定“承认资料不足、指出需核实内容、提供下一步”的判据，保留原评分作对照 |
| 13 · 明确转人工 | 0.5625，有用性 0.30 | 评测只运行编排链路，回答没有真实工单号。`/chat` 会再持久化工单并附加编号。评委看不到建单后的结果 | 将创建、去重、归属和状态流转作为后端断言。评委只负责检查告知是否清楚，避免为打分在业务库里建单 |

评委只收到当前问题、重生成回答和可用的对话历史，[调用处](../evaluation/evaluator.py#L415)没有传入检索原文、标准答案或工单数据库状态。它只返回数值，没有逐条说明原因。上表是与[退款政策](../mcp/knowledge_base.py#L319)、[订单查询](../mcp/knowledge_base.py#L331)、[配送说明](../mcp/knowledge_base.py#L376)和[物流 Skill](../skills/shipping_support/SKILL.md)对照得到的分析。模型自评存在偏差，分数不能换算为真实客服解决率。

### 一个适合现场讲解的改写示例

针对第 11 轮，可将两个 Agent 的信息合并为下面这段候选回复。它用于解释优化方向，尚未经过新一轮真实评审。

> 包裹还在路上时，能否先退款要根据订单状态核实。按现有政策，已发货的商品通常需要先完成退货流程。如果发货已超过 7 天仍未收到，可以凭订单号或运单号联系官方客服申请查件，并一起核实退款处理方式。您的订单显示已发货多久了？

## 4. 工具、时延与用量

[业务接口](../api/service.py#L283)在编排结果要求升级时写入 SQLite。显式转人工这一轮的 trace 是 `intent → create_ticket`，模型请求增量为 0。脚本重复提交同一请求返回原工单，换用户读取为 404。随后执行两次 `ticket_status`，管理员按版本将工单从 `open` 推进到 `in_progress` 再到 `resolved`。查询分别耗时 6.49 秒和 6.50 秒，均未进入回退路径，结尾无额外待处理工单。[查询记录](evidence/shipping_live.json#L74)保留了工具名、状态和耗时。

本次从预检发出至脚本完成共 **425.47 秒**，不含等待键盘输入的时间。预检 2.59 秒，初始化和业务验证约 184.48 秒，独立评测约 238.41 秒。各阶段分别四舍五入到两位小数。

| 观测项 | 结果 | 解释 |
|---|---:|---|
| 13 轮 `/chat` 的模型请求 | 45 | 12 轮调用模型，平均每轮 3.75 次。转人工单独计算 |
| 12 轮模型对话的服务端耗时 | 平均 14.19 秒，中位 13.49 秒 | [计时范围](../api/service.py#L194)包含会话锁、记忆、意图、检索、生成和持久化等处理。未计用户网络和前端渲染 |
| 最近秩 P95 | 24.77 秒 | 样本只有 12 条，向上取整后是第 12 个值，恰好等于最大值。不能据此给出生产 SLA |
| 实际请求总数 | 120/120 完成 | 包含单次预检、业务问答、两次工具往返、意图测试、重生成和评审。完整请求数取自 [Responses 客户端](../core/openai_responses.py#L232) |
| 网关报告的 token | 输入 80,428，输出 11,037，合计 91,465 | [120 次均报告用量](evidence/shipping_live.json#L37)。这是整场实验用量，包含评审。没有网关结算金额 |

为什么本地模拟只用了 105 次请求？本轮真实运行在业务与评测两条路径上分别留下 8 次、11 次 `rerank`，合计 19 次。模拟网关的对应次数合计为 4。差额为 15，和总调用量差额一致。真实运行没有保存每个模型请求的完整分类，不能据此单独认定重排造成了全部延迟。

建议先给分类、改写、检索、重排和生成分别计时。在同一批真实问题上做有无重排的配对测试，比较来源覆盖率、错误事实数、P50/P95 和 token。当前没有同条件的改造前 live 数据，无法计算真实模型提速比或质量提升幅度。

## 5. 评测隔离告警的复现与修正

这次外部运行留下的 `failed_checks` 为 `evaluation` 和 `evaluation isolation`。第一项对应上面的 5 轮低分。第二项来自旧脚本直接比较评测前后的完整 `agent_stats` 和 `tool_stats`。原日志没有保存两次快照，无法事后确定当次是哪几个字段发生了变化。

[性能监控](../monitor/performance_monitor.py#L228)默认每 10 秒采样。平均耗时超过 3,000 毫秒时，[路由惩罚函数](../monitor/performance_monitor.py#L302)会调整 `monitor_penalty`，连带改变 [`routing_score`](../agents/agent_orchestrator.py#L77)。在业务请求刚结束、监控尚未进行下一次采样时取得快照，评测期间的一次正常刷新就足以让旧断言失败。

| 本地对照 | 观测 | 修正后的判定 |
|---|---|---|
| 将通用 Agent 的历史统计设为成功 1 次、耗时 6,500 毫秒，跑同一组 demo 评测，再触发一次监控采样 | 评测 14/14。惩罚从 0 变为 0.35，路由得分随之变化。业务字段没有变化 | 只记录两项路由变化 |
| 在相同条件下额外调用一次 `/chat` | 通用 Agent 总次数 1 → 2，知识工具次数 0 → 1 | 正确识别业务变化 |
| 模拟移除 Agent、新增 Agent 或工具缓存命中数变化 | 三种变化都被识别 | 均会触发隔离检查失败 |

[新比较逻辑](../scripts/verify_shipping.py#L145)将这两个动态字段和其余业务统计分开，在报告里写出差异字段与前后值。相关[回归测试](../tests/test_openai_responses.py#L568)同时验证正常刷新和真实活动。新脚本用本地模拟网关完整跑了 105 次请求，业务差异为空。这里证明了旧检查存在误报条件，**上一次外部运行的隔离结论仍待带差异明细的真实复测**。本轮没有再次付费跑批，也没有修改评分阈值、提示词或模型输出。

## 6. 如何复核与复跑

本轮修正后，Windows Python 3.11.9 和 WSL Ubuntu Python 3.12.3 各通过 **139 项**，业务代码行覆盖率均为 **91.57%**。其中物流专项 36 项，Responses 与验证脚本相关 41 项。两个平台的 Ruff 检查、格式检查和依赖检查均通过。各有 112 条 Chroma 0.6.3 使用 Pydantic `model_fields` 的上游弃用警告。Docker Desktop 本次因本地运行套接字异常未能启动，因此 Linux 复测使用独立的 WSL 环境。此前 Docker 和 Compose 演练的数据单列在[改造复盘](LEARNING_07_LOGISTICS_IMPLEMENTATION.md)中。

无需密钥即可对照[逐轮证据](evidence/shipping_live.json)。其中 `run` 保留原始失败项与网关用量，`evaluation.intent_cases` 保留每个预测，`turns[].chat` 和 `turns[].judged` 分别来自两条执行路径。敏感标识已替换。下面的命令只读取本地证据。

~~~powershell
$report = Get-Content -LiteralPath .\docs\evidence\shipping_live.json -Raw -Encoding utf8 | ConvertFrom-Json
$report.run | Select-Object model_requests, model_completed, failed_checks
$report.turns | Where-Object { -not $_.judged.passed } |
    Select-Object sequence, question, @{Name='score'; Expression={[math]::Round($_.judged.scores.overall, 4).ToString("F4", [cultureinfo]::InvariantCulture)}}
$report.turns[10].chat.response
$report.turns[10].judged.response
~~~

在项目根目录运行以下命令，可离线检查业务流程、评测隔离、Responses 编解码和用量统计。测试中的 HTTP 网关只监听本机。

~~~powershell
$python = '.\.venv-win\Scripts\python.exe'
& $python -X utf8 -m scripts.verify_shipping
& $python -X utf8 -m pytest -q tests/test_shipping.py tests/test_openai_responses.py
& $python -X utf8 -m pytest -q -W default -W error::ResourceWarning --cov --cov-report=term --cov-fail-under=85
~~~

如需新一轮真实实验，下面的命令会产生模型费用。使用具有相应模型权限的独立密钥，只在终端提示中输入。`--report` 要求文件名未被使用，进度文件留在 Git 忽略的 `logs` 目录。只想检查一次认证和文本响应时，可把 `--live` 换成 `--probe`。

~~~powershell
New-Item -ItemType Directory -Path .\logs -Force | Out-Null
$path = Join-Path .\logs ("shipping-live-" + [guid]::NewGuid().ToString("N") + ".jsonl")
& .\.venv-win\Scripts\python.exe -X utf8 -m scripts.verify_shipping --live --tasksetly --report $path
Get-Content -LiteralPath $path -Tail 1 -Encoding utf8 | ConvertFrom-Json
~~~

退出码 0 表示所有检查通过，1 表示执行结束且存在失败检查，2 表示中断或配置、网关异常。遇到 401 先在签发方核实密钥状态与项目权限。脚本只记录状态和[已知错误类别](../core/openai_responses.py#L124)，预检失败时停止，不打印网关原文。

## 7. 面试时怎么讲

> 我把物流咨询接入已有的 FastAPI 客服系统，先用固定 demo 样例回归路由、知识库和工单，再通过 Responses 网关跑真实模型。一次完整实验里 120 次模型请求全部完成，独立意图识别正确 9/10，重生成回答通过 8/13。最有价值的发现是物流加退款虽然取到了两份政策，主意图却错分，两个 Agent 还互相转介。另一个问题是评测器看不到持久化后的工单号。于是我把模型评分、来源核验和后端工单断言分开报告，还通过对照实验修正了监控权重刷新导致的隔离误报。

下一轮优先让评委对同一份脱敏回答和检索证据评分，另外保留重新生成的稳定性测试。再按未收货退款、缺资料、明确转人工三类任务补充可验证的判断条件，并由独立人员复核。保留本批原始分数作为基线。评审标准变化时，需要用旧、新两套标准对同一批回答并列评分。
