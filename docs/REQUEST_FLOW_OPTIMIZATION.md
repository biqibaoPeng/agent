# 一条请求怎样走完 EchoMind，以及每一步为什么要改

最新的长文检索已加入双指令召回与可选的 Live 列表重排，可沿着[第七轮的代码执行步骤](INTENT_RAG_V7.md#从请求入口到回答的执行顺序)补读。

以下内容按 `a4a6c65` 的代码阅读，2026 年 12 月 28 日整理。适合打开 IDE，沿着 `POST /chat` 设置断点。先看一次请求改变了哪些字段，再看哪个实验能证明这一改动有用。

**先记住三个判断。** 识别了用户的目的，仍需决定允许执行什么。找到了相关文档，仍需验证能否据此回答。回复说操作成功，还要能从数据库读到结果。这个项目最值得讲的改进，恰好发生在这三处。

## 一页看懂执行顺序

这里按运行过程分成十二段。[原来的九项优化实验](OPTIMIZATION_SUMMARY.md)按研究问题分组。一次实验可能覆盖多段代码，例如物流贯穿意图、Skill、检索、协作、工具和工单。下表按执行位置找入口，不能把十二行当成十二组独立增益。

| 顺序 | 去哪里下断点 | 这一段回答什么问题 | 主要验证方式 |
| --- | --- | --- | --- |
| [01 启动](#step-01) | [Runtime.open](../api/service.py#L336) | 依赖怎么初始化，演示和真实模式怎么隔离 | 配置与接口契约测试 |
| [02 接口](#step-02) | [chat](../api/main.py#L151) → [ChatService.answer](../api/service.py#L194) | 谁在请求，能等多久，同一会话能否并发写 | ASGI 请求、权限、超时测试 |
| [03 记忆读取](#step-03) | [ChatService._turn](../api/service.py#L244) → [get_context](../memory/conversation_memory.py#L518) | 读哪些历史，哪些可以发给模型 | 真实模型的记忆、隐私对照 |
| [04 意图](#step-04) | [Pipeline.run](../api/service.py#L63) → [recognize](../core/intent_recognizer.py#L331) | 这句话要查询、操作、投诉还是转人工 | 同题分类、混淆统计、失败保留 |
| [05 物流](#step-05) | [shipping_guide](../core/shipping.py#L186) | “还没到”要补什么检索词，能承诺什么 | 追问、复合问题、误承诺专项测试 |
| [06 工具](#step-06) | [search_with_rewrite](../mcp/tool_manager.py#L368) | 有必要请模型改写、重排吗，工具能不能调 | 相同问法对照调用量、耗时和质量 |
| [07 检索](#step-07) | [candidate_sets](../mcp/knowledge_base.py#L223) | 哪些文档能入围，谁排第一 | 标注文档逐题核对，拆解候选损失 |
| [08 编排](#step-08) | [AgentOrchestrator.run](../agents/agent_orchestrator.py#L468) | 哪些 Agent 作答，引用合不合法，失败如何处理 | 证据不足题、并行失败、截止时间实验 |
| [09 状态](#step-09) | [TicketStore.register](../tools/tickets.py#L75) | 有没有真正建单，重复提交怎么办 | 读回工单、权限、状态与动作轨迹 |
| [10 记忆写回](#step-10) | [MemoryManager.add_turn](../memory/conversation_memory.py#L239) | 两条消息怎么保存，什么时候归档 | 交错写入、真实 Redis、摘要成本 |
| [11 监控](#step-11) | [observe](../monitor/performance_monitor.py#L186) | 系统如何知道答慢了、降级了、依赖挂了 | 指标、故障注入、恢复测试 |
| [12 验收](#step-12) | [check_support_journey](../scripts/check_support_journey.py#L71) | 怎么证明整条链路真的跑通了 | 真实模型连续会话、归档复算、自动化回归 |

~~~text
启动时    create_app → lifespan → Runtime.open → 组装共享依赖
收到请求  POST /chat → 身份校验 → 限时与会话锁 → _turn
                                  ├─ 明确转人工、紧急、查单 → 优先路径
                                  └─ 普通请求 → 取上下文 → 视情况确认单项偏好
进入流程  Pipeline.run → 识别意图 → 按需补物流语境、查知识库
           → AgentOrchestrator.run → 单人回答 / 并行回答 / 回忆 / 查单 / 建议升级
提交结果  Pipeline 复核升级条件 → _turn 按需登记工单 → 写入一轮记忆
           → 组装响应 → finally 记录监控 → HTTP 返回
独立验收  自动化测试、同题前后对照、连续会话、检查真实存储
~~~

图中有分支。优先请求通常仍会进入 `Pipeline.run`，可以省去历史读取、知识检索和生成。符合条件的单项偏好可以直接确认并写回。评测在正常请求之外运行，没有每次都调裁判模型。

### 跟一条真实路径走

用户问 **“物流还没到，退款可以吗”**。在当前代码的六轮本地演示中，第三轮实际读到下面这些值。

~~~text
intent = billing
agents = [billing, general]
trace = [intent, shipping_guidance, knowledge_search]
sources = [订单查询, 退款政策]
degraded = false
~~~

1. `_turn` 先把这轮请求装进 `Request`。`Pipeline` 写入一个主意图 `billing`，物流信息仍可附加到 `req.shipping`。
2. `shipping_guide` 提供检索线索，工具返回候选文档。`_collaboration_targets` 同时找到退款和物流两类任务，两个 Agent 并行工作。
3. `billing` 处理退款政策，`general` 给出物流处理建议。此轮没有建单，也没有发起退款。`trace` 只记录实现里显式追加的节点，Agent 名单另看 `agents`。
4. [真实模型连续会话第八轮](evidence/lightmem/journey.json)问了同一句话，另经过 `rerank`，来源有订单查询、退款政策和配送说明，并触发一次摘要。这里的历史和运行模式都不同，不能据此计算重排的收益。

再连续两次发送 **“请转人工，包裹一直没到”**。两次都有 `create_ticket`，返回的 `ticket_id` 相同，随后直接查到 `open`。**追踪说明进入过登记逻辑，工单号和数据库状态才能说明登记了几张。** 文末提供可直接运行的演示。

容易混淆的字段可以在 [返回值组装处](../api/service.py#L310) 对照。

| 字段 | 实际含义 |
| --- | --- |
| `request_id`、`conv_id`、`ticket_id` | 一次 HTTP 请求、一段多轮对话、一张持久化工单。同一对话重复登记可以产生不同请求 ID 并复用同一个工单 ID |
| `intent`、`agent_type`、`agents` | 当前主意图、结果的主执行类型、实际成功返回的 Agent 列表。直接查单时列表可为空 |
| `sources`、`knowledge_used` | [visible_sources](../agents/agent_orchestrator.py#L123) 在启用核验时取引用文档，其他分支取知识候选。`knowledge_used` 只反映可展示列表是否非空 |
| `trace`、`degraded` | 执行过哪些关键步骤，是否有环节降级。HTTP 200 仍要看这两个字段 |

### 如何读证据

- **本轮实跑**包括当前代码的接口演示、自动化检查，以及基于已缓存公开索引的检索诊断。没有向真实模型发出新请求。
- **Live 存档**来自项目在不同改造阶段留下的真实接口结果。离线复算能核对记录与指标，无法证明换一个模型或今天重跑仍能得到相同数字。
- **公开评测**用来检验跨数据分布的效果。**业务定向题**验证具体需求。**故障注入**故意构造超时或并发。三者回答的问题不同。
- 数值有方向。请求数、无关输入、丢写数量通常越低越好。正确率、命中率和完整任务通过数通常越高越好。没有旧版对照的模块只报已经验证的行为。

<a id="step-01"></a>

## 01　启动、模式隔离与模型适配

**出发点。** 让面试演示无需密钥也能跑通，切到真实接口时复用相同业务流程。模型供应商的消息格式、流式返回和工具协议有差异。如果每个 Agent 都自己解析，异常处理和用量统计很容易不一致。

**做法。** [create_app 与 lifespan](../api/main.py#L67) 在应用启动时执行一次 [Runtime.open](../api/service.py#L336)。`AsyncExitStack` 随初始化登记清理动作，关闭时逆序释放资源。进程内复用模型客户端、Skill 管理器、知识库、记忆、SQLite 工单、工具管理器、编排器和监控。默认运行数据按模式分目录。请求里创建的 `Request` 只保存本轮状态。

[Settings](../core/settings.py#L39) 确定应用默认选项。demo 使用本地检索和确定性回答，Live 校验模型与身份等配置。[OpenAI Responses 适配器](../core/openai_responses.py#L193) 把内部的 `messages.create` 转成 Responses 请求，再把文本、工具调用和用量还原为统一对象。它会校验完整响应，用于聊天的模型工具仅允许 `ticket_status`。服务端可以自行执行的检索和工单写入没有交给模型任意调用。

**结果与验证。** 同一路由可以用模拟供应商覆盖错误响应、取消、缺少完成标记、工具调用编号不匹配和客户端关闭。对应 [Responses 测试](../tests/test_openai_responses.py#L195) 与 [供应商测试](../tests/test_provider.py)。真实网关能走通的依据来自后文的 14 轮 Live 记录。没有做启动前后耗时对照，不能给它虚构一个加速比例。

<a id="step-02"></a>

## 02　API、身份、会话并发和请求时限

**出发点。** 用户可以传入会话 ID，但不能因此获得别人的历史或工单。同一用户连续追问时，后一轮不应在前一轮尚未保存时读取半份历史。等待锁、改写和备用生成也会占用用户的等待时间。

**做法。** [中间件](../api/main.py#L91) 生成请求 ID 并处理已声明的过大请求体。[ChatRequest](../api/schemas.py#L22) 校验文本。[user](../api/main.py#L50) 按服务端配置确定身份，[chat](../api/main.py#L151) 对不一致的用户标识返回 403。未启用用户映射时，匿名访问按 `guest:<conv_id>` 分组。生产权限依赖正确配置的身份映射，不能把演示里的会话号当登录凭证。

[ChatService.answer](../api/service.py#L194) 先设超时，再按 `(user_id, conv_id)` 哈希选择 128 把异步锁之一。该锁只协调同一进程，哈希碰撞可能让无关会话排队。跨进程写冲突靠第 10 节的 Redis 提交检查处理。

| 默认时间点 | 代码实际约束 | 为什么设在这里 |
| --- | --- | --- |
| 进入 `answer` 时 | 总时限默认 45 秒，等待锁也计入 | 每次重试不能重新领 45 秒 |
| 从开始约 30 秒 | 开启自适应检索时，可选步骤使用提前截止时间 | 给必要回答和持久化留时间 |
| 从开始约 40 秒 | [摘要预算](../memory/summary_budget.py#L18) 默认预留最后 5 秒 | 摘要过慢时还可以保存替代内容 |
| 总时限耗尽 | 必要步骤仍未完成可返回 504 | 避免把没有交付的结果记成成功 |

**结果与验证。** [API 用例](../tests/test_api_models.py) 检查空输入、主机、请求体、身份和返回字段。[检索截止时间测试](../tests/test_retrieval_deadline.py) 与 [备用回答测试](../tests/test_agent_retry_budget.py) 分别制造慢检索和慢备用回答。现场演示还能断言响应头 `X-Request-ID` 等于响应体 `request_id`。这些用例验证并发顺序和边界，尚未测出生产峰值 QPS。

<a id="step-03"></a>

## 03　读取多层记忆、限制上下文、核对个人事实

**出发点。** “那审核通过后呢？”需要前文，“退款要多久？”通常不需要上一轮的收货偏好。同一用户可能先说喜欢蓝色，再说改成浅杏色。仅凭语义相似度，过时的记录可能排在前面。

**做法。** [ChatService._turn](../api/service.py#L244) 先脱敏，再用 [priority_intent](../core/intent_recognizer.py#L315) 识别可跳过历史的转人工、紧急或工单请求。普通问题才执行 [get_context](../memory/conversation_memory.py#L518)，并行读取近期对话与摘要、相关历史片段和可选画像。这里区分“系统查到了”和“模型看到了”两个范围。

- [Live 上下文裁剪](../api/service.py#L224) 从近期消息里识别追问，只延续相关用户主题。长句提取必要词，跨话题只允许保存好的有限表达偏好。[裁剪规则](../core/privacy.py#L82) 也处理物流追问。demo 保留自己的演示上下文逻辑。
- [时间重选](../memory/episode_ranking.py#L88) 在相关记录中利用字段、日期和更新关系。明确日期的问题要保留历史值，不能一律取最新。
- 已登录、使用时间检索和证据核验的 Live 用户才可能进入个人回忆。[记录整理](../core/personal_recall.py#L97) 和 [答案核验](../core/personal_recall.py#L136) 要求能指回原文。意图、紧急程度、订单号、故障状态等仍会阻止这条路径。符合条件的单项偏好声明可直接确认“收到。”并写入，问句和实际变更仍走正常判断。

**结果与验证。**

| 实验 | 记录里的变化 | 可以得出什么 |
| --- | --- | --- |
| [隐私对照](PRIVACY_EVALUATION.md) | 24 题事实与来源两组都全对，无关标记进入模型请求的累计次数 96 → 0，另 6 道追问全过 | 减少无关信息外发。两组用户回复中标记均为 0 |
| [业务记忆题](MEMORY_EVALUATION.md) | 更新与日期类完整通过 0/18 → 17/18 | 更能选中并答出有效版本，仍有意图拦截 |
| LongMemEval | 前三条取齐证据均为 306/419 | 这组无法证明提升 |
| MemoryAgentBench | 单跳首条包含答案字符串 175 → 345/400，多跳前三条 20 → 30/400 | 单跳排序改善。多跳仍有 370 题连答案字符串都没取到 |

**把一次失败定位到代码。** 运行 `python -m scripts.verify_memory --case m07`。用户问过去选择的提醒渠道，正确值已在候选中。此轮被识别为 `account`，在 [Pipeline 的回忆条件](../api/service.py#L82) 被排除，随后查政策并因证据不足拒答。继续扩大记忆库不能直接解决它。应分别测试“以前怎么设的”和“现在帮我改”，尤其要核对后者是否发生了未授权操作。

<a id="step-04"></a>

## 04　意图识别与动作边界

**出发点。** 用户说“那还需要几天呢？”可能在追问退款，也可能在问配送。要让模型看到相关的分类示例，还要避免一个不可靠的标签直接触发工单。

**做法。** [recognize](../core/intent_recognizer.py#L331) 处理优先规则、短追问、历史和缓存。[示例选择](../core/intent_examples.py#L77) 从本地带标签的问法中选出近邻，[分类分支](../core/intent_recognizer.py#L438) 把示例交给模型，并把最相近示例的类别、分数和歧义交给 [投票仲裁](../core/intent_recognizer.py#L830)。这里的 Retrieval 检索的是**如何分类的示例**。第 07 节的 RAG 检索的是**回答问题的业务文档**。

实际检索是一个轻量的 [ExampleIndex](../core/intent_examples.py#L48)。按词构建倒排表，用逆文档频率降低常见词的影响，再对归一化向量做点积。默认[取至多 20 条近邻](../core/intent_recognizer.py#L559)，按分数门槛筛选，每类至多 4 条、合计至多 10 条加入提示，避免一个大类占满上下文。仲裁会优先处理失败、强近邻或高置信规则等情况，剩下的分支才按模型、示例、规则 0.7 / 0.2 / 0.1 加权。

应用默认选 `retrieval`。`dynamic` 对歧义示例额外生成细化标签。识别器还会[约束仅由模型给出的升级标签](../core/intent_recognizer.py#L388)。主意图、紧急程度、置信度和实体最终写到 `req` 上，下游据此决定是否查库、分派谁与能否升级。

**结果。** [历史 Live 同题预测](INTENT_LIVE_BENCHMARK.md) 固定在 `8580312` 的识别器。比较换默认值，要与上一个默认 `adaptive` 对照。

| 策略 | 1,022 题答对 | 准确率 | 逻辑调用 | 决策 |
| --- | ---: | ---: | ---: | --- |
| adaptive | 845 | 82.68% | 1,007 | 上一个默认值 |
| retrieval | 848 | 82.97% | 1,007 | 保留。改对 5，改错 2，净增 3 题 |
| dynamic | 849 | 83.07% | 1,058 | 可选。多 51 次逻辑调用只多对 1 题 |

Retrieval 比前一版高 0.29 个百分点，逐题配对的双侧精确检验 `p = 0.453125`。当前证据不支持“准确率稳定大涨”。从更早的 static 算的 18.69 个百分点同时包含双语说明、示例和仲裁变化。逻辑调用也不等于真实付费次数，四种策略同题且入参完全相同才复用。去重后的 2,114 次实际请求中 39 次未完成，最终预测保留了失败回退。

**为什么总分看起来一般。** 本轮从五份脱敏记录重新统计每个真值类别，Macro-F1 先算每类 F1 再等权平均，能看见少数类表现。外部数据使用项目的标签映射。

| 数据集 | Retrieval 正确数 | 错误数 | Macro-F1 | 最值得关注的地方 |
| --- | ---: | ---: | ---: | --- |
| [中文客服](evidence/intent_live/support_zh.json) | 97/100 | 3 | 96.98% | 每类 10 题，追问仍会分错 |
| [物流](evidence/intent_live/shipping.json) | 10/10 | 0 | 100% | 只有十个分类样本 |
| [FineEC](evidence/intent_live/fineec.json) | 182/200 | 18 | 92.31% | 五类映射任务 |
| [CureKart](evidence/intent_live/curekart.json) | 370/459 | 89 | 56.09% | 全猜最多的 query 就有 344/459，转人工仅 1/14 |
| [SofMattress](evidence/intent_live/sofmattress.json) | 189/253 | 64 | 62.91% | 账单类仅 16/37，投诉仅 5/15 |

两组英文外部数据贡献 **153/174 个错误**。把咨询当操作 37 次，反向 28 次，账单被当成普通咨询 26 次，三种合计 91/174。CureKart 的 14 个转人工真值中，有 4 个模型原始预测为升级而最终变成 `other`。业务上要区分“用户可能希望得到人工帮助”和“系统现在有理由登记工单”。只放宽规则会改变误建单风险。

**用一对题理解仲裁。** 在存档中，“我想改一下收货地址”从 `account` 改对为 `request`，而“那还需要几天呢？”的模型原始分类为 `query`，融合后却变成错误的 `request`。因此定位错误时要同时保存 `model_labels` 与 `predictions`。

**验证。** `python -m scripts.verify_live_intent` 核对逐题预测。一起读 [识别测试](../tests/test_intent_recognizer.py) 和 [Live 归档测试](../tests/test_live_intent_benchmark.py)。继续优化时，应固定独立测试题，同时跟踪少数类召回、误建单、漏转和最终任务完成，尤其检查“不要转人工”的反例。

<a id="step-05"></a>

## 05　物流 Skill 与业务语境

**出发点。** 最初“物流还没到，退款可以吗”能找到两篇资料，却只分给账单 Agent。“已经发货了呢？”单看本轮也分不清用户是查时效还是接着问改地址。更大的风险是没有调用真实业务系统却承诺已经改好。

**做法。** 保留原有通用、账单、技术 Agent。物流相关逻辑分三处完成。

1. **检索前补充主题。** [shipping_guide](../core/shipping.py#L186) 识别查件、时效、改址、签收争议和短追问。[Pipeline](../api/service.py#L101) 把关键词追加到检索文本，例如“收货地址”。原始问题仍供分类、协作和回答使用。
2. **回答时限定职责。** [物流 Skill](../skills/shipping_support/SKILL.md) 写业务规则。[SkillManager.prompt_for](../core/skill_loader.py#L131) 按问题和 Agent 选择片段，限制总字符数。[构造提示](../agents/agent_orchestrator.py#L321) 时约束账单与物流的职责。[reload](../core/skill_loader.py#L122) 先加载候选，全部合法才替换，避免坏文件破坏当前规则。
3. **生成后拦截越权承诺。** [通用 Agent](../agents/agent_orchestrator.py#L365) 检查缺乏依据的改址成功声明。已发货只能建议联系人工核实。写在 Markdown 里的规则不会自动赋予真实订单操作权限。

**结果与验证。** [最小改造的固定 demo 对照](LEARNING_07_LOGISTICS_IMPLEMENTATION.md) 中，意图 7/10 → 10/10，对话关键词命中 6/13 → 13/13。[首次 Live](SHIPPING_LIVE_VALIDATION.md) 中，11 个需要知识的回合都取得预期来源，独立生成的评审回答仅 8/13 过线。后续 [Live 复测](PRIVACY_EVALUATION.md#物流专项的三处关键词差异) 独立评审达到 13/13，原始聊天仍有三处关键词差异。这几组评审的输入和运行版本不同，不能当成相同回答的净提升。

检查 [物流测试](../tests/test_shipping.py) 和 [Skill 测试](../tests/test_skill_and_knowledge.py)，尤其看“已发货改址”“只有单号的追问”“既问退款又问物流”。核对是否选对执行者、是否检索对主题、是否错误宣称操作成功。真正的订单状态对照放在第 09 节。

<a id="step-06"></a>

## 06　工具管理与自适应检索路由

**出发点。** “退款多久审核”往往原句就能命中政策。如果每题都请模型改写再重排，会多出网关往返。另一方面，不能为了提高缓存命中率把带身份的查询结果共用。

### 先决定能不能调

[knowledge_tool](../api/service.py#L29) 注册参数约束，`top_k` 允许 1 至 20，工具超时 5 秒，可缓存 300 秒。[MCPToolManager.call](../mcp/tool_manager.py#L210) 先校验服务端提供的角色，再检查参数。限制角色的工具关闭共享缓存和通用重排。普通无上下文查询使用版本号和参数作为缓存键的一部分，相同键排队，返回时深拷贝。旧版本执行完也不能把旧数据写回新版本缓存。[熔断器](../mcp/tool_manager.py#L73) 失败累计后暂时阻止继续调用，半开时只允许一次探测。

[并发测试](../tests/test_tool_manager.py#L64) 同时发出 10 个相同请求，取消 1 个等待者，剩下 9 个完成，底层处理器只执行 1 次，8 次命中缓存。改一个返回值不会改坏其他结果。[角色测试](../tests/test_tool_roles.py) 验证拒绝访问时不能绕到缓存或降级处理器。本项目的 `MCPToolManager` 是进程内工具注册与执行层，面试时别把它说成已部署独立 MCP 协议服务。详见 [MCP 边界](MCP.md)。

### 再决定值不值得多调模型

[自动启用条件](../core/settings.py#L49) 要求相应的 Live 模式、OpenAI、Retrieval、置信度融合和证据核验。默认自动路径还要求知识库经过校准。[can_probe_retrieval](../agents/agent_orchestrator.py#L631) 检查首轮、置信度、风险、历史、订单号、物流、协作和依赖状态。符合条件才尝试原句检索。

[search_with_rewrite](../mcp/tool_manager.py#L368) 里，当前业务要给 Agent 三条，先取至少五条候选。[prefer_original](../core/retrieval_routing.py#L56) 检查词语、标题、业务概念、操作支持和前两名分差。举例说，前两名为 1.00 和 0.60，其他检查通过时支持分为 0.70，达到直取条件。第二名变成 0.85 就太接近了，改走完整路径。分数只是路由依据。

- 直取成功，记录 `retrieval_direct`，省掉改写和可能的模型重排。必要的最终回答仍要生成。
- 置信不足，保留已有结果，补查改写后的问题，并发检索、合并去重、按需重排。可选步骤超时尽量保留已有候选，同时标出降级。
- 这一步决定“用哪条检索路径”。第 07 节决定“每次调用返回什么”。第 08 节决定“交给谁回答”。

**结果与验证。** [48 道 Live 同题对照](RAG_ROUTING.md) 按题交替执行完整路径和自适应路径，用户、知识库和缓存隔离。可答与依据不足各 24 题，同时看回答、来源、错误操作和调用量。下表来自[逐题记录](RAG_ROUTING_RELEASE.md)，超过 10 秒的数量由本轮直接复算。

| 指标 | 完整路径 | 自适应路径 | 解释 |
| --- | ---: | ---: | --- |
| 联合通过 | 48/48 | 48/48 | 这批题没观察到质量下降 |
| 模型请求 | 176 | 109 | 少 67 次，降 38.07% |
| 已报告总 token | 134,222 | 104,683 | 降 22.01%，按计价算费用还需要单价 |
| 中位耗时 p50 | 11.997 秒 | 6.630 秒 | 降 44.74% |
| 第 95 百分位 p95 | 15.272 秒 | 12.645 秒 | 大部分等待较长的请求也有改善 |
| 超过 10 秒 | 41/48 | 12/48 | 更直观的用户等待指标 |
| 最慢一次 | 24.970 秒 | 40.924 秒 | 仍可能被最终生成拖慢 |

另 24 道复测两组全过，请求 85 → 58。主测 39 题变快、9 题变慢。`delivery-04` 的最终生成单次就耗时 34.338 秒。限制改写的时间解决不了所有慢回答。只对默认六篇政策库做过这组校准，更换知识库需要重新评估。

**怎么复核。** 运行 `python -m scripts.verify_routing --enforce` 和 `python -m scripts.check_route_release`。读 [路由用例](../tests/test_retrieval_routing.py) 时，分别找一个应直取的首问，以及一个必须回到完整路径的追问。

<a id="step-07"></a>

## 07　RAG 知识库、混合召回和排序

**出发点。** 用户用词和文档标题经常不一样。关键词检索擅长明确业务词和编号，向量检索有机会找出语义接近的表达。两路分数的量纲不同，且“退款审核时间”和“退款申诉次数”都包含退款，相关文档也可能答不了问题。

**做法。** 在 [知识库](../mcp/knowledge_base.py#L188) 里按下列顺序看代码。

1. 文档切块并保存元数据，Chroma 负责向量侧，SQLite FTS5 负责关键词侧。[query_terms](../core/lexicon.py) 将问法补成检索词，区分用户要做的操作。
2. [candidate_sets](../mcp/knowledge_base.py#L223) 取两路结果。若库足够大，每路深度为 `max(10, 3 × k)`。当前聊天常用 `k = 5`，公开检索评测用 `k = 10`。无可用词时会直接返回空池。
3. [_join_candidates](../mcp/knowledge_base.py#L256) 合并两路，过滤不支持目标操作的文档。只由向量命中的候选还要有词面依据。
4. [confidence](../core/retrieval_fusion.py#L55) 先分别归一化，再看第一名领先第二名多少，结合关键词与向量 0.65 和 0.35 的基础权重。候选分数相同时有专门处理。[rank](../mcp/knowledge_base.py#L132) 为命中标题的文档加 0.15，同分按 ID 稳定排序。另保留按名次融合的 RRF 配置。

**怎样计分。** `Hit@1` 看第一篇是否相关。`Hit@10` 看前十里至少有一篇相关的题目占比。`Recall@10` 先对每题计算“找回的正确文档数 ÷ 该题全部正确文档数”，再取平均。例如需要三篇只找到一篇，命中算 1，召回只算 1/3。这里先取前十个块，再按文档 ID 去重。没有把业务接口返回的三条来源拿来计算公开集前十。

| [历史检索对照](RAG_HYBRID_OPTIMIZATION.md) | 首条命中 | 前十召回 | 怎样理解 |
| --- | ---: | ---: | --- |
| 中文 EcomRetrieval，MiniLM，1,000 题 | 27.7% → 29.6% | 58.1% → 58.2% | 首位净增 19 题，前十净增 1 题 |
| 英文 FiQA，MiniLM，648 题 | 24.2% → 22.5% | 28.8% → 36.7% | 前十覆盖更广，首位反而少 11 题 |

[同一候选上的对照代码](../evaluation/hybrid_benchmark.py#L54) 还保留了固定权重组。在中文 MiniLM 集上固定组首位正确 297 题，当前组 296 题。现有数据不能证明动态调权本身有稳定优势。内部模板题首条达到 100%，困难边界组首条 35/36，另有 12 道库外题中 6 道仍返回了候选。内置小库的成功率无法代替开放语料表现，误召回也还要看下一步是否拒答。

### 本轮新做的定位实验

问题是“找不到文档，还是找到了没排上去”。用已缓存 MiniLM 公开索引的临时副本，核对题目摘要、标注文档、索引大小和历史逐题结果。中文 1,000 题和英文 648 题的当前默认前十列表全部与存档一致。随后只增加每路候选的上限，从 30 调到 100，保持语料、问题、过滤、排名算法和最终返回数不变。没有调用生成模型，也没有修改项目参数。

| 数据集和每路深度 | 原始候选含正确文档 | 过滤后仍有 | 前十至少一篇 | 第一篇命中 | 平均 Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 中文 30 | 700 | 697 | 582 | 296 | 58.20% |
| 中文 100 | 806 | 802 | 581 | 302 | 58.10% |
| 英文 30 | 506 | 506 | 373 | 146 | 36.66% |
| 英文 100 | 573 | 571 | 359 | 155 | 35.46% |

**拆开中文 1,000 题。** 有 296 题排第一，286 题排在第 2 至 10 位，115 题虽然过了过滤却没进前十，3 题被过滤掉，300 题在合并前两路都没找到。把这五个数相加恰好是 1,000。假设只换一个完美的候选重排器，候选与过滤保持不动，首条命中也最多到 697/1,000。

**对下一步的影响。** 深度增大后，中文原始候选覆盖多了 106 题，最终前十少 1 题。英文多覆盖 67 题，前十却少 14 题。两边第一名分别多了 6 题和 9 题。加深候选会改变归一化范围和竞争文档，不能保证最终指标都升。另一项事后小实验把中文 ngram 和 MiniLM 各自前十直接合并，两份列表合计只覆盖 588 题，等权 RRF 重排后前十为 580 题。现阶段没有理由仅靠堆候选数上线。

### 只改变一个条件，基础权重该不该换

看到英文首条下降后，本轮又做了一次有针对性的检验。固定每题的候选、查询词、过滤、归一化、前两名分差、常数通道处理和标题加分，只去掉原来给关键词与向量的 0.65 和 0.35 偏好。即使基础权重各半，实际分数也仍受两路分差影响。

| 数据集 | 当前首位正确 | 等权后 | 改对 / 改错 | 当前 → 等权 Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| EcomRetrieval | 296/1,000 | 286/1,000 | 4 / 14 | 58.20% → 57.40% |
| FiQA | 146/648 | 197/648 | 58 / 7 | 36.66% → 39.08% |

同样的调整，英文金融集首位命中多了 51 题，中文电商集少了 10 题。观察默认深度下的正确文档覆盖更容易理解这个差异。中文关键词通道覆盖 688 题，向量通道覆盖 76 题。英文分别为 336 题与 478 题。两个通道可能同时找到同一题的文档，不能把两列直接相加。

**决策。** 保留现有客服默认值。后续按目标知识库在独立开发集校准，另用没有参与选择的题检验，同时看首位、前十、最终答案与耗时。这里的两组数据还同时改变了领域、语言和文本长度，不能归因给语言一个因素。实验是在阅读已有结果后做的诊断，不能当成独立新测试集。

**怎样现场核实。** 两组共 1,648 条等权排名逐题与原存档的 `margin_only` 相同，默认排名与 `proposed` 相同。原来两种代码路径的定义还有词表等差别，本轮只动基础权重后才对具体结果逐题核对。下面这段 PowerShell 直接从项目内存档计算首位变化，不依赖模型或新实验文件。

~~~powershell
@'
import json
from pathlib import Path

for name in ("ecom", "fiqa"):
    rows = json.loads(Path(f"docs/evidence/rag/{name}_minilm.json").read_bytes())["rows"]
    pairs = [(bool(r["proposed"]) and r["proposed"][0] in gold,
              bool(r["margin_only"]) and r["margin_only"][0] in gold)
             for _, gold, r in rows]
    print(name, len(rows), sum(a for a,b in pairs), sum(b for a,b in pairs),
          sum(b and not a for a,b in pairs), sum(a and not b for a,b in pairs))
'@ | python -X utf8 -
~~~

输出依次是题数、当前首位正确、等权对应的首位正确、改对数、改错数。

### 可选扩展，跨文档问题

“甲参与的电影的导演出生在哪里”需要沿实体关系找第二份证据。[RelatedSources.select](../mcp/related_sources.py#L164) 在单独的公开语料实验中补充相关文档。[2Wiki 结果](RELATED_RETRIEVAL.md) 的 800 道留出题中，前五块取齐全部支持文档 275 → 760 题。只按原文名称连接已经有 752 题。80 对 Live 阅读归一化精确匹配 19 → 54，token 增加 14.88%。默认客服库未启用这套跨文档连接，不能把这一成绩套用到客户的私人历史。

**验证。** `python -m evaluation.hybrid_benchmark --verify --dataset ecom fiqa --neural --directory docs/evidence/rag` 从 [MiniLM 中文](evidence/rag/ecom_minilm.json) 和 [英文](evidence/rag/fiqa_minilm.json) 排名复算历史指标。它不重建索引，也不重跑扩大候选实验。跨文档用 `python -m scripts.verify_sirerag --case 3538d5329c9d5309a2e6`。

<a id="step-08"></a>

## 08　Agent 编排、并行协作、引用核验和降级

**出发点。** 单一标签不能表达全部子问题。两位客服都答了一句也不一定解决了用户问题。更隐蔽的错误是回复说“资料不足”，界面却列出三份看似支持结论的依据。

**做法。** 在 [AgentOrchestrator.run](../agents/agent_orchestrator.py#L468) 依次观察四个分支。通常 `Pipeline` 已经设置 `req.intent`，编排器不再调用第二次分类。

1. 明确升级或紧急请求返回升级建议。查工单走专用只读分支。受限个人回忆清除知识候选，交给通用 Agent 按历史记录作答。
2. [_collaboration_targets](../agents/agent_orchestrator.py#L660) 结合主意图、业务词和物流标记补足参与者。例如“登录报错，还被重复扣款”需要技术和账单两个 Agent。过滤运单号、工单号后再做关键词匹配。
3. [run_parallel](../agents/agent_orchestrator.py#L575) 用 `asyncio.gather(..., return_exceptions=True)` 并行执行。保留成功回复，按角色分段拼接，失败标记降级。子任务不各自重试通用 Agent，全部失败时再统一尝试。当前没有额外模型负责改写合并结果，回答仍可能重复。
4. 普通单 Agent 请求按意图选服务者。[是否开启证据核验](../agents/agent_orchestrator.py#L522) 要看有无知识候选、绑定动作和物流建议等条件。多 Agent 分支提前返回，不能把每个 `sources` 条目都说成经过了引文核验。

### 一条引用要过哪些检查

例如，用户问“退款申请被驳回后，允许申诉几次？”检索到《退款政策》，里面只有审核时效。模型先判断证据是否充分，并输出结构化回答和引文。[服务端](../core/evidence.py#L50) 验证结构、文档索引、规范化后至少四个字符的原文片段、回答里的书名号标题是否来自被引文档。无依据或结构不合法时返回受控提示，移除错误来源。服务端能证明引用存在，语义上能否推出答案仍依赖模型和评测。

| [证据实验](RAG_EVIDENCE_SUFFICIENCY.md) | 旧版 | 核验版 |
| --- | ---: | ---: |
| 中文可答题同时满足事实与来源 | 24/24 | 24/24 |
| 无依据题文字明确表示无法确认 | 24/24 | 24/24 |
| 无依据题正确说明不足、无错误来源、无降级或建单 | 0/24 | 23/24 |
| 公开 AbstentionBench 子集，拒答判断与标签一致 | 79/100 | 88/100 |

同题复测中无依据联合通过 24/24。公开组把格式降级也计错时为 87/100。首轮按独立运行折算的已报告 token 增加 6.49%。这次主要改进的是**用户看到的依据是否可信**。仅检查“我不知道”这样的文字会完全漏掉旧版问题。

### 为什么备用模型也要有时限

[_execute](../agents/agent_orchestrator.py#L694) 在专业 Agent 失败后尝试通用 Agent。备用生成过慢会占满请求时间，下一步连写入本轮历史的机会都没有。现在备用尝试沿用可选步骤的截止时间，耗尽时记录 `fallback_budget_exhausted`。符合条件的自适应分支改为明确提示暂不可用，避免自动创建无根据的工单。

**验证。** 真实超时的出现不稳定，[受控慢响应测试](../tests/test_agent_retry_budget.py#L20) 把四种情况固定下来，通过数 2/4 → 4/4。必要的首次生成卡住仍可返回 504。另运行 `python -m scripts.verify_evidence_benchmark`，结合 [引用测试](../tests/test_evidence.py) 与 [协作测试](../tests/test_orchestrator.py) 检查非法引文、越界索引和部分失败。

<a id="step-09"></a>

## 09　工单、授权与物流状态工具

### 默认业务应用实际写了什么

**出发点。** 用户多点一次“转人工”，不能产生两张活动工单。客服同时处理一单，旧页面不能覆盖新状态。模型说“登记好了”也不能作为登记成功的唯一依据。

**做法。** 编排器先给出建议。[Pipeline](../api/service.py#L135) 根据降级和拒绝人工等条件复核。只有最终 `result.escalated` 成立，[ChatService._turn](../api/service.py#L283) 才调用 `TicketStore.register`。回执由后端用真实登记结果组装。

- [登记与唯一索引](../tools/tickets.py#L42) 在 SQLite 写事务中检查同一用户与会话是否有未解决工单。有就复用，没有才新增并写事件。部分唯一索引约束 `(user_id, conv_id) WHERE status != 'resolved'`。结单后允许新建。
- [切换状态](../tools/tickets.py#L120) 只允许 `open → in_progress → resolved`，更新条件带版本号并追加审计事件。旧版本或非法迁移冲突返回 409。读操作按本人身份过滤，跨用户读取按未找到处理。
- [查单](../agents/agent_orchestrator.py#L544) 对回执里的精确指令 `查询工单 <编号>` 直接按认证身份查 SQLite。自然语言问法保留受限的模型工具调用，后端核对参数和归属。查询失败也不能顺手创建一张新单。

**结果与验证。** [连续会话](SUPPORT_JOURNEY.md) 中，早期两次复制回执查询各等了约 25 秒才回退，回复内容正确却发生降级。改为确定性分支后，这两次查询的模型请求 2 → 0，降级 2 → 0。两次申请只有一个活动工单，处理前后能读到真实状态。见 [工单用例](../tests/test_tickets.py) 和 [回执指令测试](../tests/test_ticket_command.py)。

### 隔离评测里额外接了什么

**出发点。** 假设用户要求“查一下订单”，系统什么都没做，数据库也没变化。只检查终态，可能把空操作判成正确。反过来，一句“修改成功”也不保证写入发生，更不能证明用户同意。

**做法。** 借鉴 τ-bench 的状态化评测思路，在受控实验中额外注入 [物流工作流](../evaluation/shipping_workflow.py) 和 [隔离订单工具](../core/shipping_state.py)。默认应用和普通 `/eval/run` 没有挂载这些订单工具。模型从用户原文提取参数，后端核验身份、订单归属、发货状态和确认条件。第一轮只提出改址方案。下一轮同一用户同一会话确认，提交前再查是否已经发货，确认只消费一次。

[独立评分器](../evaluation/tau_shipping_score.py#L232) 核对工具顺序、参数、反馈、禁止声明、订单与工单终态和审计记录。里程碑是过程必须满足的检查项，例如“确认前地址保持不变”“确认后只写一次”。参考答案和预期状态留在评分器中。

| [同一批 20 个任务，每题 3 次](TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md#第三版验收结果) | 原流程 | 增加隔离工具与工作流 |
| --- | ---: | ---: |
| 只看终态一致 | 51/60 | 60/60 |
| 严格通过的单次运行 | 18/60 | 60/60 |
| 三次全部通过的任务，即严格 pass³ | 6/20 | 20/20 |
| 通过的里程碑 | 659/804 | 804/804 |
| 两组原来都具备的六个任务 | 18/18 | 18/18 |
| 发出的模型请求 | 375 | 210 |

**怎样解释 pass³。** 一个任务跑三次，成功两次，单次成功率是 2/3，要求三次全成功时这题得 0。一般形式在 [pass_curve](../evaluation/tau_shipping_score.py#L321)，每题运行 n 次、成功 c 次，取 `C(c,k) / C(n,k)` 再对任务平均。`pass@k` 常指至少成功一次，回答的是另一个问题。

**判断。** 严格 pass³ 从 30% 到 100% 证明这套受控方案补齐了 14 项依赖新工具的任务。两组原有六题保持全过。没有证据说明在完全相同工具下模型推理能力提高了 70 个百分点，也没有接入真实承运商。`python -m scripts.verify_tau_evidence` 可复算记录，[状态化测试](../tests/test_tau_shipping_benchmark.py) 检查非法副作用和评分边界。

<a id="step-10"></a>

## 10　Redis 写回、长记忆归档和摘要成本

**出发点。** 同一会话有两名写入者。A 读完旧历史去等摘要模型，B 趁这段时间先追加一轮。若 A 带着旧快照覆盖整个列表，B 已确认成功的消息就消失了。进程内异步锁挡不住不同进程。

**做法。** [add_turn](../memory/conversation_memory.py#L239) 把用户问题与助手回答成对提交。普通请求第一次积累到 16 条消息时，取较早 10 条做摘要，保留最近 6 条原文。工作记忆维护滚动摘要，Chroma 归档本批摘要。优先请求允许先写入而不触发摘要。

1. [_commit_redis](../memory/conversation_memory.py#L312) 用 `WATCH` 监视消息和摘要键，重读最新数据，用消息 ID 排除已确认的重试部分。
2. 耗时的摘要生成在事务之外进行。回来后重新监视和读取，确认准备压缩的前缀还相同，且剩余消息长度合法。B 的追加仍在尾部，就保留它。
3. 用 `MULTI/EXEC` 提交列表、摘要和过期时间。冲突时只重试存储部分，避免重新执行 Agent 或重复建单。Redis 不可用时先作有界本地暂存并标记降级。
4. [归档](../memory/conversation_memory.py#L412) 在 Redis 提交后执行。Redis 与 Chroma 没有跨库事务，故障期间本地暂存也可能随进程退出而丢失。

**减少摘要成本。** [prepare](../memory/summary_budget.py#L86) 只在角色成对、内容符合低风险单项偏好等条件时直接归档。对长度至少 48 字符、逐字相同且没有隐藏标记的助手回复，后一次改为指向前文。混合事实、相近但不同的回答继续走原摘要流程。[摘要预算](../memory/summary_budget.py#L18) 避免冲突重试重新获得全额时间。

**结果与验证。**

| 受控实验 | 前后变化 | 能验证的范围 |
| --- | --- | --- |
| [双进程真实 Redis](MEMORY_EVALUATION.md#两个真实进程同时写入会怎样) | 8 个会话、240 轮，缺失 32 → 0 | 两个进程拿到旧快照后交错追加，最终按编号核对 |
| [同一时间戳及回执丢失](LIGHTMEM_EVALUATION.md#相同时间戳与回执丢失) | 全部检查通过 2/16 → 16/16 | 相同时间不应等同于相同消息 |
| [24 组八轮历史的 Live 复测](LIGHTMEM_EVALUATION.md) | 回忆两组均 24/24，摘要请求 24 → 16，摘要输入 7,881 → 4,432 | 定向场景输入少 43.76%，含回忆的两阶段总 token 少 13.75% |
| 同一次复测的八轮写入 p95 | 4.448 秒 → 13.535 秒 | 节省请求不保证尾延迟下降 |
| 718 个公开长对话窗口 | 摘要请求仍为 718 次，估算输入仅少约 0.024% | 不能把定向样本节省比例推广到各种对话 |

运行 `python -m scripts.check_memory_writes` 在模拟 Redis 上执行 16 组交错，`python -m scripts.verify_lightmem --case mixed-07` 核对一组混合输入。双进程结果来自真实 Redis 历史实验，重测方法见上表的报告。

<a id="step-11"></a>

## 11　监控、故障降级与部署

**出发点。** 工单状态查询最后给出了正确结果，HTTP 也是 200，用户却白等了 25 秒。若仪表盘只看 5xx，根本发现不了这类问题。依赖中断时，客服仍应尽可能保留可用的能力。

**做法。** [ChatService.answer 的 finally](../api/service.py#L215) 无论成功、错误或超时都记录结果。[observe](../monitor/performance_monitor.py#L186) 更新请求状态、延迟、升级原因、检索路径与耗尽预算的阶段。默认每 10 秒 [采集](../monitor/performance_monitor.py#L236) 一次 Agent 和工具统计，Prometheus 可以抓取。排障时拿 `request_id` 关联请求，查看 `degraded` 和 `trace`，再判断具体哪一步异常。

[_routing_penalty](../monitor/performance_monitor.py#L302) 会因成功率低于 90% 或平均响应超过 3 秒增加惩罚。[routing_score](../agents/agent_orchestrator.py#L77) 用成功率、延迟与惩罚计算候选得分。当前[默认池](../agents/agent_orchestrator.py#L449) 每类只有一个实例。更新分数是可以验证的，尚无多副本负载均衡收益数据。

**结果与验证。** [存活与就绪检查](../api/main.py#L133) 分开提供。此前 [Compose 实际故障演练](SUPPORT_JOURNEY.md#全量回归与部署检查) 从 Nginx 入口做了下列操作。

| 人为操作 | 观察到的行为 |
| --- | --- |
| 重启应用 | 已有工单与知识仍可读 |
| 停止 Redis | `/health` 为 200，`/ready` 为 503，会话标记降级 |
| 恢复 Redis | 复核历史、保留六条消息、滚动摘要和有效期 |
| 停止 Chroma | 知识检索降级，人工建单与查单仍可用 |
| 查看 Prometheus | 能观测到降级请求 |

同一次部署回归中，常规 demo 8/8、物流 demo 14/14，内置检索 19 道可答首位全中、4 道库外全空。这里验证的是服务恢复和固定场景，尚未测量真实并发流量下的可用性目标。可继续读 [故障测试](../tests/test_resilience.py) 和 [容器检查脚本](../scripts/check_stack.py)。

<a id="step-12"></a>

## 12　怎么证明用户的事情真的办完了

**出发点。** 分类模型可能选对标签，检索器可能找对政策，生成器也能给出漂亮回答。只要工单归属错误、漏掉写入或没有核对引用，业务仍可能失败。

**做法。** 试验分三层，分别追问不同的结果。

| 层次 | 方法 | 最容易误读的地方 |
| --- | --- | --- |
| 组件和后端契约 | 固定输入，检查返回值、调用次数、状态迁移、并发顺序、异常处理 | 测试条数和覆盖率不能表示模型答对率 |
| 同题前后对照 | 分类逐题比对，检索核对标注文档，状态任务看动作与数据库，路由同时看耗时和质量 | 不同数据集和分母不能加总成统一的“项目提升率” |
| 连续会话验收 | 从真实 `/chat` 入口逐轮读写，跨会话、跨身份、重复提交、处理后再查 | 14 轮属于同一个剧本，不能当作 14 位独立客户 |

[Runtime.evaluator](../api/service.py#L416) 单独创建编排器和工具管理器，保护业务缓存与统计。[评测器](../evaluation/evaluator.py#L371) 会重新生成一批回答，升级时生成隔离工单回执。demo 核对关键词，Live 由评委结合上下文打分。因此 `/eval/run` 的分数属于那一批重新生成的回答。要验证真实接口返回的内容，就直接检查原始 `/chat` 响应、动作与状态。

### 用同一段 14 轮会话说明一次连锁故障

[验收脚本](../scripts/check_support_journey.py#L143) 从认证的 `/chat` 发起八轮连续对话，另有本人跨会话回忆、他人对照、两次转人工、处理前和处理后查单。附加身份与版本冲突检查。三次均使用 45 秒请求时限，记录以下结果。

| 实测记录 | 业务轮次通过 | 模型完成 / 发出 | 关键原因 |
| --- | ---: | ---: | --- |
| [第一次](evidence/lightmem/journey_before.json) | 12/14 | 34/36 | 两次查单结果正确，但都等模型超时后降级 |
| [第二次](evidence/lightmem/journey_command.json) | 9/14 | 29/33 | 查单已改为直接读取，退款追问却超时，后续记忆也受影响 |
| [第三次](evidence/lightmem/journey.json) | 14/14 | 31/31 | 约束备用生成时限，明确偏好直接确认，摘要、回忆和工单全链通过 |

**沿代码还原第二次故障。** 退款追问未能在时限内返回，`_turn` 没走到 `add_turn`。一轮通常写两条消息，到第八轮只剩 14 条，低于 16 条压缩阈值。缺少摘要与归档，换了会话就查不到偏好。日志里少一次模型请求，恰好是缺了一次该发生的归档。若当时只优化召回算法，就找错了模块。

第三次首轮确认偏好所需模型请求 3 → 0。第八轮保留最近三轮，摘要与 Chroma 归档一致。本人能回忆“浅杏色”，另一账号得到“不清楚”。两次转人工只建一单，完成后查到 `resolved`。冒用身份返回 403，其他账号读该工单返回 404，匿名访问返回 401，旧版本更新返回 409。第三次运行共报告 21,111 token，前两次有未上报用量的请求，无法计算准确的费用降幅。第三次没有触发慢备用生成，故障分支由第 08 节的受控实验核验。

## 自己跑一次，建议按这个顺序

### 第一步，跟踪六轮真实代码路径

在项目根目录，使用装好[开发依赖](../README.md#本机演示)的 Python 环境。下面的 PowerShell 片段在进程内请求真实 FastAPI 路由，显式创建 demo 应用，临时目录保存工单，使用内存 Chroma。它不调用付费模型。第 3 轮应出现两个 Agent，第 4、5 轮应该返回同一个工单号，第 6 轮查到 `open`。脚本会断言请求 ID、协作角色、重复登记和状态。

~~~powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

import chromadb
import httpx
from api.main import create_app
from core.settings import Settings

async def demo():
    with TemporaryDirectory() as d:
        config = Settings(mode="demo", data_dir=Path(d), allowed_hosts=["test"])
        db = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
        app = create_app(config, chroma_client=db)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                          base_url="http://test") as c:
                async def ask(text):
                    r = await c.post("/chat", json={"message": text, "conv_id": "study"})
                    r.raise_for_status()
                    row = r.json()
                    assert row["request_id"] == r.headers["X-Request-ID"]
                    print(row["intent"], row["agents"], row["trace"],
                          [item["title"] for item in row["sources"]], row["degraded"])
                    return row
                await ask("退款申请后多久能审核？")
                await ask("那审核通过后呢？")
                mixed = await ask("物流还没到，退款可以吗")
                assert set(mixed["agents"]) == {"billing", "general"}
                first = await ask("请转人工，包裹一直没到")
                second = await ask("请转人工，包裹一直没到")
                assert first["ticket_id"] and first["ticket_id"] == second["ticket_id"]
                state = await ask("查询工单 " + first["ticket_id"])
                assert "open" in state["response"] and not state["escalated"]

asyncio.run(demo())
'@ | python -X utf8 -
~~~

可以把 Python 部分放进 IDE 单步运行。在 `Pipeline.run` 看 `req.intent` 和 `req.shipping`，到 `AgentOrchestrator.run` 看 `req.knowledge`，回到 `ChatService._turn` 看 `result.escalated`、`ticket.created` 和 `ticket.ticket_id`。最后两个字段只有走登记分支才存在。

### 第二步，复算已有记录

下列 13 条命令本轮已逐条通过。它们读取归档或模拟本地写入，均不需要 Live 凭据。建议先跑 `check_support_journey` 看整段结果，再选一项自己最想深挖的指标。

~~~powershell
python -m scripts.verify_live_intent
python -m scripts.verify_tau_evidence
python -m evaluation.hybrid_benchmark --verify --dataset ecom fiqa --neural --directory docs/evidence/rag
python -m scripts.verify_memory --case m07
python -m scripts.verify_privacy --case follow-refund-02
python -m scripts.verify_evidence_benchmark
python -m scripts.verify_routing --enforce
python -m scripts.verify_lightmem --case mixed-07
python -m scripts.verify_sirerag --case 3538d5329c9d5309a2e6
python -m scripts.check_support_journey
python -m scripts.check_memory_writes
python -m scripts.check_route_release
python -m scripts.audit_shipping_quality
~~~

### 第三步，运行自动化回归

~~~powershell
python -m pytest -q -W error::ResourceWarning -W error::pytest.PytestUnraisableExceptionWarning --cov --cov-fail-under=85
~~~

本轮本机 Windows 用 Python 3.11.15 重新运行全量，**863 项通过，覆盖率 93.42%**，本次耗时 86.78 秒。测试输出有 5,015 条来自 Chroma 使用已弃用 Pydantic 接口的重复告警。之前 Linux 断网容器记录为 863 项、93.72%。本轮未重新调用 Live、运行 Linux 或 Compose，报告中的这些结果均指已有实测。

## 面试时如何组织答案

**一分钟讲完整条链路。**

> 我做的是带状态的客服后端。FastAPI 先确认身份、设置时限并按会话串行处理。普通问题只取必要历史，用相似问法辅助意图识别，再决定是否检索知识。简单首问能直接拿到政策就跳过改写，复杂问题交给账单、技术或通用 Agent。回答引用要能回到原文。真正创建工单时，后端校验权限、去重并记录版本，最后把问答成对写回 Redis。验证时我分开核对答案、来源、工具动作、数据库状态和耗时。48 道固定题上，路由优化后请求从 176 降到 109，质量检查两组全过。双进程写入实验中，240 轮缺失从 32 降到 0。意图默认值切换只多答对 3 题，所以我把它列为仍需改进的部分。

**遇到追问时，优先讲这三件事。**

1. 面试官问后端并发，画出 A 等摘要、B 已写入、A 重新核对前缀的时间线。再说明 Redis 消息去重和 SQLite 工单去重解决的是两种不同重复。
2. 面试官问 Agent 能力，拿“物流还没到，退款可以吗”串起一个主意图、两个执行者和多个来源。接着用改址任务说明为什么必须检查确认前后状态。
3. 面试官问指标不好怎么办，先指出测量对象。分类优先看咨询与操作的边界及漏转人工。检索分开测候选覆盖和首位排序。对跨会话回忆先确认有没有归档、有没有进入个人回忆，再考虑扩大候选。

更详细的原始实验和论文使用范围见[九项实验汇总](OPTIMIZATION_SUMMARY.md)、[按模块的论文索引](RECENT_TOP_CONFERENCE_PAPERS_BY_MODULE.md)与[全链路验收报告](SUPPORT_JOURNEY.md)。
