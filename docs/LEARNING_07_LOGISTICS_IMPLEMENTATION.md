# EchoMind 第七讲实战 · 物流支持的实现、验证和面试复盘

[回到第七讲](LEARNING_07_CAPSTONE_LOGISTICS_DEFENSE.md) · [项目首页](../README.md) · [逐轮对照数据](evidence/shipping_before_after.json) · [验证脚本](../scripts/verify_shipping.py) · [真实模型实测](SHIPPING_LIVE_VALIDATION.md)

## 先看结论

用户问“物流还没到，退款可以吗”，改造前系统已经找到了《退款政策》和《订单查询》，最终只回答了退款。改造后，同一次检索的结果交给两个 Agent，账单客服解释退款审核条件，通用客服说明查件步骤。用户明确要求转人工时，后端登记工单并返回可查询的编号。

| 问题 | 结果 |
|---|---|
| 固定数据集改善了吗 | demo 物流意图正确数从 7/10 到 10/10，13 轮对话的预期关键词从命中 6 轮到命中 13 轮 |
| 原有功能还能用吗 | 原有 demo 评测保持 8/8。最新 Windows 与 Ubuntu 各通过 139 项，业务代码行覆盖率均为 91.57% |
| Responses 客户端能跑完整条链路吗 | 本机模拟网关完成 105 次 HTTP 请求。应用使用 live 路径、真实 Redis、Chroma 服务、ONNX 嵌入和 SQLite 工单 |
| 外部网关是否已验证模型效果 | [外部实测](SHIPPING_LIVE_VALIDATION.md)完成 120/120 次请求，独立意图正确 9/10，对话评审通过 8/13，质量门禁未过。12 轮调用模型的对话中位耗时 13.49 秒 |
| 能否查真实快递 | 提供查件指导和工单支持。未连接订单系统、承运商或退款执行系统，不能读取实时轨迹、实际改址、确认签收或执行退款 |

**版本说明**　下文保留物流接入时的对照结果。当前版本的工单写入和引用规则见[检索路由复盘](RAG_ROUTING.md)，按任务终态和多次重复验证物流工具见[状态化评测](TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md)。

## 1. 跟一次请求走完代码

### 1.1 两个诉求怎样走到两个 Agent

在 demo 服务中发送下面的请求。连续追问需要复用 `user_id` 和 `conv_id`。

~~~http
POST /chat
Content-Type: application/json

{"user_id":"example","conv_id":"parcel-a","message":"物流还没到，退款可以吗"}
~~~

下面摘录实际返回的关键字段。完整回答见[逐轮对照中的第 8 组对话](evidence/shipping_before_after.json)。

~~~json
{
  "mode": "demo",
  "intent": "billing",
  "agent_type": "billing",
  "agents": ["billing", "general"],
  "trace": ["intent", "shipping_guidance", "knowledge_search"],
  "knowledge_used": true,
  "escalated": false,
  "ticket_id": null,
  "degraded": false
}
~~~

1. [FastAPI 的 chat 路由](../api/main.py#L151) 校验请求和用户身份。在 live 服务中，用户令牌决定身份，客户端不能用 `user_id` 切换到另一个用户。
2. [ChatService._turn](../api/service.py#L244) 先检查人工和工单等优先请求。普通咨询按用户、会话获取记忆，将最近的消息交给识别器。
3. [IntentRecognizer.recognize](../core/intent_recognizer.py#L331) 仍产生一个主意图。退款命中账单规则，所以本例为 `billing`。demo 靠本地策略，live 会结合模型及本地信号。具体规则在 [_pattern_recognize](../core/intent_recognizer.py#L651)。
4. [Pipeline.run](../api/service.py#L63) 调用 [shipping_guide](../core/shipping.py#L186)。它识别出独立的“物流还没到”，把“查件”补入检索查询，原问题保留在请求对象中。`shipping_guidance` 表示选中了物流引导规则，不能据此推断执行过外部物流查询。
5. 工具管理器仍走 [改写、并行召回、去重和重排](../mcp/tool_manager.py#L368)。本例在 demo 返回的来源依次是《退款政策》《订单查询》。`sources` 展示候选依据，仅凭来源无法判断回答是否完整。
6. [AgentOrchestrator._collaboration_targets](../agents/agent_orchestrator.py#L660) 识别出账单与物流两个任务。[run_parallel](../agents/agent_orchestrator.py#L575) 并发处理，在结果中保留各段的负责人。`agent_type` 是主回答者，`agents` 列出成功回答的参与者。
7. [ChatService 写回结果](../api/service.py#L272) 时，根据升级标记创建或复用工单，再写入本轮对话。普通咨询没有工单副作用。人工请求进入本地工单队列，实际接入坐席仍需外部服务。

两段回复分别解决了什么问题？

- **billing** 根据退款规则说明申请条件、审核和退回流程。已发货商品涉及先退货的条件，不承诺本单一定能退款。
- **general** 引用《订单查询》中“已发货且超过 7 天未收到”的条件，提示准备订单号或运单号和收货地区，联系人工核实。它不会据此推断用户的包裹已经丢失。

“已经发货了还能退货吗”只需要售后规则，仍由 `billing` 回答。“登录报错 401，还重复扣款”仍由 `technical` 和 `billing` 协作。可以用这两个反例验证路由不会仅凭“发货”二字增加一次模型生成。

### 1.2 为什么新增了 Skill，还要改 Python

[物流 Skill](../skills/shipping_support/SKILL.md) 的适用范围是 `general`。它写明了查件、改址、签收争议、退款分工和信息收集边界。部署后可以用管理员权限执行 `POST /skills/reload`，再从 `GET /skills` 确认规则已加载。当前有 4 个内置 Skill。重载失败时保留上一份有效配置。

| 职责 | 代码位置 | 改动和验证 |
|---|---|---|
| 业务处理规范 | [SkillManager.prompt_for](../core/skill_loader.py#L131) 与 [系统提示组装](../agents/agent_orchestrator.py#L321) | live 根据当前问题和物流主题匹配规则。账单 Agent 不接收物流 Skill。改址追问也可命中 |
| 事实和条件 | [知识库默认文档](../mcp/knowledge_base.py#L315) | 沿用《订单查询》《配送说明》《退款政策》。无需新建集合、改写旧数据或重建索引 |
| 本地确定性回复 | [ShippingGuide.demo_reply](../core/shipping.py#L167) | 只从这次召回的句子中选取时间、价格和适用条件。若没有对应依据，只保留下一步建议或说明缺少资料 |
| 业务边界 | [Agent 执行](../agents/agent_orchestrator.py#L155) | 命中物流引导时，模型建议人工核实不会单独触发建单。明确转人工、紧急请求、模型执行失败仍保留各自处理路径 |

第一次仅加 Skill 时，原先写好的 11 项专项测试仍有 5 项失败。原因是 demo 不调用生成模型，识别、检索补充和协作路由也发生在模型生成之前。随后补上这些路径，原 11 项全部通过。最后把更多边界纳入测试，物流专项共 36 项。

[替换检索内容的测试](../tests/test_shipping.py#L243) 把标准配送暂时改成 8 个工作日。回答同步改为 8 个工作日，而且不会混进加急配送的数字。知识库故障时的测试还要求 `degraded=true`、`knowledge_unavailable`，回复中不能凭空出现默认配送时效。

### 1.3 追问、信息不足和异常

| 场景 | 原先的症状或风险 | 当前处理 |
|---|---|---|
| “我想改收货地址”接“订单已经发出了” | 第二句回到普通订单说明 | [检查同一会话最近用户消息](../core/shipping.py#L175)，结合发货状态说明人工核实和改址限制 |
| “查一下我的物流” | 仅说明轨迹通常何时更新 | 解释无法直接查看实时位置，请准备订单号或运单号交给官方渠道核实 |
| 追问时只发含 `401` 的单号 | 单号可能被错误识别成技术错误 | [查件上下文判断](../core/shipping.py#L152) 只让紧邻查件请求的编号承接主题。带“运单号”等标签的编号从路由关键词中排除。专项测试验证跨用户和跨会话隔离 |
| “包裹显示签收但我没收到” | 引用可能的订单状态列表 | 按投诉处理，提示核实家人、前台和代收点，必要时凭编号查件 |
| “物流还没到” | 只返回轨迹更新时间 | 明确查件条件和所需信息。普通延迟不直接建单 |
| “下单后发货时间是多久” | 容易把配送天数当作发货时间 | 缺少出库承诺时明确无法确认具体发货时间 |
| 海外配送、快递保价 | 领域词相同容易误引国内政策 | 沿用 [操作约束](../core/lexicon.py) 过滤没有对应依据的规则。正常无结果与检索服务故障分开表示 |

## 2. 改造效果如何测量

### 2.1 先固定问题，再改代码

[shipping.json](../evaluation/datasets/shipping.json) 是独立的 `/eval/run` 请求体。10 条意图问题和 10 组对话分开计分，后者包含 3 组双轮和 7 组单轮，共 13 轮。原来的默认评测集保持不变。改造前后各用独立的临时存储启动应用，先跑评测，再将同样的问题逐轮发给 `/chat`。

两次读取的 JSON 文件字节 SHA-256 都是 `2141b7c821df46bc40ccf39d7aa757cc094dac09c83b3f9135b8dc8aa0e1119c`。换行转换会改变字节校验值。[逐条结果](evidence/shipping_before_after.json) 中保留了改造前的观测摘要、改造后的回答原文、预测标签、来源、参与 Agent 和改造后的 trace。工单号已替换为占位符。

| 固定样例，demo | 改造前 | 改造后 | 解读 |
|---|---:|---:|---|
| 意图正确数 | 7/10 | 10/10 | 改址、签收争议、运单查询原来都落在 `other` |
| 意图 Macro-F1 | 0.5926 | 1.0000 | 对各意图类别的 F1 求平均，样本很小 |
| 对话关键词 | 6/13，46.15% | 13/13，100% | 增加 7 个通过轮次，提升 53.85 个百分点 |
| 物流总评测 | 6/14 | 14/14 | 10 个意图样例的准确率达标算 1 项，加上 13 个对话轮次 |
| 默认评测 | 8/8 | 8/8 | 继续保留旧样例，便于比较 |
| 有依据的 11 轮，目标文档全部进入前三 | 11/11 | 11/11 | 回看 `/chat` 来源。海外政策和直接转人工不纳入分母 |
| 同一批 11 轮，第一条属于目标来源 | 9/11 | 9/11 | 有效依据可能排在第二位 |
| 对话降级数、升级数 | 0、1 | 0、1 | 唯一次升级来自明确转人工 |

来源统计是事后诊断。时效和改址要求《配送说明》，轨迹与异常要求《订单查询》，退款要求《退款政策》，复合问题要求订单与退款两份来源。这个对照解释了为什么检索排名相同，回答仍会变好。见 [demo 与 live 的评测实现](../evaluation/evaluator.py#L371)。关键词命中只能检查指定信息有没有出现，不能代表所有回答都正确，也不能外推到线上用户。

### 2.2 第一轮通过之后还发现了什么

另取 [20 个口语问题](../tests/test_shipping.py#L300)，通过 Nginx 逐条调用 `/chat`。第一轮意图 16/20，Agent 组合 20/20，回复片段 18/20。配送“需要几天”被识别成请求操作，“收货地址填错”“寄到境外”缺少主题线索，“发货时间”和“没动静”则暴露出回复规则遗漏。

补充规则后重新构建镜像，在同一入口重放，三个指标均为 20/20，未发生降级或建单。这 20 句已纳入回归，后续评估泛化能力仍需收集新的、与开发样本独立的对话。

### 2.3 全量与部署测试

| 验证范围 | 实测结果 |
|---|---|
| Windows Python 3.11.9，WSL Ubuntu Python 3.12.3 | 改造前 62 项，目前各通过 139 项，其中物流 36 项、Responses 与验证工具 41 项。此前 Linux Docker Python 3.12.16 通过 124 项，本次 Docker 启动失败，改用独立 Ubuntu 环境复测 |
| 业务代码行覆盖率 | 90.50% → 91.57%，门禁 85%。`core/shipping.py` 为 100%，`core/openai_responses.py` 为 97.87% |
| Ruff 和依赖 | `ruff check .`、`ruff format --check .`、`pip check` 通过。每个平台使用 `-W default` 各出现 112 次 Chroma 0.6.3 内部访问 Pydantic `model_fields` 的弃用警告，后续升级需要回归 |
| demo 标准集和困难集 | 分别 19、10 个库内问题，改造前后 Hit@1、Recall@3、MRR@3 均为 1.0。两组各 4 个库外问题均返回空 |
| demo 340 题回归集，各跑 3 个独立进程 | 改造前 Hit@1 为 0.9200–0.9233，MRR@3 为 0.9478–0.9500。改造后分别为 0.9167–0.9200、0.9467–0.9489。两批 Recall@3 均为 0.9833，40 个库外问题均返回空。排名存在波动，未观察到检索改善 |
| Docker 预热的 ONNX 向量 | 标准集 19/19 首位命中。困难集首位 9/10、前三 10/10、MRR@3 为 0.95。“手机上的软件一打开就闪退”的技术文档排在账户文档之后 |
| Compose、Nginx 与故障恢复（此前独立演练） | 五个服务健康。代理端默认 8/8、物流 14/14。应用重启后工单与文档可读。Redis 停止时 `/health` 200、`/ready` 503，恢复后消息顺序和摘要 TTL 正确。Chroma 停止时工单可查，Prometheus 采集到降级请求 |
| 单次直连热缓存演示 | `scripts/demo.py` 混合四类问题，80 个请求并发 8，中位 36.6 ms、P95 65.3 ms、200.7 req/s。仅记录本机 demo 现象，没有同条件改造前基线，不能据此声称提速或推算真实模型吞吐 |

## 3. OpenAI Responses 适配放在哪里

### 3.1 从启动到工具回传

[Settings.from_env](../core/settings.py#L115) 读取 `ECHOMIND_MODEL_PROVIDER`。默认 `anthropic`，显式选择 `openai` 时只读取该项目的 `ECHOMIND_OPENAI_*` 配置。模型名、密钥和 API 根地址必须配套。外网地址使用 HTTPS，回环 HTTP 仅用于本地测试。demo 不创建外部模型客户端。

[Runtime.open](../api/service.py#L327) 在应用生命周期内创建共享客户端，结束时关闭连接池。现有模块继续使用 `client.messages.create(...)`。分类、改写、重排、回答、摘要、画像和评审可以复用同一接口。独立验证脚本先预检，再将同一个客户端注入应用。

| EchoMind 调用 | [Responses 适配器](../core/openai_responses.py#L193) 的处理 |
|---|---|
| `system` 和 `messages` | 转成 `instructions` 和 `input`，向根地址下的 `/responses` 发 POST。只用项目 Bearer，不跟随重定向 |
| `max_tokens` 和 `temperature` | 在原输出上限的基础上增加 768 个 token 作为推理余量，不转发温度参数。这个预算是项目取值，需要按实际模型和成本调校 |
| 文本 | 支持 JSON 及 SSE。流式只接收 `response.completed` 中的最终结果。拒答、流中断、无效结构和未完成状态都作为失败处理 |
| `ticket_status` | 只允许一个只读函数，传入严格参数结构，关闭并行工具调用。业务层再核对工单号确实来自本轮用户消息 |
| 工具结果 | 用 `store=false`，按原顺序带回本轮输出项及 `function_call_output`，通过 `call_id` 对应工具调用。回放数据留在当前请求，避免并发串单 |

协议依据见 [OpenAI 函数调用指南](https://developers.openai.com/api/docs/guides/function-calling)、[推理模型的上下文处理](https://developers.openai.com/api/docs/guides/reasoning) 和 [Responses 流式事件](https://developers.openai.com/api/docs/guides/streaming-responses)。本次确认了指定网关返回的文本和两次工单工具调用，兼容范围限定为本次用到的字段和模型。

[工单查询](../agents/agent_orchestrator.py#L544)仍受用户身份约束。上述调用记录对应当时版本。[后续的连续对话复测](SUPPORT_JOURNEY.md)发现固定查单指令也可能等到模型出错才回退。现在整行复制回执指令会按登录用户直接查库。带编号的自然语言问题仍走只读工具流程，服务端只向模型返回工单状态或“未找到”。如果模型返回错误工具或提供商不可用，后端直接查询本人有权查看的工单，标记 `ticket_lookup_fallback` 与 `degraded=true`。查询失败不会新建一张工单。

### 3.2 怎样区分模拟结果和真实效果

| 层次 | 执行方式 | 能证明什么 |
|---|---|---|
| demo | [独立脚本](../scripts/verify_shipping.py#L349) 用临时令牌、临时 SQLite 和内存 Chroma 调用 FastAPI | 业务规则、工单行为、指标和固定关键词 |
| live 模拟 | [本机 HTTP 网关](../tests/responses_gateway.py) 接收真正的 Responses 请求并按协议返回预设文本与工具调用。另一次容器实测使用 Redis、Chroma 服务与 ONNX 嵌入 | 客户端编码、服务端解析、路由、工具权限和评测流程。预设模型与评委不能给出真实质量结论 |
| 外部 live | [目标预设](../scripts/verify_shipping.py#L33) 为 `https://tasksetly.com/v1` 和 `gpt-6.1-sol` | 首次交互预检返回 HTTP 401。新一次完整实验耗时 425.47 秒，模型完成 120 次调用，报告输入 80,428、输出 11,037 个 token。没有结算金额 |

改动前，在带真实存储的模拟运行中，`/ready` 返回 `mode=live`、`redis=connected`、`chroma=server`。105 次请求由 1 次预检、33 次分类、24 次改写、4 次重排、26 次生成、2 次发起工单查询、2 次回传结果和 13 次评审组成。总数包含 `/chat` 和独立 `/eval/run` 两次执行。重排取决于候选数量，实际网关的请求量和费用可能不同。Windows 交互式入口又完成了一次 105 次请求的模拟验证，终端未回显合成密钥。

[专项测试](../tests/test_openai_responses.py#L108) 还验证了两名用户同时查单时不会串用工具结果、分类及生成故障、无效参数、取消、拒答、HTTP 401 和不跟随 307 跳转。普通用户无法读取别人的工单，管理员按版本推进 `open → in_progress → resolved`。模拟分数不写入项目质量基线。

### 3.3 真实模型暴露了什么问题

实际 `/chat` 有 13 轮，0 轮降级，关键词命中 9 轮。11 轮需要知识依据的请求都检索到了目标来源。独立 `/eval/run` 重新生成了答案，意图正确 9/10，Macro-F1 为 0.7333，对话通过 8/13，总计 9/14。最典型的是“物流还没到，退款可以吗”。主意图被判为 `request`，但协作规则仍触发两个 Agent。拿到资料后，两个 Agent 互相转介，回答偏长。另一个低分来自转人工，评测器看不到业务接口追加的工单编号。

脚本还报告了 `evaluation isolation`。本地对照实验确认，定时监控单独刷新路由权重就可能让旧比较失败。已将动态权重与业务计数分开并增加正反对照。首次真实记录缺少监控差异明细，保留原始失败项。参见[逐轮分析和复现](SHIPPING_LIVE_VALIDATION.md)及[两组脱敏回答](evidence/shipping_live.json)。

## 4. 怎样在自己的电脑复现

从项目根目录用 PowerShell 执行。下面命令假设已经按 [README](../README.md) 安装开发依赖。

### 4.1 先跑免费回归

~~~powershell
$python = ".\.venv-win\Scripts\python.exe"
& $python -X utf8 -m scripts.verify_shipping
& $python -X utf8 -m pytest -q tests/test_shipping.py tests/test_openai_responses.py
& $python -X utf8 -m pytest -q -W default -W error::ResourceWarning --cov --cov-report=term-missing --cov-fail-under=85
& $python -X utf8 -m ruff check .
& $python -X utf8 -m ruff format --check .
& $python -X utf8 -m pip check
& $python -X utf8 -m evaluation.retrieval
& $python -X utf8 -m evaluation.retrieval --challenge
& $python -X utf8 -m evaluation.retrieval --benchmark
~~~

脚本不需要常驻服务。成功时应看到 `model_requests=0`、`chat_keyword_matches=13`、`evaluation.passed=14`、`failed_checks=[]`。已有启动的本地 demo 也可以用 [scripts/demo.py](../scripts/demo.py#L84) 验证默认评测和物流评测。

~~~powershell
.\.venv-win\Scripts\python.exe -X utf8 scripts/demo.py --port 8080
~~~

8080 是示例 Nginx 端口。若直接运行 Uvicorn，按实际端口调整。容器恢复演练使用独立测试项目，详见 [第六讲](LEARNING_06_DEPLOYMENT_NGINX_RECOVERY.md)。

### 4.2 使用预设网关，无需环境变量

先撤销已公开的令牌，准备有对应模型权限的独立服务端密钥。在本机终端输入一次即可，脚本不回显、不写入源码或环境变量。切勿把密钥写成命令参数、粘贴到工单或上传到 Git。交互模式拒绝管道传入密钥。

只验证一次外部文本请求时，运行下面这行。

~~~powershell
.\.venv-win\Scripts\python.exe -X utf8 -m scripts.verify_shipping --probe --tasksetly
~~~

准备跑全部物流用例时，直接用下面这行。完整流程已包含预检，无须先单跑上一条。

~~~powershell
.\.venv-win\Scripts\python.exe -X utf8 -m scripts.verify_shipping --live --tasksetly
~~~

- `--probe` 只做一次付费文本请求。成功只说明文本请求正常。`--live` 在启动存储前做一次相同预检，认证和协议失败会中止批量调用。
- `--live` 临时生成管理员、两个用户和会话，不依赖部署中的真实用户。它显式创建 live 应用，独立于普通服务的 `ECHOMIND_MODE`。首次运行可能需要下载 Chroma 的 ONNX 嵌入模型，本次使用的 Windows 电脑已校验并预热缓存。
- 完整过程会产生多次付费调用。[journey](../scripts/verify_shipping.py#L165) 检查 13 轮对话、重复建单、他人访问、两次工单查询、管理员结单、监控和评测隔离。应用入口使用 HTTPX 的 ASGI 传输，模型出口使用 HTTP。live 评测按对话分批，避免把全部模型请求挤进单次 180 秒的接口预算。
- 退出码 `0` 表示所选检查通过，`1` 表示发现失败项，`2` 表示配置、网关或运行中断。先看 `failed_checks`、`model_requests` 和 `model_completed`，再看真实意图正确数、`judge_failures` 和 `failed_questions`。`turns` 留下问题、回答、来源、trace 和耗时，供逐轮人工复查。live 的关键词数只作诊断。
- 如需保存脱敏进度，给命令加 `--report` 和一个新文件路径。脚本会拒绝覆盖已有文件。参见[复跑示例](SHIPPING_LIVE_VALIDATION.md)。
- 若要使用另一个兼容网关，可把 `--tasksetly` 换成 `--prompt-key API_ROOT MODEL`。未选交互配置时，`--probe` 和 `--live` 从 `ECHOMIND_OPENAI_BASE_URL`、`ECHOMIND_OPENAI_MODEL` 和 `ECHOMIND_OPENAI_API_KEY` 取值。
- 单独部署常驻服务时，设置 `ECHOMIND_MODE=live`、`ECHOMIND_MODEL_PROVIDER=openai`，另配 `ECHOMIND_USERS`、`ECHOMIND_ADMIN_KEY` 和 `ALLOWED_HOSTS`。参见 [.env.example](../.env.example)。[Compose](../docker-compose.yml#L76) 已传递模型配置、主机白名单、请求体上限和基线路径。使用合成配置的容器检查确认了 4 个允许主机、2 MiB 测试上限和基线路径。默认值仍以配置文件为准。

## 5. 面试时可以怎样讲

> 我在现有 FastAPI 客服系统里做了物流支持。先固定 10 条意图样例和 13 轮对话，发现物流加退款的请求虽然检索到了两份正确资料，编排器却只调用账单客服。我保留现有 Agent 池，让通用客服负责物流规则，账单客服负责退款。根据查件、改址和签收争议补充检索主题，用最近一轮用户消息限制追问范围。工单仍由后端校验身份、去重和控制状态。固定 demo 集的意图正确数从 7 条增加到 10 条，对话关键词命中从 6 轮增加到 13 轮。我又用真实模型跑了同一批样例，意图正确 9/10，独立对话评审通过 8/13。混合退款问题暴露出两位客服重复转介，下一步需要验证回答整合和任务分级评审。承运商接口尚未接入。

**面试官追问为什么没有新增 ShippingAgent**

当前物流只需要已有知识库、通用客服和工单系统。新建角色会增加路由、调度、提示和评测维护成本。接入需要独立鉴权、实时查件、改址写操作或独立服务等级目标的承运商后，再考虑独立工具和 Agent。业务写操作尤其需要确认授权、幂等和审计。

**面试官追问能否把 100% 写在简历上**

建议写明样本和指标，例如“新增物流 Skill、上下文追问和物流退款协作，固定 demo 回归集意图正确数 7/10 → 10/10，对话关键词命中 6/13 → 13/13。完成跨平台 139 项测试及 Redis、Chroma 故障恢复演练”。避免把小样本关键词命中率写成线上解决率，也不要把模拟网关的成功请求数写成真实模型的服务表现。
