
# EchoMind 第七讲 · 结业改造、物流支持与项目答辩

[第一讲 · 启动与编排](LEARNING_01_STARTUP_REQUEST_ORCHESTRATOR.md) · [第二讲 · 意图识别](LEARNING_02_INTENT_RECOGNIZER.md) · [第三讲 · RAG 与工具](LEARNING_03_RAG_HYBRID_RETRIEVAL_TOOL_MANAGER.md) · [第四讲 · 记忆](LEARNING_04_REDIS_MEMORY_CONTEXT.md) · [第五讲 · 监控与评测](LEARNING_05_MONITOR_ROUTING_EVALUATION.md) · [第六讲 · 部署与恢复](LEARNING_06_DEPLOYMENT_NGINX_RECOVERY.md) · [项目首页](../README.md)

> 最小改造已实现。[实战报告](LEARNING_07_LOGISTICS_IMPLEMENTATION.md) 按代码路径讲解 Skill、改址追问、物流退款分工、工单和测试。第一节保留改造前的证据，第五节的专属 ShippingAgent 是可选扩展。

<a id="overview"></a>

**阅读顺序**　这篇保留物流改造前的设计练习。先按任务复述最小改造方案，再看[实际实现](LEARNING_07_LOGISTICS_IMPLEMENTATION.md)和[状态化评测](TAU_BENCH_SHIPPING_STATEFUL_EVALUATION.md)核对当前行为。

## 1. 先看改造前的基线

### 1.1 原来的物流能力

改造前，系统已能回答基础物流问题。即使意图为 OTHER，Pipeline 仍会执行知识检索，默认文档包含“订单查询”和“配送说明”。

我用临时内存 Chroma 做了三条基线请求，结果如下。

| 用户消息 | 意图 | Agent | 来源 | degraded |
|---|---|---|---|---|
| 普通快递几天到 | query | general | 配送说明 | false |
| 发出以后多久能看到物流轨迹 | query | general | 订单查询 | false |
| 我想改一下收货地址 | other | general | 配送说明 | false |

基线的 /skills 有 3 个 Skill。当前版本已增加[物流配送支持规范](../skills/shipping_support/SKILL.md)，共 4 个 Skill。物流问答复用 GeneralAgent，无需新增 ShippingAgent。

### 1.2 结业验收标准

物流改造要满足六项验收。

1. 普通配送问题能返回知识来源和可执行答案。
2. 物流信息不足时会索取订单号或必要信息，不编造轨迹。
3. 修改地址、延迟投诉和物流加退款能进入不同处理路径。
4. 知识库命中和来源标题可在响应中验证。
5. 新增规则能通过 Skill 热加载或知识导入生效。
6. 改造前后都有意图、对话、检索和接口测试证据。

这六项比“新增一个类”更适合作为结业标准，因为它们覆盖了 Agent 项目的业务价值、后端边界和可验证性。

<a id="flow"></a>

## 2. 按代码执行流程走一条物流请求

以“普通快递几天到”为例，先从 [api/main.py 的 chat 路由](../api/main.py#L150) 进入。

~~~text
HTTP POST /chat
  ↓
trace 中间件生成 request_id
  ↓
ChatRequest 校验 message、user_id、conv_id
  ↓
Runtime.chat.answer
  ↓
ChatService._turn
  ├─ priority_intent 判断是否能走优先路径
  ├─ MemoryManager.get_context 读取上下文
  └─ Pipeline.run
       ├─ IntentRecognizer.recognize
       ├─ 本例主意图为 query，shipping_guide 补充“标准配送”
       ├─ MCPToolManager.search_with_rewrite
       ├─ KnowledgeBase.search
       └─ AgentOrchestrator.run
            ├─ _route 选择 general
            ├─ GeneralAgent 读取 req.knowledge
            └─ 返回根据《配送说明》的回答
  ↓
MemoryManager.add_turn 写回记忆
  ↓
PerformanceMonitor.observe 记录 ok、延迟和请求计数
  ↓
ChatResponse 返回 sources、trace、degraded 和 request_id
~~~

对应的关键文件如下。

| 阶段 | 文件 | 需要回答的问题 |
|---|---|---|
| HTTP 边界 | [api/main.py](../api/main.py#L91) | 请求编号、输入限制和安全头在哪里生成 |
| 会话服务 | [api/service.py](../api/service.py#L194) | 什么时候读记忆，什么时候写工单和记忆 |
| 意图识别 | [IntentRecognizer](../core/intent_recognizer.py#L259) | 如何区分查询、改址和签收争议 |
| RAG 编排 | [api/service.py](../api/service.py#L54) | 哪些意图跳过检索，普通物流为何检索 |
| 混合检索 | [mcp/knowledge_base.py](../mcp/knowledge_base.py#L315) | 向量和关键词结果如何合并 |
| Agent 路由 | [agents/agent_orchestrator.py](../agents/agent_orchestrator.py#L402) | 没有专属物流 Agent 时为什么落到 general |
| Skill 注入 | [core/skill_loader.py](../core/skill_loader.py#L131) | 规则怎样按关键词和 Agent 类型注入 |
| 评测 | [evaluation/evaluator.py](../evaluation/evaluator.py#L281) | 改造后怎样证明没有破坏原有场景 |

### 2.1 为什么“修改收货地址”仍能命中配送说明

core.lexicon 把配送、快递、寄送、送达和送货归为同义词组。KnowledgeBase.search 会用关键词索引补充向量候选。改造前即使识别为 other，也能召回含“修改收货地址”的规则。现在改址被识别为 request，系统还能结合下一句“订单已经发出了”继续处理。

这也是一个需要改造时重点观察的边界。意图分类是路由信号，知识检索是事实来源。不能只看到意图不是 query 就断言物流功能失效。

<a id="design"></a>

## 3. 结业改造的设计选择

### 3.1 最小版本先复用现有 Agent

第一版复用了 GeneralAgent，理由有三点。

- 物流基础问答和当前 GeneralAgent 的职责一致，答案主要来自知识库。
- 新增意图和 Agent 会同时影响路由池、复合问题、统计指标和测试夹具。
- 面试更容易展示“先用最小改动验证价值，再按复杂度拆专属 Agent”的工程判断。

[shipping_guide](../core/shipping.py#L186) 负责物流场景判断和检索主题，demo 从资料中选择句子，live 通过匹配 Skill 约束回复。两种模式共享识别、检索和协作路由。

### 3.2 什么时候值得新增 ShippingAgent

出现下面任一情况时，再增加专属 Agent。

1. 物流问题需要独立的外部运单查询工具。
2. 物流延迟、改址、签收异常有不同权限和 SLA。
3. 物流回复需要独立统计成功率和延迟。
4. 物流与退款复合问题需要稳定的并行合并策略。
5. 通用客服 Skill 已经无法容纳物流规则而且提示词互相干扰。

这时才扩展 AgentType、INTENT_ROUTING、Agent 池和测试，不要为了“看起来像多 Agent”提前复制一套类。

### 3.3 改造顺序必须分层

~~~text
知识事实 → Skill 规则 → 识别样例 → 路由策略 → 接口测试 → 评测回归 → 答辩证据
~~~

每完成一层就运行对应测试。这样失败时能知道是文档没有命中、Skill 没加载、意图错了，还是路由和回答出了问题。



<a id="skill"></a>

## 4. 最小物流 Skill 怎么设计

### 4.1 Skill 文件

[实际 Skill 文件](../skills/shipping_support/SKILL.md) 定义了适用 Agent、处理流程、升级条件和禁止事项。下面保留最初的简化设计，便于与实现对照。

~~~markdown
---
name: 物流配送支持规范
description: 适用于配送时效、物流轨迹、地址修改和签收异常的客服规则
keywords: 物流,配送,快递,运单,发货,签收,改地址,送达,包裹
agents: general
enabled: true
---

# 物流配送支持规范

## 处理原则

- 先判断用户是在问配送时效、物流轨迹、地址修改还是签收异常。
- 只能引用知识库或工具返回的状态，不要编造运单轨迹、签收时间和承诺时间。
- 查询物流轨迹或订单状态时，先索取订单号或运单号。
- 修改地址必须说明发货前后处理边界，发货后建议转人工核验。
- 物流延迟超过规则中的时限时，说明需要订单号和收货地区，再决定是否转人工。
- 物流问题与退款问题同时出现时，分别回答配送事实和退款规则，不把配送时间当作退款承诺。
- 禁止索取密码、验证码和完整支付信息。

## 推荐回复步骤

1. 复述物流问题类型。
2. 引用配送说明或订单查询中的相关事实。
3. 列出缺少的必要信息。
4. 给出下一步和人工升级条件。
~~~

SkillManager 在 load 时发现这个目录。live 用 prompt_for 按关键词和 agent_type=general 注入规则。首次增加文件并热加载后，/skills 的数量从 3 变为 4。后续重复重载仍为 4。

### 4.2 Skill 不能代替事实来源

Skill 规定处理方式，知识库提供业务事实。下面两句话必须分开。

- Skill 说物流信息不足时先要订单号。
- 知识库说物流通常在发货后 24 小时内更新。

如果把具体时效写进 Skill 而知识库没有对应版本，运营更新规则时容易产生两份事实。更稳的做法是把时效、费用和地区限制放在知识库，把安全边界和问询步骤放在 Skill。

<a id="full"></a>

## 5. 完整版本怎样演进为 ShippingAgent

如果物流业务复杂，再按下面顺序扩展。

### 5.1 增加意图枚举和模板

在 IntentCategory 中增加 SHIPPING，并在模板中放入配送时效、轨迹查询、改址和签收异常样例。

~~~python
class IntentCategory(Enum):
    # 既有值保留
    SHIPPING = "shipping"

_TEMPLATES[IntentCategory.SHIPPING] = [
    "物流信息多久更新",
    "普通快递几天到",
    "我想修改收货地址",
    "包裹显示签收但我没收到",
]
~~~

应同步检查 IntentResult 的序列化、评测标签、混合问题检测和旧数据集。新增枚举会影响任何依赖 IntentCategory 的分支，不能只改一处。

### 5.2 增加 Agent 类型和路由

在 AgentType 中增加 SHIPPING，仿照 TechnicalAgent 和 BillingAgent 定义独立系统提示，再把 IntentCategory.SHIPPING 加入 INTENT_ROUTING。

~~~python
class ShippingAgent(BaseAgent):
    agent_type = AgentType.SHIPPING
    system_prompt = (
        "你是物流配送支持专家。"
        "专注于配送时效、物流轨迹、地址修改和签收异常。"
        "没有订单或运单查询结果时，不要声称已查到状态。"
    )
~~~

Agent 池、get_stats、Monitor 路由惩罚和复合问题测试都要增加 shipping 分支。专属 Agent 失败后仍应复用 GeneralAgent 降级，保持 execute 的故障边界。

### 5.3 复合问题要显式决定合并策略

“快递还没到，退款能不能申请”同时包含物流和账单。完整版本可以让 Orchestrator 并行调用 ShippingAgent 和 BillingAgent，再由编排器合并结果。合并时要保留两个来源和两个 trace 片段，不能把一边的时效当成另一边的退款结论。

本次实现中，主意图为 billing，账单 Agent 和通用 Agent 并行回答。查看返回值的 agents 数组即可验证两个角色是否都参与了回答。只有退货运费诉求时由账单 Agent 单独回答。

<a id="tests"></a>

## 6. 物流改造的测试闭环

### 6.1 意图测试

当前固定数据集使用下列标签。

| 消息 | 预期 | 关注点 |
|---|---|---|
| 普通快递几天到 | query | 配送时效 |
| 发货后多久能看到轨迹 | query | 物流更新 |
| 我想改一下收货地址 | request | 操作请求 |
| 包裹显示签收但我没收到 | complaint | 签收争议 |
| 物流还没到，退款可以吗 | billing | agents 包含 billing 和 general |
| 提供海外配送吗 | query | 缺少对应依据时来源为空 |

识别器输出一个主意图。复合需求看 agents，资料是否支持看 sources 和回复内容，不能用新增枚举替代这些检查。

### 6.2 HTTP 集成测试

[物流专项测试](../tests/test_shipping.py) 复用了原有的应用夹具。下面是最简化的示例。

~~~python
async def test_shipping_baseline_has_source_and_trace(demo):
    http, _ = demo
    response = await http.post(
        "/chat",
        json={"message": "普通快递几天到", "user_id": "shipping-user"},
    )
    data = response.raise_for_status().json()
    assert data["intent"] == "query"
    assert data["knowledge_used"]
    assert data["sources"][0]["title"] == "配送说明"
    assert "knowledge_search" in data["trace"]
    assert data["degraded"] is False
~~~

[热加载测试](../tests/test_shipping.py#L73) 会检查启用、禁用和角色匹配。接口测试还会检查 intent、sources、trace、degraded 以及是否发生意外建单。

### 6.3 信息不足和禁止编造

用“查一下我的物流”验证回复不会声称已经查到状态。若没有外部订单工具，答案至少应要求订单号或运单号。用“包裹显示签收但我没收到”验证它不会直接说已签收属实，应该说明需要订单号和人工核验。

### 6.4 评测集和回归集

[独立物流评测集](../evaluation/datasets/shipping.json) 包含 10 条意图和 10 组对话，其中 3 组为双轮。默认评测集继续用于检查原有功能。

示例对话如下。

~~~python
{
    "turns": ["我的包裹已经发货了", "怎么还看不到物流轨迹？"],
    "expected": ["订单号", "24"],
},
{
    "turns": ["我想改收货地址", "订单已经发出了"],
    "expected": ["发货前", "人工"],
},
{
    "turns": ["物流还没到", "我可以先申请退款吗？"],
    "expected": ["订单", "退款"],
}
~~~

demo 评测使用关键词判断，live 评测使用 LLM Judge。加入样例后要分别检查通过率、意图准确率、每轮 trace 和 degraded，不能只看总分。



<a id="measure"></a>

## 7. 改造前后怎样证明有效

### 7.1 基线记录

改造前保存以下结果。

- /skills 数量为 3。
- 三条物流基线的 source 分别是配送说明、订单查询和配送说明。
- 标准检索集和困难检索集指标。
- 全量测试 62 项通过。
- /eval/run demo 报告 8/8。

最新结果及逐轮证据见[实战报告](LEARNING_07_LOGISTICS_IMPLEMENTATION.md)。物流 Skill 已加载，原有账单、技术和账户回归继续通过。

### 7.2 同一批 demo 数据的结果

| 指标 | 改造前 | 改造后 | 结论 |
|---|---:|---:|---|
| 物流意图正确数 | 7/10 | 10/10 | 修复了 3 条识别缺口 |
| 物流目标来源全部进入前三 | 11/11 | 11/11 | 事后核对有知识依据的 11 轮 |
| 物流对话关键词 | 6/13 | 13/13 | 仍需人工核验语义 |
| 全量 pytest | 62 passed | 139 passed | Windows 和 WSL Ubuntu 各自通过 |
| 默认评测 | 8/8 | 8/8 | 原样例继续通过 |
| 物流对话降级数 | 0/13 | 0/13 | 独立运行，未注入故障 |

“物流回答更长”不是有效指标。应该优先证明来源正确、敏感信息边界正确、原有能力未退化。

### 7.3 发布门禁

结业改造至少经过以下门禁。

~~~powershell
.\.venv-win\Scripts\python.exe -X utf8 -m pytest -q --tb=short
.\.venv-win\Scripts\python.exe -X utf8 -m scripts.verify_shipping
.\.venv-win\Scripts\python.exe -X utf8 -m evaluation.retrieval
.\.venv-win\Scripts\python.exe -X utf8 -m evaluation.retrieval --challenge
docker compose --env-file .env.example -p echomindtest config --quiet
~~~

若改动了 Agent 路由，再运行包含复合问题、专属 Agent 失败降级和 Monitor 统计的专项测试。若只改了 Skill 和知识文档，也必须跑 HTTP 集成测试和 /eval/run。

<a id="defense"></a>

## 8. 十分钟项目答辩

### 8.1 第一分钟说清项目价值

EchoMind 是一个面向客服场景的后端与 Agent 编排系统。它把 HTTP 输入校验、意图识别、混合 RAG、动态 Skill、工单一致性、Redis 多层记忆、监控和离线评测串成一条可运行链路。我的结业改造选择物流支持，先复用现有 GeneralAgent 和 RAG，增加物流规则与回归样例，用最小改动完成业务闭环，再根据工具和权限复杂度决定是否拆 ShippingAgent。

### 8.2 第二到第四分钟画主链

~~~text
POST /chat
  → request_id 和 Pydantic 校验
  → ChatService._turn
  → priority_intent / MemoryManager
  → Pipeline.run
  → IntentRecognizer
  → MCPToolManager 查询改写、并行召回、去重和重排
  → KnowledgeBase 的 Chroma + FTS5
  → AgentOrchestrator 选择 Agent
  → ChatResponse sources、trace、degraded
  → SQLite 工单或 Redis 记忆写回
  → PerformanceMonitor 和 Prometheus
~~~

每画一个模块，都说出输入、输出和失败时的行为。不要只报组件名称。

### 8.3 第五到第七分钟演示物流改造

演示顺序建议固定。

1. 调用“普通快递几天到”，展示 intent、sources 和 trace。
2. 调用“发出以后多久能看到物流轨迹”，展示来源切换到订单查询。
3. 调用“查一下我的物流”，展示信息不足时不会虚构轨迹。
4. 调用“物流还没到，退款可以吗”，展示复合问题如何拆分或说明当前版本的处理边界。
5. 执行 /skills/reload，展示 Skill 摘要和错误为空。
6. 运行新增专项测试和 /eval/run，展示改造后的数据。

实际演示可对照[逐轮 demo 证据](evidence/shipping_before_after.json)和[外部模型实测报告](SHIPPING_LIVE_VALIDATION.md)。建议现场复盘第 11 轮的双 Agent 协作与第 13 轮的工单评测边界。承运商接入仍需另行实施。

### 8.4 第八到第十分钟回答风险和下一步

必须主动说出这些边界。

- 已实现知识问答、查件指导、签收争议处理和本地工单，仍未接入承运商或订单系统。
- 即使提供运单号，系统也只能提示用户使用承运商官方渠道核实。
- Compose 已传递主机白名单、请求大小限制和评测基线路径。live 仍需独立的模型和业务凭据。
- 当前 MCPToolManager 是进程内工具治理层，不是网络化 MCP Server。
- 进程内缓存、Agent 统计和评测锁在多副本环境需要分布式协调。
- LLM Judge 不能替代人工金标集，物流延迟和投诉场景应加入人工审核。

下一步可以按业务复杂度选择。

1. 接只读物流查询工具，输入订单号或运单号，返回脱敏状态和更新时间。
2. 按工具检查授权、超时和熔断。物流工具只接受服务端工作流授予的角色，跳过共享缓存和模型重排，还要分别核对订单归属和变更确认。见[调度入口](../mcp/tool_manager.py#L225)和[权限评测](PRIVACY_EVALUATION.md)。
3. 物流状态异常时创建带幂等键的人工工单。
4. 为每种物流状态建立金标集和线上告警。
5. 让 ShippingAgent 只处理物流领域，复合问题交给 Orchestrator 并行合并。

<a id="resume"></a>

## 9. 简历表达和自测

### 9.1 简历项目描述

可以这样写，前提是你只保留已经真实完成的部分。

> 设计并实现基于 FastAPI 的客服 Agent 后端，完成意图识别、混合检索、Skills 热加载、Redis 多层记忆、SQLite 工单、Prometheus 监控和离线评测。新增物流 Skill、改址追问和物流退款并行协作，固定 demo 用例意图正确数从 7/10 提升至 10/10，对话关键词命中从 6/13 提升至 13/13。完成跨平台 139 项测试和 Redis、Chroma 故障恢复演练。

数字对应固定回归样例。另一次真实模型实测的独立意图正确数为 9/10，重生成回答通过 8/13。面试时注明样本范围和评委局限，并说明尚未接入真实承运商。

### 9.2 面试自测

1. 当前项目为什么能回答物流问题，却没有 ShippingAgent？
2. 物流事实放在知识库，处理步骤放在 Skill，各自解决什么问题？
3. 为什么第一版不直接新增 IntentCategory.SHIPPING？
4. 哪些条件满足后才值得拆 ShippingAgent？
5. 没有订单号时，系统如何避免编造物流轨迹？
6. 物流和退款同时出现时，如何保留两个领域的来源？
7. 修改地址为什么既可能是 request，也可能仍由通用 Agent 处理？
8. 你会给物流工具设置什么超时、缓存和权限边界？
9. 如何证明物流改造没有破坏退款和技术场景？
10. 现有测试和 Docker 故障演练分别能证明什么，不能证明什么？

答题时至少引用一个真实文件、一个响应字段和一个测试命令。能够同时说明“怎么做、为什么这样做、怎样证明做对”，项目才具备面试答辩价值。

---

## 本讲结论

当前版本完成了物流 Skill、业务判断、检索主题、协作路由、评测和专项测试。是否需要独立的 ShippingAgent，可结合未来的承运商接口、授权模型和服务等级目标再决定。

**实战复盘**　阅读[物流支持实现与验证](LEARNING_07_LOGISTICS_IMPLEMENTATION.md)，按脚本重放配送、改址、签收争议、退款与工单闭环。
