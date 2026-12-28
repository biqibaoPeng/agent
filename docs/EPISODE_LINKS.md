# 从本人记录沿实体补齐历史证据

## 在写候选代码之前确定的验收方法

基线为 [588f3f7](https://github.com/biqibaoPeng/agent/commit/588f3f7f84a5484cca572feb26e335a49f9ec72e)，保留按日期和字段选最近记录的 temporal。上一版[记忆评测](MEMORY_EVALUATION.md)中，MemoryAgentBench 的 400 道多跳题只有 30 题在前三条记录中出现答案，6k 的十道固定 Live 阅读题全错。单跳前三条已经达到 395/400。对新方案有两个独立要求，能补足相关记录，也要控制补错记录的风险。

思路来自 [SiReRAG，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f9668d223e713943634dce9c66e8f2c1-Abstract-Conference.html) 的相似性检索和相关性检索分工。项目已在[跨文档实验](RELATED_RETRIEVAL.md)中固定了[作者源码和公开数据](https://github.com/SalesforceAIResearch/SiReRAG/tree/70c9434776ca0eaac17590285285c26313817365)。本轮把实体连接的思路用在个人历史，使用原始句子，控制扩展次数和证据数，不训练新模型。没有复现论文的整棵摘要树。

- 使用 [MemoryAgentBench，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/fd1eff9dd295df50a41f2521942fa31d-Paper-Conference.pdf) [冲突更新集](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/tree/7ea066982b140a19337e17e60d45d4076e042faf/data)和[作者评分代码](https://github.com/HUST-AI-HYZ/MemoryAgentBench/tree/477003a471ba343a0ca54058c5dff2545656aae0)。6k 的 200 题只用于开发。冻结代码后一次评估 32k、64k、262k 的 600 题，逐长度报告。历史版本已经测过这些数据，存在跨长度重复题。另报排除 6k 同文本且其余长度只保留第一次出现的结果。都属于迁移回归，不能称为全新盲测。
- 先验证原有 MiniLM 前 24 条及 temporal 原有前三条。候选只允许以问题与本历史中的记录为输入，沿出现于已有记录的实体做有上限的同用户查询。不得读取测试标签、题型、分组或答案来选择策略。索引成本与返回给阅读器的证据成本分开。各组最多三条原始记录，每条保留更新序号。另做只在 24 条内部找关联的消融，检查额外索引的价值。
- 主检索指标为迁移集 300 道多跳题中，前三条任一条命中作者归一化答案子串的题数，目标比 temporal 增加至少 15 个百分点、配对双侧精确 McNemar p < 0.05。对单跳的首条和前三条分别要求下降不超过 2 个百分点。另用原 500 道 LongMemEval 做回归，记录证据改变情况和会话召回。这些数无法替代实际阅读正确率。
- 冻结后每个迁移长度按问题文本 SHA-256 升序选 20 道多跳和 5 道单跳，共 75 道，同文本只选一次并排除 6k 重复。比较时间组和连接组，用同一提示、相同模型和调用参数，按题交替先后，保留失败。Live 由项目已配置的 Responses 网关执行。以作者归一化 exact_match 为主，另报 substring_exact_match、UNKNOWN、错误、请求量、token 和延迟。要求 60 道多跳题至少净增 9 道精确匹配且双侧精确 McNemar p < 0.05。保留原 6k 每十题第一题的 20 题作开发对照，单独列示。
- 项目接入要能单独关闭。个人资料仅用于已认证用户的明确只读问题。优先验证跨账号隔离、越权拒绝、冲突与空值、过期记录、伪造指令、需要回退的模糊请求和查询失败。不能基于关系推断业务权限或自动执行工具。补充中文真实 /chat 测试，区分合成样本与公开英文样本。现有 30 题和物流回归不能退步。
