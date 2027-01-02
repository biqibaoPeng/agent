# 第五讲　Redis、个人记忆和多跳推理

**思考题**　用户上周说偏好邮件通知，昨天改成短信，今天问“我最新选的是什么”。如果系统只返回语义最相似的一条旧记录，回答很可能自信地过期。还需要知道说话者、更新时间、字段、冲突与原文依据。

## 1　先找出每种状态的所有者

| 状态 | 键或作用域 | 主要用途 |
| --- | --- | --- |
| 最近消息 | 用户和会话组成的键 | 保留当前会话中精确的上下文 |
| 会话摘要 | 与工作记忆配套的摘要键 | 压缩更早的消息，控制输入长度 |
| 情景记忆 | Chroma 中按用户过滤的历史记录 | 在同一用户的不同会话之间寻找过去的事实 |
| 用户画像 | 按用户生成存储编号，默认关闭 | 仅向合适的流程提供表达偏好 |
| 公共知识库 | 各业务领域的共享资料 | 回答政策、流程，不能拿个人记录冒充公司政策 |

打开 [MemoryManager](../../echomind/memory/manager.py) 和 [Message、MemoryContext、WorkingState](../../echomind/memory/models.py)。工作记忆键对 `[user, conv]` 序列化后取摘要，带模式前缀，避免直接拼接时的分隔符歧义。真正的身份隔离依赖认证、过滤和归属复核。键摘要本身不能替代授权。

## 2　读取在前，筛选在后

1. [ChatService._turn](../../echomind/application/chat.py) 优先判断查单、升级等无需普通历史的路径。处理一般对话时调用 `get_context`。
2. `get_context` 并发读取当前会话快照和相关情景，按需读取画像。`_search_episodic` 将当前 `user_id` 放进 Chroma 过滤条件，再核对结果元数据。[episode_ranking.py](../../echomind/memory/episode_ranking.py) 的时间策略通常从最多 24 条候选中选至多 3 条，考虑问题指向的日期、事实字段和更新顺序。
3. `_attach_history` 决定下游可见内容。受限路径使用 [privacy.scoped_history 和 display_preferences](../../echomind/memory/privacy.py)，普通政策查询尽量不带无关个人信息。专门的私有回忆走 [personal_recall.records](../../echomind/memory/personal_recall.py)，把历史当待核实的数据。
4. 记忆不可用和没有符合条件的记录含义不同。前者不能据此断言用户从没提过。已进入只读回忆的请求即使模型失败也不应自动创建工单。

历史[隐私评测](../evidence/privacy/privacy.json)中，24 题两组事实和来源均正确，无关标记进入模型请求的累计次数 96 → 0。两组最终用户可见回复中的无关标记都是 0，因此改进发生在出站上下文。这批合成标记测试不能证明所有敏感内容都能被识别。

## 3　多跳为什么只靠相似度不够

用一个教学例子理解关系路径。第一条“我负责的项目是青岚”，第二条“青岚的交接人是周宁”，第三条“周宁负责南区”，第四条“南区值班日是周五”。用户问“我项目交接人负责的区域哪天值班”。第四条只和上一条共享“南区”，与原查询直接相似度可能很低。

[episode_subjects.py](../../echomind/memory/episode_subjects.py) 识别问题目标，[episode_links.py](../../echomind/memory/episode_links.py) 处理主体与关系，[episode_paths.path_selection](../../echomind/memory/episode_paths.py) 从锚点做有界查找。每一步使用上一步的实体缩小范围，检查主体、字段及歧义，必要时最多取 4 条事实，最多 4 次查找。多义或冲突无法消解时停止，不能用猜测把链补上。结构明确的历史查询另有精确路径。示例只说明依赖关系，能否被当前解析规则覆盖应单独测试。

启用条件是 Live、时间策略、已核验证据、非访客、明确个人问题，以及 `ECHOMIND_MEMORY_LINKS=true` 等。默认关闭关系查找。业务政策问题、绑定中的物流流程等不会因为出现“我”就自动启用它。

[recall_reader.read](../../echomind/memory/recall_reader.py) 在原有时间预算内做只读阅读。[checked_answer](../../echomind/memory/personal_recall.py) 检查序号、引用是否来自对应记录、回答是否确实是目标字段。裸引句缺少结构、部分暂时性网络错误或超时可以在余量允许时再试一次。带有错误引用的结构化结果不能靠重试偷偷换成正确答案。

## 4　两台服务同时写入同一会话

在 `add_turn → _append → _commit_redis` 设置断点，想象两个进程都读到 14 条消息。各自再写一轮都会触发压缩。如果把本地快照整体写回，后写者可能覆盖先写者的消息。

- 每条 `Message` 有唯一 `message_id`。即使两条消息时间戳完全相同也能区分。`_unacknowledged` 用已存编号寻找待补交前缀的边界，处理服务端写入成功但客户端没有收到确认的情况。
- 使用 `WATCH` 监听消息和摘要两个键，重新读取状态。需要模型摘要时先在事务外准备，再检查待压缩前缀仍然匹配。发生冲突重新读取，避免把旧摘要套到新状态上。
- `MULTI/EXEC` 提交追加、裁剪和 TTL 更新。默认 TTL 为 86,400 秒，工作窗口上限 20 条消息。允许压缩且达到 16 条消息时通常留下最近 6 条，将更早内容合并为摘要。此处计数单位是消息，一轮用户加助手是两条。
- Redis 出错时保留有上限的本地快照与待同步项，并标记降级。每个进程最多保留 512 个本地会话。进程退出、容量淘汰和长时间故障仍会造成风险。它没有提供跨进程的持久消息队列。

[SummaryBudget.for_request](../../echomind/memory/summary_budget.py) 为写入保留 `min(5 秒, 总预算 / 5)`，冲突重试共用同一截止时间。对于特定偏好表达可走规则处理，其他对话在必要时生成摘要，超时退回截取内容。历史 24 组定向业务样本中，摘要请求 24 → 16，输入 token 7,881 → 4,432，但八轮写入 P95 由 4.448 秒升到 13.535 秒。718 个公开长窗口的请求次数保持 718。不能把定向样本的节省外推到所有会话。

## 5　实验怎么解释

[MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) 的公开样本采用证据选择与 Live 阅读分阶段检查。最初 60 道多跳题答错的 30 道中，29 道输入证据没有覆盖答案，1 道有证据但阅读器返回未知。因此优先修复证据选择和预算。评测记录见[主阅读实验](../evidence/memory/path_reader.json)、[补测](../evidence/memory/path_followup.json)和[追加样本](../evidence/memory/path_transfer.json)。

| 同题比较 | 基线 | 改后 | 可以怎样解释 |
| --- | ---: | ---: | --- |
| 主多跳题 | 30/60 | 40/60 | 整体策略净增 10 题，增加 16.67 个百分点 |
| 保持三条证据预算 | 30/60 | 32/60 | 同预算只净增 2 题，不能全归功于排序算法 |
| 单跳对照 | 14/15 | 15/15 | 没观察到明显退步，样本少 |
| 变化输入与传输失败补测 | 31/60 | 43/60 | 单独报告，不覆盖主实验 |
| 同源未重叠的追加样本 | 13/30 | 16/30 | 增加 3 题，配对 p=0.25，证据有限 |

业务记忆服务的固定 50 题严格通过从 34 提至 50。它经过反复定位与修复，属于工程回归集。公开多跳问题仍然有 20/60 未通过，两项结果分别回答可靠性和泛化问题。论文借鉴范围见[参考资料](../REFERENCES.md)。

```shell
python -m pytest -q tests/memory tests/benchmarks/test_episode_path_results.py tests/benchmarks/test_lightmem_archive.py
python -m benchmarks memory multihop privacy
```

**练习**　读 [test_memory_writes.py](../../tests/memory/test_memory_writes.py) 和 [test_episode_paths.py](../../tests/memory/test_episode_paths.py)。分别找到冲突、同时间戳、链路中断和错误主体对应的断言。口述为什么进程内异步锁与 Redis 乐观事务各自有不可替代的作用。

[上一讲](04-retrieval.md) · [下一讲　物流和工单](06-support.md)
