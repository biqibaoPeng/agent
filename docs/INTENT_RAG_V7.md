# EchoMind 第七轮检索优化与公开评测

**FiQA 的 648 道测试题中，V7 开启 Live 列表重排后，首位净多命中 115 题，前十净多命中 62 题。** 最大的收益来自让模型比较更多已召回的答案。代价是检索工具的中位耗时达到 5.26 秒。默认的本地问答路径只多命中 11 道首位，首轮检索中位耗时从 188.12 ms 降至 170.04 ms。中文商品库在预留的 800 题里没有观察到提升。

## 先看主结果

| FiQA 测试集，648 题 | Hit@1 | Hit@10 | 宏平均 Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| V6 同批实跑 | 49.23%（319） | 75.31%（488） | 55.82% | 0.49085 | 0.57618 |
| V7 本地 | 50.93%（330） | 76.39%（495） | 56.99% | 0.50380 | 0.59249 |
| V7 Live 原始投票，保留失败回退 | 66.98%（434） | 84.88%（550） | 69.01% | 0.65109 | 0.73178 |
| **V7 Live 实际返回** | **66.98%（434）** | **84.88%（550）** | **69.25%** | **0.65154** | **0.73180** |

以上数值按未四舍五入的分数计算差值。V6 和 V7 本地均用原问题检索。Live 组再通过实际工具发起列表排序。单看 V7 本地到 Live，Hit@1 又提高了 16.05 个百分点，Hit@10 提高了 8.49 个百分点。因此不能把 Live 的效果写成默认本地模型的能力。

| 从 V6 到 V7 Live | 绝对变化 | 配对 95% 区间 | 逐题变化 |
|---|---:|---:|---|
| Hit@1 | +17.75 个百分点 | +14.04～+21.60 个百分点 | 纠正 145 题，退步 30 题，p = 2.76 × 10⁻¹⁹ |
| Hit@10 | +9.57 个百分点 | +7.25～+12.04 个百分点 | 纠正 66 题，退步 4 题，p = 1.65 × 10⁻¹⁵ |
| Recall@10 | +13.44 个百分点 | +11.44～+15.49 个百分点 | 前十命中的标注来源总数 859→1,127 |
| nDCG@10 | +0.16069 | +0.14013～+0.18226 | 相关资料的位置和覆盖同时改善 |

**首位提升来自两条路径。** 145 道纠正题中，109 道原本就在第 2～10 位，36 道原本连前十都没有进入。30 道失去首位的题仍在前十。扣除退步，最终 434 道首位命中，116 道只在第 2～10 位命中，98 道仍未命中前十。

**纯本地收益较小。** 首位纠正 16 题、退步 5 题，提升 1.70 个百分点，配对区间为 +0.31～+3.09 个百分点，p = 0.0266。前十纠正 15 题、退步 8 题，净增 1.08 个百分点，区间为 −0.31～+2.47 个百分点，p = 0.2100。不能宣称本地前十有显著提升。宏召回提高 1.17 个百分点，nDCG 增加 0.01295。

| 按标注来源数拆分 | 题数 | V6 → 本地 → Live 首位命中 | V6 → 本地 → Live 前十命中 |
|---|---:|---:|---:|
| 只有 1 篇 | 220 | 86 → 84 → 119 | 145 → 143 → 164 |
| 有多篇 | 428 | 233 → 246 → 315 | 343 → 352 → 386 |

纯本地在单一标注组各少 2 题，增益集中在多篇相关资料的问题。Live 在这两组上都改善了首位与前十。保护本地前两名的规则单独回放时，首位不变，前十挽回 4 题又丢掉 4 题，宏召回增加 0.25 个百分点，配对区间包含 0。该规则约束了长列表的结果组成，没有证据表明它贡献了整体命中率提升。

## 成本与服务延迟

- 648 题中，647 题发起列表请求，643 题通过了模型结果校验，4 题在约 18 秒后回退本地。题号 2398 只有两个英文单词，保留原路径。所有失败和未触发题目都进入指标。
- 成功返回用量的 643 个请求共报告 3,482,242 个输入 token 和 92,647 个输出 token。每次成功调用平均约 5,416 个输入 token。这里不含回答生成、开发阶段试验和没有用量回执的请求。
- Live 组对 647 次实际排序计时。工具前置检索 P50 为 322.83 ms，等待列表模型的 P50 为 4.99 秒，合计实测 P50 为 5.26 秒，P95 为 8.52 秒。19 次超过 10 秒。使用 4 路任务并发，GPU 阶段串行，工具计时从取得本地执行锁开始。各阶段的分位数不能相加。此处没有统计意图识别和最终回答耗时。
- 本地速度单独做了同机配对实验，首轮 648 题有 551 题更快，平均每题少 20.46 ms，配对 95% 区间为少 16.31～24.84 ms。首轮 P50 降低 9.61%。Live 与本地测量的并发、计时边界和请求次数不同，不能通过两列相减来推断整条链路的耗时变化。

### 每题都给一次模型调用，列表重排还有效吗

原方案可用同一模型生成 3 条改写，与原问题一起检索，合并后交给 BGE。[这份对照](evidence/rag/v7/rewrite.json)重新跑了旧版的实际工具流程，与列表重排使用相同的 648 个问题、网关、模型、切分和指标。按每题至多一次额外生成请求对照，两边的输入长度和调用成本不同。

| 指标 | 旧版 Live 改写 | V7 Live 列表重排 | 变化 | 配对 95% 区间 |
|---|---:|---:|---:|---:|
| Hit@1 | 330/648（50.93%） | 434/648（66.98%） | +16.05 个百分点 | +12.35～+19.91 |
| Hit@10 | 489/648（75.46%） | 550/648（84.88%） | +9.41 个百分点 | +6.79～+12.04 |
| Recall@10 | 55.75% | 69.25% | +13.50 个百分点 | +11.16～+15.86 |
| nDCG@10 | 0.49568 | 0.65154 | +0.15586 | +0.13360～+0.17847 |
| 工具 P50 / P95 | 4.49 / 8.02 秒 | 5.26 / 8.52 秒 | 中位数增加约 0.77 秒 | 两轮分时测量 |

首位纠正 139 题、退步 35 题，p = 7.17 × 10⁻¹⁶。前十纠正 71 题、退步 10 题，p = 1.80 × 10⁻¹²。这个对照能说明相同调用次数上限下，整体新方案比旧版生成改写更有效。两边的本地候选构造也有差异，若要单看列表重排的增量，应对照主表中的 V7 本地与 V7 Live。

旧版发出 648 次请求，641 次改写完成，共报告 894,151 个输入 token、56,074 个输出 token。7 次网关失败都保留原问题检索。新版有用量回执的输入总量约为旧版的 3.89 倍。旧版计时为改写与本地检索之和，剔除等待本地执行锁的时间。两轮运行时网关负载可能不同。

**异常会不会放大差距？** 旧版 648 题均成功合并、重排并返回 10 篇。日志出现 8 次并发分支 `KeyError`，可定位到 7 个四题批次，按从 1 开始的执行序号，批次末位为 88、204、228、400、432、536、628。没有将这些题删除。做一次对新版最不利的敏感性分析，将这 28 题与 7 道改写失败题全部算作旧版命中，把新版 4 道超时与 1 道未触发全部算作未命中。首位仍为 343 对 432，前十为 498 对 547，分别相差 13.73 和 7.56 个百分点。这是针对已知故障的保守估计，不能当作修复后重新调用模型的实测值。

运行 `python -m scripts.audit_answer_changes --rewrite-batches 88 204 228 400 432 432 536 628` 可以复算这一情形。含两次异常的同一批只计算一次。

### 独立进程复测本地检索

两套公开数据均从新进程重开索引，每题仍交替运行旧版与新版。表内单位为 ms，列中箭头表示同一轮的 V6 到 V7 本地。

| 样本 | 首轮 P50 | 复测 P50 | 首轮 P95 | 复测 P95 |
|---|---:|---:|---:|---:|
| FiQA 648 题 | 188.12 → 170.04 | 182.61 → 163.97 | 410.27 → 343.83 | 224.02 → 197.53 |
| 中文商品 1,000 题 | 61.96 → 62.12 | 67.83 → 68.00 | 77.13 → 78.34 | 88.94 → 89.31 |

FiQA 复测中有 556 题更快，P50 降低 10.21%，平均每题少 16.90 ms，配对 95% 区间为少 15.66～18.13 ms。两轮尾延迟差异较大，不能将某一次 P95 当作线上承诺。V6 和 V7 两边的 648 题本地前十顺序与首轮各自完全一致。题号 8271 的扩展列表从第 36 位起有变化，48 项中换了一项。本地前十没有受影响。由于模型的一次投票依赖整份候选文本和顺序，复测没有把首轮投票直接套在变化后的名单上。

商品库复测的 1,000 题，两边的前十顺序都与首轮一致。平均用时增加 0.14 ms，95% 区间为 −0.28～+0.56 ms。两轮都没有证据说明商品库检索提速。

[复测记录](evidence/rag/v7/repeat.json)保存首轮摘要指纹、复测时延、所有变化行和复测摘要指纹。[复核脚本](../scripts/verify_rag_repeat.py)逐题还原并校验，包括变化的候选列表。

### 能不能直接缩短模型等待时间

用已保存的逐题耗时做一次离线回放。假设等待超过给定时间就立即使用本地答案，排序前的本地耗时保持不变。请求仍然已经发出，不假设任何退款。下面两行回放不等同于重新发起请求，也没有修改线上超时配置。

| 模型等待策略 | 额外回退 | 工具 P95 | 首位命中 | 前十命中 | 宏召回 |
|---|---:|---:|---:|---:|---:|
| 18 秒，实际测量 | 0 | 8.52 秒 | 434 | 550 | 69.25% |
| 8 秒，离线回放 | 34 | 8.18 秒 | 433 | 548 | 68.66% |
| 5 秒，离线回放 | 317 | 5.50 秒 | 382 | 518 | 63.50% |

直接压到 5 秒会让 317 次原本有效的投票变成回退，损失 52 道首位命中。8 秒的质量损失小得多，但 P95 也仅减少约 0.34 秒。因此本轮没有通过缩短超时来改善延迟报表。运行 `python -m scripts.audit_answer_changes --wait-ms 5000` 可复算。

## 为什么第一条容易错，前十也会漏

[FiQA 测试集](https://huggingface.co/datasets/BeIR/fiqa)有 648 道英文金融问答题，面对 57,638 条原始记录（其中 38 条空文本）。项目的 V2 分块产生 65,439 个检索片段，评分前会还原到原文档 ID。标注共 1,706 个，其中 220 道题只有一个相关来源，428 道有多个。只要前十有一篇相关文档，Hit@10 就记作 1。例如一题有 4 篇相关文档，检索到 1 篇，则这题的 Recall@10 只有 25%。表格中 Recall 按题平均，不能直接用命中文档总数除以 1,706。nDCG@10 同时考虑覆盖和位置，越靠前的相关文档贡献越大。

把 V6 的 329 次首位失败按最后还能找到标注资料的阶段拆开，每题只计一次。

| 失败发生在哪里 | 题数 | 如何判断 | 设计选择 |
|---|---:|---|---|
| 排在第 2～10 位 | 169 | 前十有相关文档，但第一篇不相关 | 结合问题所问的角色、限制和具体场景重新比较候选 |
| 没有召回 | 58 | 稠密与关键词结果的并集里没有标注文档 | 用问题专用指令改进向量查询 |
| 被过滤 | 9 | 召回中有，词面条件过滤后消失 | 有词面支持时补充相近的语义候选，保留业务约束 |
| 在交叉编码前被截掉 | 77 | 过滤后还有，进入 BGE 的短名单中没有 | 同一来源只占一个名额，Live 扩展到 48 个候选 |
| 重排后掉出前十 | 16 | BGE 打过分，最终前十没有 | 调整语义先验，并检查保留本地高分项有没有用 |

前十漏掉的 160 题中，135 题出在初召回或送入交叉编码器之前的截断。只把原前十重新排列，最多能改第一名，对这 160 道题的 Hit@10 没有帮助。问答标题还会省略条件，有些相关回答只写了类似“这三种情况都可以”的短句。即使换更强的重排器也无法从缺失的上下文推断出唯一出处。这里的失败指公开标注未命中，未标注的结果仍可能对用户有帮助。

### 继续加大重排模型还有多少空间

从[本轮存档](evidence/rag/v7/fiqa.json)截取同一份候选列表的不同长度，假设能提前知道哪些文档相关并把它们全部往前放，每题仍只允许返回 10 篇。对未触发列表排序的那道短标题题，保留它的本地前十。下表只分析上限，不代表又发了四轮模型请求。

| 可供重排的候选数 | 至少包含一篇标注的题数 | Hit@10 上限 | 宏平均 Recall@10 上限 |
|---|---:|---:|---:|
| 10 | 495 | 76.39% | 56.99% |
| 16 | 512 | 79.01% | 60.77% |
| 32 | 543 | 83.80% | 67.69% |
| 48 | 567 | 87.50% | 72.79% |

多看 38 篇候选，新增了 72 道有机会挽救的问题。即使这 72 题全部找回，仍有 81 题不在可用候选里，其中 55 题未进入初次召回，25 题在扩展列表之外，1 题因只有两个英文单词而走了原路径。进入可选列表的 567 题中仍有 17 题未排入前十。继续优化要优先处理这两类。如果要在简历中声称达到更高的召回，必须在真实检索上重新验证，不能把本表的理论上限当成实测。

## 从请求入口到回答的执行顺序

1. [应用装配](../api/service.py)在启动时读取 [Settings](../core/settings.py)。[open_passages](../mcp/passage_layout.py) 先检查已经部署的 Chroma 集合。只有 V2 长文索引进入新路径。已存在的 V1 集合不会自动改分块或换 ID。已有 V2 可以直接更换排序设置。
2. [工具管理器](../mcp/tool_manager.py)先验证工具是否允许访问，再用 `answer_mode` 判断是否适用。要求启用领域优化、已有本地重排器，且至少有 512 个分块。问题需含足够的拉丁字母单词和实义词。中文、已识别的服务政策、常见长数字编号和网址等走旧路径。这里用的是启发式筛选，不能当成完整语言识别或敏感信息检测。
3. [问题检索](../mcp/answer_retrieval.py)用通用检索指令和“为这个具体问题找直接回答”指令，将原问题批量编码一次。计算 `normalize((普通向量 + 问答向量) / 2 − 0.2 × 语料中心)`。中心来自按存储顺序取出的至多 1,024 个分块，在进程内缓存。样本未满时，入库后样本数变化会触发重算。文档向量、距离函数和索引不变。
4. Chroma 余弦检索与 BM25 在评测所用的 `k=10` 下各取最多 100 条。先保留词面命中。查询有至少 3 个有效词且已有被接受的向量候选时，再允许补回余弦相似度至少 0.805、距最佳候选不超过 0.060 的近邻。保留实际余弦分差，加入相对词法分和标题命中的小权重，同一来源只留最高分片段。工具层仍按原问题检查候选的业务操作约束。
5. 本地路径使用 BGE 逐对打分。评测的前十请求把打分量从每题 20 个降到通常 16 个，聊天取前三时通常打分 12 个。融合时用 `cross_rank` 的 `prior=33` 保留更多初排信息。触发新路径时只查原问题，不额外调用模型生成改写。
6. 显式开启 Live 后，[列表重排](../mcp/answer_ranking.py)把本地高分结果放在前面，再从同一批初排中补到最多 48 篇。模型只看到问题和编号对应的正文，每篇最多 560 个字符。模型只能返回不重复、无越界的整数列表，输出不会拼进资料。请求前十时保留模型前八位，再优先补入尚未出现的本地前两名，并按模型排序填满余位。聊天只取前三，不使用这条保护规则。列表超时上限为 18 秒，如有更早的可选截止时间则取较早者。无效输出、网络错误和超时均回到本地结果。调用者取消任务仍会向上抛出。
7. [检索接口](../api/main.py)返回按最终顺序排列的结果。使用新路径时可见 `answer_ranking`，值为 `local`、`live` 或 `fallback`。缺少该字段时不能推断模型已重排。Live 返回的 `score` 为初排分，应用应保留列表顺序。`/chat` 使用前三篇，`trace` 记录对应的 `answer_ranking_*`。最后由 [GeneralAgent](../agents/agent_orchestrator.py) 生成回答并执行[引文核验](../core/evidence.py)。即使资料已经进入前三，模型也可能认为证据不足。

列表比较借鉴了 SIGIR 2025 的 [RankLLM 论文](https://zijianchen.ca/publications/rankllm_SIGIR2025.pdf)及[作者公开实现](https://github.com/castorini/rank_llm)。本项目自行实现候选构造、单次受限投票、位置保护和超时回退。参数与效果属于 EchoMind 的实验，不能直接对照论文排行榜。

## 检索改善有没有传递到真实回答

从同一批 FiQA 测试题按题号哈希固定抽取 100 题。样本沿用 V6 的选择规则，包含在 648 题中。重新用 `top_k=3` 调用实际工具，两侧轮换先后。V6 输入原问题，不触发改写。V7 重新发送列表请求。两边都由同一个 [GeneralAgent](../agents/agent_orchestrator.py) 读取实际返回的前三篇并执行引文核验。题目已指定为问答，以便隔离意图分类影响。完整输入由[验证脚本](../scripts/verify_answer_reader.py)从公共分块重建核对。

| 100 题同题对照 | V6 原问题 | V7 Live | 纠正 / 退步 | 配对 p 值 |
|---|---:|---:|---:|---:|
| 第一篇为标注相关资料 | 44 | 71 | 30 / 3 | 0.0000014 |
| 前三篇至少含一篇相关资料 | 64 | 81 | 19 / 2 | 0.00022 |
| **最终回答引用了标注相关资料** | **47** | **64** | **22 / 5** | **0.00151** |

最后一项要求模型引用的文段能在所给候选中核验，且对应文档 ID 在公开相关性标注中。两侧都命中 42 题，都未命中 31 题。V7 被判定有有效引文的是 80 题，其中 16 题只引用了未标注的文档，不能将这 80 题全部记成相关命中。V6 同轮为 47 题，V6 历史运行曾有 48 题，报告使用同轮数值。

**还有 36 题没有引用标注来源**。其中 19 题的前三篇没有标注资料。另 17 题已经有资料，其中 10 题返回证据不足，6 题只引用其他未标注文档，1 题引文校验失败。上一版有相关资料却没引用的同样是 17 题。下一步可以单独检查片段边界和引文选择。这个实验没有给每条金融回答做事实审查，64% 不能作为最终答案准确率。

[逐题结果](evidence/rag/v7/citations.json)包含 100 次新列表调用和两侧各 100 次回答调用，300 次均完成。V6 回答输入 104,566 token、输出 20,604。V7 回答输入 101,117、输出 22,428。新版另付出列表输入 544,080、输出 14,301 token。

## 面试时怎样复盘一条失败请求

用同一批公开题号追踪第一篇相关文档的名次。表中“无”表示该列表中没有标注文档。候选列是实际发给模型的 48 项列表，模型列是没有使用本地前两名保护时的原始投票，最后一列才是接口最终顺序。

| 题号与问题简述 | V6 前十 | 本地前十 | 候选 | 模型前十 | 最终前十 | 解释 |
|---|---:|---:|---:|---:|---:|---|
| 849 报销超过实际支出 | 6 | 9 | 9 | 1 | 1 | 正确资料一直存在，列表比较修正排序 |
| 6901 备兑期权交易的经纪商行为 | 无 | 无 | 30 | 1 | 1 | 两个标注来源最初都被召回，也都在 BGE 前被截掉，扩大候选后有机会恢复 |
| 34 企业关闭后的账户转移 | 无 | 无 | 无 | 无 | 无 | 初召回就没有相关文档，重排无法补救 |
| 1198 重新认定用工关系的影响 | 1 | 1 | 1 | 10 | 9 | 模型把原来正确的首条降了名次 |
| 3830 跨境转款购买房产 | 1 | 1 | 1 | 无 | 9 | 保护规则救回了前十命中，没救回首位 |
| 5741 学习股票投资 | 无 | 无 | 47 | 10 | 无 | 保护规则填入本地结果，挤掉了模型选中的相关文档 |

可直接运行 `python -m scripts.audit_answer_changes --question-id 6901`。它从已保存的文档 ID、模型位置和题目标注复算各阶段名次。返回 `null` 代表该阶段没有命中。这个回放不会发起模型调用。

## 中文商品库的独立结论

[MTEB EcomRetrieval](https://huggingface.co/datasets/mteb/EcomRetrieval) 使用 100,902 篇商品资料与完整的 1,000 道开发题。每题只有一个标注商品，Hit@10 与 Recall@10 相等。一个品类下有大量近似商品，未命中唯一标注可能意味着型号、规格或品牌错误，也可能是其他合理候选没有被标注。CoROM 还存在同源训练背景。这个评测不能直接代表购买转化或用户满意度。

| 1,000 题 | Hit@1 | Hit@10 | nDCG@10 | P50 / ms | P95 / ms |
|---|---:|---:|---:|---:|---:|
| V6 | 568 / 1,000 | 851 / 1,000 | 0.70822 | 61.96 | 77.13 |
| V7 | 569 / 1,000 | 852 / 1,000 | 0.70922 | 62.12 | 78.34 |

V6 首位落空的 432 题中，283 题已经在第 2～10 名。前十没命中的另 149 题可分为 68 题没召回、15 题被过滤、9 题未送入交叉编码器、57 题打过分但落在十名以外。平均耗时变化 +0.27 ms，配对 95% 区间为 −0.014～+0.560 ms，无法据此证明提速。

对原始公开文本再做一项诊断。把查询和商品标题做 NFKC 规范化、统一大小写并去掉标点与空白后，1,000 道题只有 7 道能在标注标题中完整连续找到原查询。将字符串拆成相邻两个字符组成的集合后，V6 中有 86 道题的查询与标注标题没有共同的双字符组合。这 86 题仅 10 题首位命中、25 题前十命中。其余 914 题分别为 558 和 826。换言之，149 道前十漏检中有 61 道没有一个共同的双字符组合。

在 283 道正确商品排在第 2～10 位的问题中，有 231 道的第一名与查询重合的双字符组合数量不低于标注商品。单纯提高字面重合度的权重很难区分这些候选。这是对既有结果的描述，无法据此证明某个特征导致了错误。准备好公开语料后，可用 `python -m scripts.audit_answer_changes --catalog-overlap` 核对，无需模型请求。

[型号匹配](../mcp/catalog_identifiers.py)修复了一种具体错误。比如查询 `superb工具`，标题把品牌写成了 `SUPER-B`，原先只要搜到通用“工具”就不再补查。现在会把带分隔符的连续完整标识归一化，同时核对完整中文品类，只在候选里有唯一明确匹配时置顶。不同型号、多个同品牌候选和业务政策继续按已有路径处理。标识规范和二次候选上限见[代码](../mcp/catalog_recall.py)。

新增的 1 题来自选型使用的 200 题。在剩余的 800 题中，首位两侧均为 445/800，前十均为 677/800。**这是一处可复现的匹配修复，尚无商品集整体提升的证据。** 开发阶段还试了商品标题特征、基于 [Multi-CPR 公开训练语料](https://github.com/Alibaba-NLP/Multi-CPR) 的难负例训练，以及小规模模型重排。它们没有在选型样本上同时改善首位和前十，均未接入默认服务。

## 评测设计与可复核范围

- **对照组**以 [V6 快照](https://github.com/biqibaoPeng/agent/commit/0cf217ddfe1f252217506c51bd8a68d38e3ab332)为起点。两侧都用当前进程中的同一份文章、向量索引和权重。V6 跑原来的 `WindowKnowledgeBase` 或 `ProductKnowledgeBase`，V7 跑新实现。每题交替执行先后顺序，预热后记录 `kb.search(query, 10)` 的整段耗时，包含查询编码、召回、过滤和本地重排。没有把构建索引、意图识别、对话生成或外部 API 时间算进这列。
- **数据边界**　FiQA 开发集 500 题用于选择参数，V6 到 V7 本地首位 256→266，前十 380→389，宏召回 56.67%→58.79%，P50 为 183.21→164.63 ms。FiQA 测试集全量 648 题用于最终对照。该公开划分在项目历次迭代中已多次评估，不能当成首次盲测。检索、投票和回答均不读取相关性标注。标签只传给计分和验证逻辑。
- **真实调用**　[Live 评测](../evaluation/answer_live.py)从每道题重新执行已经注册的 `knowledge_search`，核对发送给服务商的问题、候选顺序与分块原文是否与同批本地实验一致。候选不足两项或不满足启用条件时无需列表请求。主表的 V6 和 V7 本地均以原问题直接检索。另行执行的[旧版改写对照](../scripts/check_answer_rewrite.py)对每题调用一次相同网关，分别记录改写和检索耗时。不能把这组结果当作旧版默认聊天服务与新版全栈的 A/B 测试。真实调用使用配置的 OpenAI Responses 兼容端点，返回名 `gpt-6.1-sol`。
- **统计方法**　以问题为单位做 10,000 次配对 bootstrap 获得 95% 区间。对首位和前十命中按从错到对、从对到错的题数做双侧精确 McNemar 检验。区间刻画同一次测量的问题抽样波动，不包含重新请求模型的随机性。多指标探索未做多重比较校正。两种付费方案各有一轮全量测量，模型升级、负载和重复请求都可能改变结果。
- **版本对应**　[原始检索记录](evidence/rag/v7/fiqa.json)保留了题号、相关文档 ID、排名、分阶段计数、候选编号、时延和源码摘要。[Live 记录](evidence/rag/v7/fiqa_live.json)加上匿名编号排列、调用状态和时间。[审计工具](../scripts/audit_answer_changes.py)核对请求来源和指标。延续 V6 的检查通过[历史指纹](../scripts/verify_v6_archive.py)校验，V7 的测量版本单独保留。存档省略了密钥、客户文本、回答全文和公共语料正文。

## 业务与工程回归

### 首轮真实模型接口（fd31273）

| 检查 | 样本与结果 | 验收边界 |
|---|---|---|
| [转人工](evidence/rag/v7/contact.json) | 56 个场景共 168 轮。确认、建单、事件、复用各 56 次 | 确认前不建单，重复确认不重复建单。复用规则路径后只有 4 次模型调用 |
| [物流](evidence/rag/v7/shipping.json) | 14 个批次，108 次模型请求完成。独立意图 10/10，回答评审 13/13，逐字命中 12/13 | 第 3 轮“我想改收货地址”答复使用“未发货”，未逐字命中预期的“发货前”。保留这个失败 |
| [中文商品](evidence/rag/v7/service_catalog.json)、[小型长文库](evidence/rag/v7/service_passage.json) | CPU 分别 4/4，两个配置各完成 16 次模型调用 | 对照普通问答链。逐项检查首位、重排、事实、出处、无误建单及可用性 |
| [512 分块列表重排，CPU](evidence/rag/v7/service_listwise_cpu.json) | 严格 3/4，首位、引用和事实各 4/4 | 首次检索的本地重排超时，按规则回退。搜索接口 3 次列表调用，聊天 4 次 |
| [同一批列表重排，GPU](evidence/rag/v7/service_listwise.json) | 严格 4/4，搜索和聊天分别 4/4，16 次模型调用完成 | 验证可选列表路径能通过 HTTP 服务完整触发。小样本无法证明持续负载下的稳定性 |

### 五服务联调

在临时 Compose 项目中从空卷启动应用、Nginx、Chroma、Redis 与 Prometheus。标准演示完成退款追问、复合路由和工单流转，基础用例 8/8、物流 14/14。神经检索集 19 个可回答问题全部首位命中，4 个范围外问题均返回空列表。这组是内置服务验收，和公开大库指标分开计分。

应用重启后仍可读工单和索引。停止 Redis 时，`/health` 保持 200，`/ready` 返回 503，聊天返回降级状态。恢复后检查了历史摘要、最近消息和过期时间。停止 Chroma 时，检索降级，人工工单仍能创建和查询。Prometheus 能采集到降级请求。验证完成后删除了本次测试容器和卷。

第一次额外把本机直连用的 80 请求、并发 8 参数发向了 Nginx，触发了[每秒 10 请求、突发 20 的限流](../config/nginx/nginx.conf)，返回 429。按 CI 的正常访问方式复测通过，保留原限流配置。这里没有测得公网吞吐率。

## 评测时发现的两处后端故障

### 并发分支失败时发生了什么

旧版生成多条改写后，同一个问题会同时触发多次向量查询和关键词补取。应用设置了 `anonymized_telemetry=False`，但项目锁定的 Chroma 0.6.3 仍会把事件放入进程内的批次字典。开发集并发复现时，调用栈在 `Collection.get` 或 `Collection.query` 后进入 `chromadb.telemetry.product.posthog.Posthog.capture`。两个线程都可能在达到阈值时尝试删除同一批次，导致其中一个收到 `KeyError`。分支丢失会缩小合并候选集合，其他分支还能返回结果。

[修复](../mcp/knowledge_base.py#L69)通过 Chroma 的组件配置停用本就不需要的[遥测队列](../monitor/chroma_telemetry.py)，也应用到[临时公开库](../mcp/public_snapshot.py)和[独立容器](../docker-compose.yml)。检索仍可并行。应用没有捕获并忽略存储异常，也没有改依赖源码、向量、关键词权重或标签。

[正式并发实验](evidence/rag/reads/concurrent.json)使用 65,439 个分块，500 个 FiQA 开发问题先算好 E5 查询向量，两个配置各在同一索引的独立副本上先串行读取，再用 4 个线程重复 6 遍。只测到候选阶段。两边串行全量候选顺序的摘要一致。

| 配置 | 并发读取 | 遥测异常 | 成功时顺序与串行不同 |
|---|---:|---:|---:|
| 原组件，已关闭匿名上报 | 3,000 | 23 | 0 |
| 停用事件队列 | 3,000 | 0 | 0 |

此前的定位实验也出现过 17/3,000 次，正式脚本记录为 23/3,000。竞争受线程调度影响。这一轮 0 次异常无法保证所有负载下永不出现其他故障。可运行 `python -m scripts.benchmark_chroma_reads --device cuda` 重测。[代码](../scripts/benchmark_chroma_reads.py)只统计来自上述遥测函数的 `KeyError`，其他异常会令脚本失败。

[修复后重跑](evidence/rag/reads/repeat.json)了 FiQA 648 题与 EcomRetrieval 1,000 题。两侧前十的文档和排名在 1,648 题中均与主表一致。FiQA 的 648 份扩展列表和主实验也全部相同。对这组相同的候选，复用原始模型编号重新计分，首位 434、前十 550。该步骤验证修复后的排序输入和计算结果，未重新发送 647 次付费请求。

修复复测的本地检索中位数在 FiQA 为 188.07 → 170.77 ms，在商品库为 73.23 → 73.76 ms。复测期间有其他回归任务，主要用于检查结果一致性。速度结论以前两轮独立进程的配对实验为准。

### 命中商品却误建工单

[一次真实故障](evidence/rag/reads/incident.json)中，四条商品搜索都首位命中。第一条“松露户外保温杯的容量是多少毫升”在回答阶段遇到 `ResponsesError`，该轮没有正确回答，隔离测试库里多了一张工单。其余三条通过。脚本因发现意外工单而中止，未生成成功报告。这里保存的是当时日志中的四行布尔结果、错误类型和版本信息，无法从这段日志判定上游的具体 HTTP 状态。

1. **定位**　原[请求管线](https://github.com/biqibaoPeng/agent/blob/fd31273120f23b017e8ca2a462345d111e9bf88d/api/service.py#L204)用 `adaptive_retrieval` 同时决定 FAQ 快速检索和回答失败时是否阻止自动建单。商品和长文索引不具备 FAQ 分数校准条件，这项保护也随之关闭。
2. **处理**　[配置](../core/settings.py#L65)单独判断 `guard_answer_failure`。默认 Live OpenAI、Retrieval 意图和引用核验下，商品库、长文库以及普通 FAQ 都使用同一失败保护。普通请求在所有回答失败时返回 `degraded=true` 和 `answer_unavailable`，清除引用，提示用户重试或明确转人工。[聊天与评测](../api/service.py#L91)共用该配置。快速检索和共享时间预算仍受原有适用范围约束。显式 `full` 保留旧策略，紧急情况、用户主动要求转人工、部分成功的多 Agent、已绑定的物流业务仍分别按原路径处理。
3. **验证**　[故障回归](../tests/test_search_outage.py)使用本机 HTTP 测试网关返回 503，分别模拟全阶段和回答阶段不可用。两种库共四种组合，修复前每种都创建 1 张工单，修复后四种都为 0。接着用户明确回复“转人工”会登记 1 张，再次确认仍只有 1 张。每一步都查 SQLite。故障注入与真实网关复测分开统计。

### 修复后再走真实 API

使用同一组接口用例检查从搜索到回答的完整链路。[商品库](evidence/rag/reads/service_catalog.json)和[小型长文库](evidence/rag/reads/service_passage.json)使用 CPU，[512 个分块的长文库](evidence/rag/reads/service_listwise.json)用 CUDA 和 Live 列表重排。三组各 4/4，48 次模型请求全部完成。12 次首位、事实、引用、可用性与无意外工单检查均通过。长文组的独立搜索和聊天内检索各有 4 次实际列表调用。这组小样本只验证接口连接与行为。

[转人工](evidence/rag/reads/contact.json)复测 56 个场景、168 轮对话，明确确认前没有建单，确认后有 56 张工单和 56 条事件，再次确认全部复用。规则路径直接处理了大部分请求，共调用模型 4 次，全部完成。

### 为什么物流对话和独立评审分数不同

`/chat` 用真实问题逐轮聊天，检查工单、引用和降级行为，并记录固定词组是否出现在回答里。Live 环境下逐字匹配只做观察。`/eval/run` 使用同一套问题，在隔离环境中**重新生成**回答，再交给裁判。因此即便独立评审全部通过，用户在前一次聊天里仍可能遇到服务故障。

| 修复后的运行 | 真实对话逐字匹配 | 降级轮数 | 独立意图 | 独立回答评审 | 能核对的请求 |
|---|---:|---:|---:|---:|---|
| [首次连续运行](evidence/rag/reads/shipping.json) | 9/13 | 2 | 10/10 | 13/13 | 99/105，完整流程执行结束，验收失败 |
| [中断后续跑](evidence/rag/reads/shipping_continuation.json) | 10/13 | 0 | 10/10 | 13/13 | 仅续跑部分 47/47，无法核对全程总量 |
| [最终连续复测](evidence/rag/reads/shipping.json) | 13/13 | 0 | 10/10 | 13/13 | 110/110，完整验收通过 |

- **首次连续运行**　第 9 轮签收异常、第 10 轮延误投诉均走到 `knowledge_search` 和 `answer_unavailable`，缺少可用回答和出处。记录有 6 次模型请求未完成，不能推断为 6 个不同的失败问题。工单查询依次读到 `open` 和 `resolved`。在[可控故障测试](../tests/test_search_outage.py)中用相同的两道题让测试网关返回 503，确认仍能检索到《订单查询》，回答失败时不把未核验的资料当作回答出处，也不自动建单。此处的 503 是测试注入，真实网关的错误状态没有在脱敏结果中保留。
- **第二次运行**　13 轮实际聊天及两次工单查询已完成。独立评测在第 6 批中断。保留前 5 批完整记录，按原顺序续跑第 6～14 批，每批包含完整对话。续跑回执合计 67,638 个输入 token、3,405 个输出 token。前 4 批中有 1 次分类调用失败，回退结果恰好命中 `query`。10/10 表示最终路由正确，不能说模型调用全部成功。中断进程的总账单和整次隔离检查无法还原。
- **第二次运行仍有三处字面差异**　第一轮给出了运单号查询建议，未包含预期的“订单号”。第三轮用了“未发货”，预期为“发货前”。第九轮用了“核对”和“核验”，预期为“核实”。第一处缺少指定字段，后两处有相近表达。原始判分不变。精确词组可以检查关键字段，不能单独代表服务可用性或答案质量。
- **最终连续复测**　从空白隔离存储重新跑完全部 14 批，历时 7 分 14 秒。网关报告 `gpt-6.1-sol`，110 次请求均有回执，共 151,542 个输入 token 和 8,323 个输出 token。仅明确要求转人工的一轮建单，检查到工单由 `open` 变成 `resolved`。独立评测未改变业务数据，监控中的动态路由分数有变化。两次连续运行保存为同一份文件中的两条记录。

同一版服务出现过失败，也完成过整轮验收。两次连续运行之间没有改动排序、提示词、用例或判分条件，不能把 9/13 到 13/13 的变化归为一次算法提升，也不能用一次成功证明上游始终可用。

[续跑脚本](../scripts/resume_shipping_eval.py)从仓库中的[公开用例](../evaluation/datasets/shipping.json)重建模型输入，先校验已完成题目、对话和批次顺序。进度文件只保存决策、分数、版本、批次和计数。新增的[测试](../tests/test_shipping_continuation.py)覆盖中断与顺序异常、分数重算、敏感文本剔除及失败与恢复的差别。

### 清理前后怎样检查交付物

本地所有用例都使用同一套 `pytest` 配置，要求语句覆盖率至少 85%，资源泄漏警告与未捕获的析构异常按错误处理。Windows 用开发环境，Linux 用断网容器。基础镜像刻意不安装可选的 PyTorch，在完整环境中再执行相应的 10 项。

| 环境 | 通过 | 跳过 | 语句覆盖率 |
|---|---:|---:|---:|
| Windows，Python 3.11，含 PyTorch | 2,014 | 0 | 87.77% |
| Linux，Python 3.12，基础镜像 | 2,004 | 10 | 86.46% |
| Linux，Python 3.12，PyTorch 2.11 CPU | 2,014 | 0 | 87.93% |

Windows 和 Linux 各自运行了 [CI](../.github/workflows/ci.yml) 中的 93 条离线复算命令。三份 Compose 配置、三个 Shell 脚本的语法检查、`pip check`、Ruff 检查和格式校验均通过。三组 pytest 各报告 9,936 条警告。对照 Windows 的完整警告汇总，46 个测试文件触发了同一种警告，来源是 Chroma 0.6.3 在 `chromadb/types.py` 中通过实例读取 `model_fields`，Pydantic 2.11 起已弃用这种写法。升级依赖时需复核这一兼容性问题。用例通过表示相应用例和覆盖率达标，Live 上游服务可用性单独统计。

仓库保留源码、测试、复现说明、去掉正文和密钥的计数及逐题决策。主实验、失败和复测结果分开记录。向量和模型试验副本、临时数据库、原始对话、缓存及构建日志无须提交。离线复算依赖 `docs/evidence/` 下的历史对照，清理本地 `logs/` 不影响指标复算。重新测量延迟或生成新的排名前需要按下文重建临时索引。

## 如何在项目里开启、回退和复现

### 服务配置

默认示例库仍使用 `confidence`。下列配置用于已经配置 Live 服务、可信知识库及已校验权重的长文实例。Docker 部署时模型路径要指向容器内的只读挂载目录。硬件不支持 CUDA 时将两个设备字段设为 `cpu`，并单独测量重排超时率。

~~~dotenv
ECHOMIND_MODE=live
ECHOMIND_KNOWLEDGE_FUSION=passage
ECHOMIND_KNOWLEDGE_DOMAIN_QUALITY=true
ECHOMIND_KNOWLEDGE_FAST_SEARCH=true
ECHOMIND_KNOWLEDGE_E5_DIR=./data/models/multilingual-e5-large-instruct
ECHOMIND_KNOWLEDGE_RERANKER_DIR=./data/models/bge-reranker-v2-m3
ECHOMIND_KNOWLEDGE_ENCODER_DEVICE=cuda
ECHOMIND_KNOWLEDGE_RERANKER_DEVICE=cuda
ECHOMIND_KNOWLEDGE_ANSWER_RANKING=local
~~~

- `local` 是长文新路径默认值，排序过程不使用生成模型，意图识别和最终回答仍可能调用模型。`off` 恢复 V6 长文检索策略，重启后生效，保留原分块 ID。
- `live` 需要额外允许把检索问题与最多 48 段正文交给当前模型服务商。每个合格检索最多额外请求一次列表排序。模型可看到片段里的全部文字，问句也可能包含追问上下文。仅在已确认允许外发的资料上启用。限制字段和编号校验无法去除正文中的隐私，也无法杜绝排序受到文中指令干扰。
- 商品库使用 `catalog` 和独立 CoROM 模型目录。上述列表排序设置不得在商品实例里设为 `live`。恢复 V6 商品逻辑可使用[基线提交](https://github.com/biqibaoPeng/agent/commit/0cf217ddfe1f252217506c51bd8a68d38e3ab332)。
- 业务验收同时看命中、引用、P95、外部调用成本和降级比例。对速度敏感的问题优先用本地路径。只有对答案质量有额外要求、资料可以外发且允许等待的场景再启用列表模型。

### 免费离线核对

模型测量保留在[提交 fd31273](https://github.com/biqibaoPeng/agent/commit/fd31273120f23b017e8ca2a462345d111e9bf88d)。此后更换了 Chroma 的事件处理组件，并将网关故障保护与检索优化分离。使用 [verify_v7_archive](../scripts/verify_v7_archive.py) 校验全部 13 份历史文件、测量版源码指纹和重算结果。当前版本的测量单独使用 `--check-code`。该选项会严格比对当前工作树，禁止在已变更的代码上续写旧批次。其他离线命令用于复算指标。

在项目根目录使用安装好 `requirements-dev.txt` 的 Python 3.11 或 3.12。下列命令从[已提交的逐题证据](evidence/rag/v7/)重新计算分数、检查源码指纹、核对题目和统计分母，不需要模型或密钥。它们无法重新生成网关的历史回复。

~~~powershell
python -m scripts.verify_v6_archive
python -m scripts.verify_v7_archive
python -m evaluation.answer_quality fiqa_dev
python -m evaluation.answer_quality fiqa
python -m evaluation.answer_quality ecom
python -m scripts.verify_rag_repeat --answers
python -m evaluation.answer_live
python -m scripts.check_answer_rewrite
python -m scripts.verify_answer_reader
python -m scripts.audit_answer_changes
python -m scripts.verify_retrieval_service --folder docs/evidence/rag/v7
python -m scripts.verify_retrieval_service --folder docs/evidence/rag/v7 --listwise
python -m scripts.verify_retrieval_service --folder docs/evidence/rag/reads --check-code
python -m scripts.verify_retrieval_service --folder docs/evidence/rag/reads --listwise --check-code
python -m scripts.verify_rag_repeat --answers --report docs/evidence/rag/reads/repeat.json
python -m scripts.verify_shipping_snapshot --report docs/evidence/rag/reads/shipping.json --check-code
python -m scripts.resume_shipping_eval --report docs/evidence/rag/reads/shipping_continuation.json
python -m scripts.verify_contact_flow --first docs/evidence/intent_recovery.json --extension docs/evidence/intent_generalization.json --report docs/evidence/rag/reads/contact.json --check-code
python -m scripts.verify_shipping_snapshot --report docs/evidence/rag/v7/shipping.json
python -m scripts.verify_contact_flow --first docs/evidence/intent_recovery.json --extension docs/evidence/intent_generalization.json --report docs/evidence/rag/v7/contact.json
python -m pytest -q --cov --cov-report=term --cov-fail-under=85 -W error::ResourceWarning -W error::pytest.PytestUnraisableExceptionWarning
~~~

### 用原始公开数据重跑

在独立环境中安装与本机匹配的 PyTorch。用[准备脚本](../scripts/prepare_retrieval_assets.py)下载并验证指定版本，数据、模型、Chroma 索引和测试输出均留在本地。下列步骤只跑检索，无需模型网关。使用干净目录，第二遍用新进程，确保同一时刻没有其他任务占用测试 GPU。

~~~powershell
python -m pip install -r requirements-dev.txt -r requirements-retrieval-bench.txt
python -m scripts.prepare_retrieval_assets ecom fiqa catalog e5 reranker --fetch
python -m scripts.retrieval_corpus ecom --neural --catalog-dir data/models/nlp_corom_sentence-embedding_chinese-base-ecom --cuda
python -m scripts.passage_index --device cuda
python -m scripts.benchmark_chroma_reads --device cuda
New-Item -ItemType Directory -Path logs/check7,logs/check7/second -Force
python -m evaluation.answer_quality fiqa_dev --measure --device cuda --report logs/check7/fiqa_dev.json --check-code --check-splits
python -m evaluation.answer_quality fiqa --measure --device cuda --report logs/check7/fiqa.json --check-code --check-splits
python -m evaluation.answer_quality ecom --measure --device cuda --report logs/check7/ecom.json --check-code --check-splits
python -m evaluation.answer_quality fiqa --measure --device cuda --report logs/check7/second/fiqa.json --check-code --check-splits
python -m evaluation.answer_quality ecom --measure --device cuda --report logs/check7/second/ecom.json --check-code --check-splits
~~~

`scripts.verify_rag_repeat --answers --pack` 以仓库中的首轮为锚点，要求同一软硬件环境。校验过程只允许当前 Chroma 修复对应的源文件指纹差异。自行复跑时，可分别对两个输出文件执行 `python -m evaluation.answer_quality fiqa --report <文件> --check-splits`，比较两次的 `summary`。HNSW 近邻结果、设备和后台负载都可能影响数值。

### 需要付费的真实模型调用

需先配置已有的 OpenAI Responses 兼容网关、模型名和密钥。下列工具使用本机环境变量或本地 `.env` 的同一组 `ECHOMIND_OPENAI_BASE_URL`、`ECHOMIND_OPENAI_MODEL` 和 `ECHOMIND_OPENAI_API_KEY`。服务测试会生成临时用户与管理令牌。接口回归还需按[前一轮数据准备](INTENT_RAG_V6.md#43-使用原始数据重做检索)构建意图示例库并备好 MiniLM 缓存。不会用本地生成模型代替 Live API。

~~~powershell
python -m evaluation.answer_live --live --source logs/check7/fiqa.json --report logs/check7/fiqa_live.json --parallel 4 --check-code
python -m scripts.check_answer_rewrite --live --folder logs/check7 --report logs/check7/rewrite.json --parallel 4 --check-code
python -m scripts.verify_answer_reader --live --device cuda --report logs/check7/citations.json --parallel 3 --check-code --check-splits
python -m scripts.audit_answer_changes --folder logs/check7
python -m scripts.verify_retrieval_service --live --device cpu --folder logs/check7/service --check-code
python -m scripts.verify_retrieval_service --live --listwise --device cuda --folder logs/check7/service --check-code
python -m scripts.verify_contact_flow --live --first docs/evidence/intent_recovery.json --extension docs/evidence/intent_generalization.json --report logs/check7/contact.json --check-code
python -m scripts.verify_shipping --live --report logs/check7/shipping.jsonl
python -m scripts.verify_shipping_snapshot --pack logs/check7/shipping.jsonl --report logs/check7/shipping.json --check-code
~~~

逐题 Live 对照与引用实验都按小批次写进度。同一参数、同一结果路径可从完成的批次继续。全新实验请换空目录。每份结果只允许一个进程写入。Windows 上查看进度可将标准输出重定向到单独日志，避免编辑器占用正在替换的 JSON。中断后可能有请求已发送但尚未写入检查点。表中请求和 token 只统计正式记录可核对的部分，实际账单以服务商为准。网关返回的模型名不能单独证明其内部权重版本。

仅当本机物流日志已经走完聊天、最后一行停在独立评测的 `evaluation` 事件时，才用下列命令恢复未完成的批次。它会调用真实网关并产生费用。请保留本地 JSONL，不要提交原始回答。中途再次停止时，沿用相同路径即可跳过已经保存的批次。需要完整验收凭证时须从头跑完 `verify_shipping`。

~~~powershell
python -m scripts.resume_shipping_eval --live-from logs/check7/shipping.jsonl --report logs/check7/continuation.json
~~~

## 面试答辩

**一句话概括这次优化**

> 我给检索链加了逐题记录，发现原来 329 道首位错误中，169 道已经在前十，77 道正确资料又在交叉编码之前被截掉。于是我把本地检索和可选的列表重排分开。本地对英文问题用两种指令编码，按来源去重后减少 BGE 的打分量。对允许外发的资料，可以再让模型从 48 个候选中选择编号。FiQA 的 648 题中，首位从 319 增到 434，前十从 488 增到 550。代价是 Live 检索中位数超过 5 秒，所以我默认走本地排序，外部服务超时也能回退。

**面试官可能追问**

1. **为什么不直接让大模型回答？** 检索结果和最后引用都能追溯到知识库。列表模型只负责选编号，回答模型仍需给出能在原文中找到的引文。两者分开测，可以区分找错资料和拿到资料后没有正确使用。
2. **为什么不把 66.98% 写成所有客服问题的准确率？** 它只统计英文 FiQA 上第一条文档 ID 是否在公开标注中。中文订单、退款、投诉和转人工有自己的路由和验收规则。其他任务的结果必须单独报告。
3. **怎么证明优化有效？** 旧版和新版使用相同的查询、语料、索引和标签，记录每一道题的双向变化。通过配对区间检查提升幅度，保留失败、反例和没有改善的中文商品集。再对照检索到的前三篇与最终引用，检验效果有没有传递给回答。
4. **下一步先优化什么？** 对前十仍未命中的 98 题，先检查初召回遗漏的 55 题。扩展候选可见但没排进前十的只有 17 题。对业务库另采集经过授权的真实问句，允许多个相关商品并标注具体规格，按新时间段留出测试，再决定是否调整默认策略。
