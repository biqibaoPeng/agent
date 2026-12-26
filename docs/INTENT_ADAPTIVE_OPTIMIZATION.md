# 意图识别自适应优化与复测报告

## 结论

本报告记录当时的 `adaptive` 实验。它保留中文请求的静态链路，为无中文且含 ASCII 字母或数字的请求启用示例检索。应用默认配置已在[后续 Live 对照](INTENT_LIVE_BENCHMARK.md)后调整为 `retrieval`，仍可用 `ECHOMIND_INTENT_STRATEGY=adaptive` 回到当时的分流方式。

以下是历史本地模型实验。SofMattress 检索分支为 158/253，准确率 62.45%，同版本静态分支为 51/253，准确率 20.16%。查看结果后，曾根据一个纯数字输入调整 adaptive 分流规则，因此最终版本的该项结果属于跨域回归，不能作为独立盲测。

## 1. 发现的问题

1. 固定 few-shot 只有中文示例。英文数据会落入 `other`，模型无法稳定区分 query、request、billing 和 complaint。
2. 原有 embedding 检索使用字符哈希向量，短英文和数字表达容易发生碰撞。检索结果缺少可解释的词项权重。
3. 动态标签细化在每个请求上都可能触发，增加调用成本。检索为空、模型返回非法 JSON 时还会丢掉本次已经找到的示例。
4. 物流和账户关键词存在误报风险。英文 `latest` 不能命中 `late`，否定句 `I do not want a supervisor` 也不能升级人工。
5. 部分中文模板归类不准确。密码重置属于 account，投诉属于 complaint，退款属于 billing。模板错误会同时污染提示词和相似度投票。
6. `learn()` 只会追加新标签，纠正后的原标签仍然保留，在线学习会积累矛盾样本。

## 2. 改造内容

### 2.1 双语模板和高精度规则

`core/intent_recognizer.py` 为九类意图补充了英文模板，并修正了中文模板归属。英文规则使用单词边界和显式短语，避免子串误命中。人工升级只接受明确的 speak、talk、transfer、connect 等请求，否定表达会先被拦截。

### 2.2 可解释的轻量示例检索

`core/intent_examples.py` 新增了 `ExampleIndex`。它对中英文 unigrams、bigrams 建立倒排表，使用 IDF 加权并限制每个标签最多四条、总计最多十条示例。这样提示词长度受控，检索结果也能通过文本重叠解释。在线纠正会使索引失效并重新构建。

### 2.3 自适应路由

`IntentRecognizer._effective_strategy()` 按输入语言选择策略。

```text
有中文字符                 -> static
无中文且含字母或数字       -> retrieval
显式选择 dynamic           -> retrieval + 按需标签细化
```

中文输入的静态分支仍会按需调用模型。英文公开数据使用检索示例补足领域语义。默认 adaptive 不触发动态标签细化。需要研究动态标签细化时仍可设置 `ECHOMIND_INTENT_STRATEGY=dynamic`。

### 2.4 动态细化的失败保护

动态模式要求最高相似度低于 0.95，且另一个标签的示例至少达到最高相似度的 70%，才会尝试细化。细化失败会保留已选示例，标记 fallback，并允许后续请求重试。检索失败、空结果、细化跳过、成功和回退都会记录在 `dynamic_stats` 中。

### 2.5 在线学习和投票仲裁

`learn()` 现在会从旧标签删除同一文本，再写入正确标签并清空缓存。LLM、检索和规则的融合也增加了高精度规则仲裁，防止模型的泛化 query 结果覆盖账户、技术、退款和取消订单等明确规则。

## 3. 评测口径

- 本地模型是 `Qwen2.5-1.5B-Instruct`，greedy decoding，GPU 为 RTX 4060 Laptop。
- 评测包含项目内中文支持集、物流十例、公开 FineEC-10 测试集和公开 CureKart 测试集。
- CureKart 与 FineEC 的原始标签映射到项目意图。映射文件、样本 hash 和逐条预测保存在 `docs/evidence/`。
- SofMattress 的映射按训练集标签定义。测试集已用于分析路由边界，详见第 6 节。
- 主要指标是 accuracy 和固定 gold 标签上的 macro-F1。`macro-F1` 反映类别不均衡下的小类表现，不能与原始数据集的 native label F1 直接混用。

## 4. 默认 adaptive 结果

| 数据集 | 样本 | 正确 | Accuracy | Macro-F1 | 模型调用 | 检索次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| support_zh | 100 | 83 | 83.00% | 83.13% | 88 | 0 |
| shipping | 10 | 8 | 80.00% | 95.00% | 8 | 0 |
| FineEC-10，无 support | 200 | 160 | 80.00% | 83.48% | 200 | 200 |
| CureKart，无 support | 459 | 336 | 73.20% | 44.15% | 455 | 454 |
| FineEC-10，clean support | 200 | 174 | 87.00% | 87.10% | 200 | 200 |
| CureKart，clean support | 459 | 378 | 82.35% | 66.77% | 455 | 454 |

在只用内置示例时，FineEC-10 从静态分支的 90/200 到 adaptive 的 160/200，提升 35.00 个百分点。CureKart 从 120/459 到 336/459，提升 47.06 个百分点。中文支持集保持 83.00%，物流保持 80.00%。

## 5. 动态标签细化的专项结果

在带 clean support 的公开集上，显式 `dynamic` 相对 `retrieval` 的准确率变化如下。

| 数据集 | retrieval | dynamic | 变化 | 细化尝试 | 成功 | 回退 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FineEC-10 | 87.00% | 90.00% | +3.00 pp | 63 | 58 | 5 |
| CureKart | 82.35% | 83.22% | +0.87 pp | 83 | 70 | 13 |

CureKart 的 accuracy 有小幅提升，但 macro-F1 略有下降，说明动态细化不能被描述为所有指标都提升。默认 adaptive 选择成本更低的 retrieval，dynamic 作为需要更强泛化时的显式实验开关。

## 6. SofMattress 跨域回归

SofMattress 测试集共 253 条。同版本 `static` 为 51/253，准确率 20.16%，Macro-F1 为 28.40%。retrieval 为 158/253，准确率 62.45%，Macro-F1 为 38.36%。初始 adaptive 会将 `75*72` 分流到静态分支，补跑该样本并与其余检索预测合并得到 157/253。调整数字分流后，253 条均走检索。历史 adaptive 的 158/253 取自检索预测，未重新独立请求。static 与 retrieval 配对比较修正 115 条，回退 8 条，McNemar 检验 `p = 2.08e-25`。见[路由证据](evidence/intent_v3_adaptive_holdout.json)。

该数据集类别分布明显偏向 query，且项目只做了四类迁移映射。结果说明跨领域迁移有收益，但不能替代线上真实标注集。后续上线应继续补充本项目真实业务的审计样本。

## 7. 测试与复现

```powershell
# 静态检查
python -m ruff check .
python -m ruff format --check .

# 意图专项
python -m pytest -q --disable-warnings `
  tests/test_intent_recognizer.py `
  tests/test_dynamic_label_benchmark.py `
  tests/test_provider.py `
  tests/test_openai_responses.py

# 全量测试和覆盖率
python -m pytest -q -W default `
  --cov=core --cov=api --cov=agents --cov=memory --cov=tools --cov=skills

# 历史跨域实验，需要本地 Qwen 模型
python -m evaluation.dynamic_label_benchmark `
  --dataset sofmattress `
  --model data/models/Qwen2.5-1.5B-Instruct `
  --output logs/intent_v3_sofmattress_builtin.json
```

本轮专项测试为 98 passed，全量测试为 183 passed，覆盖率为 92.9%。测试过程中的 Pydantic deprecation warning 来自 ChromaDB 依赖，不影响当前结果，但应在依赖升级窗口处理。

## 8. 面试时可以如何说明

先用高精度规则处理确定性业务，再按语言选择固定模板或可解释示例检索，最后融合模型和本地信号。动态标签细化只在显式开启且检索结果含糊时触发。分别对照固定模板、检索和细化，可以解释哪些变化影响了模型调用、哪些影响了准确率。公开集已用于分析，泛化效果还要靠新的盲测数据验证。
