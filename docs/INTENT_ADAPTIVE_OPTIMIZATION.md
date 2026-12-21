# 意图识别自适应优化与复测报告

## 结论

本轮优化解决了意图识别在中英文混合场景中的主要问题。默认策略现在是 `adaptive`。它保留中文请求的稳定规则链路，为无中文的英文、数字和拉丁字符请求启用示例检索。`static`、`retrieval` 和 `dynamic` 仍然可以通过 `ECHOMIND_INTENT_STRATEGY` 显式选择。

优化后的默认方案在当前项目的公开数据评测上明显优于原来的固定 few-shot 方案。独立 SofMattress holdout 上，检索分支为 158/253，准确率 62.45%，而旧版固定方案为 51/253，准确率 20.16%。这组结果用于验证迁移能力，数据没有参与规则调参。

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

中文业务规则保持低延迟和确定性。英文公开数据使用检索示例补足领域语义。默认 adaptive 不强制触发动态标签细化，避免每个请求增加一次模型调用。需要研究动态标签细化时仍可设置 `ECHOMIND_INTENT_STRATEGY=dynamic`。

### 2.4 动态细化的失败保护

动态模式只在检索结果跨标签或置信度不足时尝试细化。细化失败会保留已选示例，标记 fallback，并允许后续请求重试。检索失败、空结果、细化跳过、成功和回退都会记录在 `dynamic_stats` 中。

### 2.5 在线学习和投票仲裁

`learn()` 现在会从旧标签删除同一文本，再写入正确标签并清空缓存。LLM、检索和规则的融合也增加了高精度规则仲裁，防止模型的泛化 query 结果覆盖账户、技术、退款和取消订单等明确规则。

## 3. 评测口径

- 本地模型是 `Qwen2.5-1.5B-Instruct`，greedy decoding，GPU 为 RTX 4060 Laptop。
- 评测包含项目内中文支持集、物流十例、公开 FineEC-10 测试集和公开 CureKart 测试集。
- CureKart 与 FineEC 的原始标签映射到项目意图。映射文件、样本 hash 和逐条预测保存在 `docs/evidence/`。
- SofMattress 是额外 holdout。它来自官方动态标签数据的训练 taxonomy，测试集不参与模板调参。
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

相对当前代码的固定 static arm，英文公开集的提升为 FineEC-10 `+35.50` 个百分点，CureKart `+47.06` 个百分点。中文支持集保持 83.00%，物流保持 80.00%，说明 adaptive 没有为了英文收益改变中文主链路。

## 5. 动态标签细化的专项结果

在带 clean support 的公开集上，显式 `dynamic` 相对 `retrieval` 的准确率变化如下。

| 数据集 | retrieval | dynamic | 变化 | 细化尝试 | 成功 | 回退 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FineEC-10 | 87.00% | 90.00% | +3.00 pp | 63 | 58 | 5 |
| CureKart | 82.35% | 83.22% | +0.87 pp | 83 | 70 | 13 |

CureKart 的 accuracy 有小幅提升，但 macro-F1 略有下降，说明动态细化不能被描述为所有指标都提升。默认 adaptive 选择成本更低的 retrieval，dynamic 作为需要更强泛化时的显式实验开关。

## 6. 独立 SofMattress holdout

SofMattress 测试集共 253 条。本轮同一评测中的 fixed `static` arm 为 51/253，accuracy 20.16%，macro-F1 28.40%。修复后的 retrieval 为 158/253，accuracy 62.45%，macro-F1 38.36%。在 adaptive 的最终边界规则下，253 条样本全部进入 retrieval 分支，因此 adaptive 与 retrieval 结果一致。配对 McNemar 检验记录为 `p = 2.08e-25`，修正 115 条，回退 8 条。精简路由证据见 `docs/evidence/intent_v3_adaptive_holdout.json`。历史提交中的原始基线和本轮 static arm 的模板集合不同，严格回溯请同时参考历史报告。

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

# 独立 holdout，需要本地 Qwen 模型
python -m evaluation.dynamic_label_benchmark `
  --dataset sofmattress `
  --model data/models/Qwen2.5-1.5B-Instruct `
  --output logs/intent_v3_sofmattress_builtin.json
```

本轮专项测试为 98 passed，全量测试为 183 passed，覆盖率为 92.9%。测试过程中的 Pydantic deprecation warning 来自 ChromaDB 依赖，不影响当前结果，但应在依赖升级窗口处理。

## 8. 面试时可以如何说明

这个模块不是简单把 LLM 调用换成另一个 prompt。先用高精度规则处理确定性业务，再按语言选择固定模板或可解释示例检索，最后用模型完成语义判别。动态标签细化只在检索结果确实含糊时触发，并把失败、成本和回退写入统计。评测同时保留中文回归集、公开英文集和未参与调参的 holdout，因此可以解释收益来自哪里，也能明确说明哪些指标没有提升。
