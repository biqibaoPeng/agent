# 意图识别 Live 对照与默认策略选择

应用采用 `retrieval`，保留 `static`、`adaptive` 和 `dynamic` 的显式开关。启用模型时，检索分支用相似示例、双语意图说明和本地仲裁辅助分类。默认不再按输入语言切换。转人工等优先规则仍可提前结束。没有模型客户端的 demo 仍走本地路径。低层识别器构造函数的独立默认值保留为 `static`，应用通过 [Settings](../core/settings.py) 向 [Runtime](../api/service.py) 注入策略。

## 结果

2026-12-21 的 `gpt-6.1-sol` Responses 接口记录，2026-12-26 离线复核。每格是准确率 / 固定真值类别的 Macro-F1，单位为百分比。下表的策略共用 [8580312](https://github.com/biqibaoPeng/agent/commit/8580312783cdec75e3b393cb74ac2a58dcd6dbfc) 的识别器。

| 题集与逐条预测 | 数量 | static | adaptive（上一个应用默认） | retrieval（当前应用默认） | dynamic |
| --- | ---: | ---: | ---: | ---: | ---: |
| [中文客服](evidence/intent_live/support_zh.json) | 100 | 95.00 / 94.91 | 95.00 / 94.91 | 97.00 / 96.98 | 97.00 / 96.98 |
| [物流](evidence/intent_live/shipping.json) | 10 | 90.00 / 80.00 | 90.00 / 80.00 | 100.00 / 100.00 | 100.00 / 100.00 |
| [FineEC-10](evidence/intent_live/fineec.json) | 200 | 68.00 / 68.78 | 91.00 / 92.31 | 91.00 / 92.31 | 91.00 / 92.31 |
| [CureKart](evidence/intent_live/curekart.json) | 459 | 55.99 / 40.04 | 80.61 / 56.09 | 80.61 / 56.09 | 80.61 / 56.09 |
| [SofMattress](evidence/intent_live/sofmattress.json) | 253 | 63.24 / 56.54 | 74.70 / 62.91 | 74.70 / 62.91 | 75.10 / 63.62 |
| 全部样本合并计分 | 1,022 | 64.29 / 66.65 | 82.68 / 77.96 | 82.97 / 78.69 | 83.07 / 78.75 |

- `adaptive` 命中 845 条，`retrieval` 命中 848 条。后者在中文客服改对 4 条、改错 2 条，在物流改对 1 条。其余三集正确数持平。净增 3 条，即 0.29 个百分点，优势较小。两组各需 1,007 次逻辑调用。模型请求数相同不代表 token 或费用相同。
- `dynamic` 命中 849 条，需要 1,058 次逻辑调用。额外的 51 次只在 SofMattress 净增 1 条。保留为可选实验。此前 310 条小计没有覆盖后两个英文集。
- `static` 到 `retrieval` 改对 229 条、改错 38 条。双语提示、示例检索与投票仲裁同时变化，18.69 个百分点不能全部归功于其中一项，也不能当作本次默认值切换的收益。
- 物流第 3 条“我想改一下收货地址”在旧分支得到 `account`，检索分支得到 `request`。中文客服第 81 条追问“那还需要几天呢？”在检索分支的模型判断为 `query`，融合后变成了错误的 `request`。模型与最终决策均保留在 JSON 内。

## 切换默认值的收益是否显著

对五份脱敏记录调用[项目的逐题配对统计](../evaluation/dynamic_label_benchmark.py#L165)，不剔除有模型请求失败的样本。以同一题上旧策略答错、新策略答对为改善，反方向为退步。

| 策略切换 | 改善 | 退步 | 都正确 | 都错误 | 双侧精确 McNemar p |
| --- | --- | --- | --- | --- | --- |
| adaptive → retrieval | 5 | 2 | 843 | 172 | 0.453125 |
| retrieval → dynamic | 1 | 0 | 848 | 173 | 1.000000 |

两次切换都缺乏稳定准确率增长的证据。保留 Retrieval 的依据是同样的逻辑调用数下少量净收益、无需按输入语言切分，以及动态标签额外的调用成本。按两组都没有失败请求的题目作敏感性分析，第一组比较为 4 个改善、2 个退步，p = 0.6875。不能用这次筛选替换原评测结果。

从项目根目录用 PowerShell 离线复算。

```powershell
@'
from scripts.verify_live_intent import load_reports, paired
cases = list(load_reports().values())
gold = [v for case in cases for v in case["gold"]]
def labels(arm):
    return [v for case in cases for v in case["systems"][arm]["predictions"]]

for a,b in [("adaptive", "retrieval"), ("retrieval", "dynamic")]:
    print(a, b, paired(gold, labels(a), labels(b)))
'@ | python -X utf8 -
```

## 计分与溯源

[评测器](../evaluation/live_intent_benchmark.py)每题每组创建独立识别器，同题完全相同的模型输入才复用请求，失败也共享。按项目的最终路由标签计分，规则命中、失败回退均保留。共记录 2,114 次去重请求，其中 2,075 次完成，39 次未完成。没有用补测替换首轮。此前发出停止指令时，只核对了 CureKart 304/459 断点，未确认后台任务退出。之后旧任务仍写入了 848 次请求，最后一次落盘在 2026-12-21 12:51:46 UTC。本报告复核现存文件，没有为此重新请求模型。

三套公开数据沿用[项目映射](../evaluation/dynamic_label_benchmark.py)，参见 [FineEC 映射](../evaluation/intent_benchmark.py)和[作者 HINT3 仓库](https://github.com/lilabgyutae/Dyanmic/tree/b0665e615cc59d4bc90211a395dc9bae02ccfba2/datasets/Hint3)。未额外加载训练样本。旧版本调试时接触过部分测试题，按原始行保留重复文本，各数据集类别分布不同。这里汇报项目回归能力，不能外推到原生标签排行榜或端到端客服解决率。完整流程见[独立的接口与对话检查](LIVE_API_VALIDATION.md)。

## 无需密钥的复核

在安装了项目开发依赖的仓库中运行。第二条需要已准备好的 FineEC-10 和官方子模块。`--rechecks` 专供另有失败复测记录的运行使用，本组未复测。

~~~powershell
python -m scripts.verify_live_intent --details retrieval
python -m scripts.verify_live_intent --check-splits
~~~

[复核脚本](../scripts/verify_live_intent.py)检查预测、真值、策略、请求索引、失败与计分一致性。归档不含密钥、原始用户输入或模型正文。
