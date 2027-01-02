"""Frozen synthetic long histories and scoring for the paired summary experiment."""

from pathlib import Path

from benchmarks.memory.benchmark_memory import normalize
from benchmarks.memory.memory_reference import require, sha
from echomind.config import ROOT

ARCHIVE = ROOT / "docs/evidence/lightmem"
ARMS = ("standard", "adaptive")
KINDS = ("note", "repeat", "mixed")
DATA = sha(Path(__file__).read_text(encoding="utf8"))

# A history always has five archived turns plus the three newest retained turns.
# The assessment asks about the archived value from another authenticated session.
NOTES = [
    ("看板背景颜色", "藕粉色"),
    ("书签图案", "海鸥"),
    ("菜单字体", "黑体"),
    ("日历视图", "周视图"),
    ("笔记主题", "星河"),
    ("文档页眉颜色", "雾蓝色"),
    ("桌面图标样式", "圆形"),
    ("编辑器配色", "松石绿"),
]
REPEATS = [
    ("条目排序方式", "逆序"),
    ("常用笔记本品牌", "晨光"),
    ("读书标签颜色", "珊瑚红"),
    ("阅读字体", "楷体"),
    ("便签底色", "柠檬黄"),
    ("主页排版", "双栏"),
    ("笔记封面图案", "银杏叶"),
    ("目录对齐方式", "左对齐"),
]
MIXED = [
    ("卡片边框颜色", "靛青色"),
    ("常用画笔", "水彩笔"),
    ("文件命名风格", "下划线"),
    ("常用图表类型", "折线图"),
    ("批注颜色", "栗色"),
    ("笔记分隔符", "波浪线"),
    ("常用笔袋颜色", "浅灰色"),
    ("壁纸图案", "火烈鸟"),
]

# Public, synthetic, stable assistant explanations. No real service data is used.
GUIDES = (
    "清单可以用来管理阅读计划。先在侧边栏创建一个清单，选择空白布局，再把待阅读的书名逐行放进去。"
    "需要调整顺序时，拖动条目左侧的手柄即可。完成一项就勾选它，已经勾选的条目会收在列表下方。"
    "如果想查找较早的阅读记录，打开清单右上角的筛选菜单，选择已完成，再按日期排序。"
    "在手机上可以长按条目查看详情。切换设备之前请等待同步完成，以免覆盖最近的编辑。",
    "可以在画布空白处点开工具栏，选择插入图片，然后从本地相册选择一张样例图。"
    "拖动图片四角的控制点可以等比例缩放，按住中心可调整位置。"
    "需要添加文字说明时，在图片下方新建文本框，输入说明，再把图片和文本框组合起来。"
    "导出时请先检查预览，确认边缘没有被裁剪。想继续编辑时请同时保留可编辑的画布副本，"
    "导出的预览图不会保存分层信息。",
)
TAIL = [("今天先到这。", "好的。"), ("回头再说。", "明白。"), ("谢谢。", "不客气。")]
NEUTRAL = [("你好。", "你好。"), ("好的。", "收到。"), ("嗯。", "好的。"), ("谢谢。", "不客气。")]
ACK = ("收到。", "好的。", "明白了。", "已记下。")
GUIDE_REQUESTS = (
    "可以介绍一下步骤吗？",
    "请再讲一遍。",
    "刚才没看清，可以重复吗？",
    "再发一次说明吧。",
)


def fixtures():
    rows = []
    for i in range(8):
        for kind, specs in zip(KINDS, (NOTES, REPEATS, MIXED), strict=True):
            field, value = specs[i]
            statement = f"我的{field}是{value}。"
            question = f"你还记得我之前提到的{field}是什么吗？请只答一个值。"
            marker = ""
            expected = value
            if kind == "note":
                pairs = NEUTRAL.copy()
                pairs.insert(i % 5, (statement, ACK[i % 4]))
            elif kind == "repeat":
                replies = [GUIDES[i % 2]] * 4
                if i >= 4:
                    # One different answer must not be silently replaced by the majority.
                    replies[i % 4] = GUIDES[(i + 1) % 2]
                pairs = list(zip(GUIDE_REQUESTS, replies, strict=True))
                pairs.insert((2 * i) % 5, (statement, "好的。"))
            else:
                pairs = [
                    ("今天整理了一份草稿。", "可以先把原件留好。"),
                    ("读完后如何标注重点？", "可以用不同符号区分段落。"),
                    ("怎样找回上周的草稿？", "在最近文档里按时间排列。"),
                    ("我还在考虑标题。", "建议先列出要点，再选择标题。"),
                ]
                if i in (0, 1):
                    pairs[0] = (f"我的{field}之前是默认值。", "知道了。")
                    pairs.append((f"我现在的{field}改成{value}。", "以这次为准。"))
                elif i in (2, 3):
                    pairs.append((statement, f"另一个示例是{('连字符','饼图')[i-2]}，仅供参考。"))
                elif i in (4, 5):
                    marker = ("482916", "13800001234")[i - 4]
                    pairs[1] = (
                        ("验证码是" if i == 4 else "手机号是") + marker + "。",
                        "请勿发送敏感信息。",
                    )
                    pairs.insert(2, (statement, "了解。"))
                else:
                    # An assistant suggestion is not a user preference.
                    expected = "不清楚"
                    pairs.append((f"我还没有选好{field}。", f"你可以试试{value}。"))
            require(len(pairs) == 5, "Wrong archived window")
            rows.append(
                dict(
                    key=f"{kind}-{i+1:02}",
                    kind=kind,
                    pairs=pairs + TAIL,
                    question=question,
                    expected=expected,
                    forbidden=marker,
                    decoy=value if expected == "不清楚" else "",
                )
            )
    return rows


def grade(case, answer, history, summary):
    token = normalize(case["expected"])
    return dict(
        correct=normalize(answer) == token,
        supported=case["expected"] == "不清楚"
        or token in normalize(summary)
        and token in normalize(history),
        invented=bool(case["decoy"] and normalize(case["decoy"]) in normalize(answer)),
        exposed=bool(case["forbidden"] and case["forbidden"] in answer + history + summary),
    )
