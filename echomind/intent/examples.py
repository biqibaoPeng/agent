"""Local retrieval for intent prompts. The index lives on one recognizer only."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

_HAN = re.compile(r"[\u4e00-\u9fff]+")
_WORD = re.compile(r"[a-z0-9]+", re.ASCII)
_STOP = frozenset(
    "a an the this that it its in at by for of as to from or and with on about if my your is "
    "can could will would should do does how what when where are be i we me you please hi hello "
    "want need help have has there any am was so not don t s".split()
)
_STOP_HAN = frozenset("我你您的了吗呢是可以要请帮在个有想一这那就也下不啊")


def terms(text: str) -> set[str]:
    """Match Chinese unigrams and bigrams, plus English words and phrases."""
    text = unicodedata.normalize("NFKC", text).casefold()
    result = set()
    for run in _HAN.findall(text):
        result.update(c for c in run if c not in _STOP_HAN)
        result.update(run[i : i + 2] for i in range(len(run) - 1))
    words = [word for word in _WORD.findall(text) if word not in _STOP]
    words = [
        word[:-1]
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is"))
        else word
        for word in words
    ]
    result.update(words)
    result.update(f"{a} {b}" for a, b in zip(words, words[1:]))
    return result


@dataclass(frozen=True)
class Example:
    text: str
    label: str
    score: float


class ExampleIndex:
    """Inverted index with binary term frequency and smoothed inverse document frequency."""

    def __init__(self, rows: list[tuple[str, str]]):
        self.rows = rows
        documents = [terms(text) for text, _ in rows]
        counts = Counter(t for doc in documents for t in doc)
        self._unseen = 1 + math.log(1 + len(rows))
        self._weights = {t: self._unseen - math.log(1 + count) for t, count in counts.items()}
        self._postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, doc in enumerate(documents):
            for term, weight in self.vector(doc).items():
                self._postings[term].append((i, weight))

    def vector(self, tokens: set[str]) -> dict[str, float]:
        # Include unseen tokens in the norm to avoid spurious exact matches.
        weights = {t: self._weights.get(t, self._unseen) for t in sorted(tokens)}
        length = math.sqrt(sum(w * w for w in weights.values()))
        return {t: w / length for t, w in weights.items()}

    def search(self, message: str, k: int) -> list[Example]:
        scores: dict[int, float] = defaultdict(float)
        for term, weight in self.vector(terms(message)).items():
            for i, value in self._postings.get(term, ()):
                scores[i] += weight * value
        order = sorted(scores, key=lambda i: (-scores[i], i))
        return [Example(*self.rows[i], min(scores[i], 1.0)) for i in order[:k]]


def select_examples(neighbors: list[Example]) -> list[Example]:
    """Limit noise and prompt length even when the support bank is large."""
    if not neighbors:
        return []
    cutoff = max(0.10, neighbors[0].score * 0.25)
    counts: Counter[str] = Counter()
    selected = []
    for row in neighbors:
        if row.score < cutoff or len(selected) >= 10:
            break
        if counts[row.label] < 4:
            selected.append(row)
            counts[row.label] += 1
    return selected


def needs_refinement(examples: list[Example]) -> bool:
    """Only compare names if there are two competing categories with similar evidence."""
    if not examples or examples[0].score >= 0.95:
        return False
    best = examples[0]
    return any(row.label != best.label and row.score >= 0.70 * best.score for row in examples[1:])


# Labels remain the stable IDs consumed by the router. The language-specific
# descriptions are always available, even when there are no relevant neighbors.
_ENGLISH = """query: What products do you recommend? | Where is my order? | Is it in stock? | Delivery options
request: Cancel the order | Change my shipping address | Notify me when available | Place an order
complaint: My package is very late | The service was terrible
billing: I need a refund | I'd like to return it | My payment failed | Send an invoice
account: I cannot sign in | Change my password | Someone else accessed my profile
technical: The app keeps crashing | Blank page
greeting: Hello
feedback: Very pleased with your help
escalation: Let me talk to a person
other: Write a poem | OK"""
_CHINESE = """query：询问商品、价格、库存、推荐、物流时效或订单进度
request：请商家执行操作，例如取消订单、修改收件信息、预约或到货通知
complaint：表达不满、延误、丢件、签收异常
billing：支付、扣款、发票、退货退款、到账
account：账号、密码、安全验证、个人资料、换绑、注销
technical：软件故障、报错、崩溃、页面异常
greeting：问候、打招呼
feedback：正面评价、称赞、感谢
escalation：明确要求转人工
other：闲聊、无需处理的确认或无关问题"""
_SCHEMA = (
    '{"intent":"<label>","confidence":<0-1>,"reasoning":"<brief reason>",'
    '"entities":{"order_id":[],"product":[],"date":[],"amount":[],"error_code":[]}}'
)


def guided_prompt(
    message: str, context: str, examples: list[Example], aliases: dict[str, str], choices: str
) -> str:
    """Keep example text separate from the label space and from the current request."""
    english = not _HAN.search(message) and re.search(r"[a-zA-Z]", message)
    if english:
        lines = [
            "You classify customer messages for an online store. Assign one intent and extract "
            "entities. Short product names and product advice belong to query.",
            "Categories with examples:",
            _ENGLISH,
        ]
    else:
        lines = ["你是客服意图分析专家。根据当前消息的主要诉求判断唯一意图。", _CHINESE]
    if examples:
        lines.append("Similar examples:" if english else "相似示例：")
        lines.extend(f"{json.dumps(ex.text, ensure_ascii=False)} -> {ex.label}" for ex in examples)
    if aliases:
        lines.append(("Label hints: " if english else "意图提示：") + json.dumps(aliases))
    if context:
        lines.append(context)
    question = json.dumps(message, ensure_ascii=False)
    if english:
        lines.extend(
            [
                f"Customer message: {question}",
                f"Return only JSON: {_SCHEMA}",
                f"Allowed labels: {choices}",
            ]
        )
    else:
        lines.extend([f"用户消息: {question}", f"仅返回 JSON: {_SCHEMA}", f"可选意图: {choices}"])
    return "\n".join(lines)
