"""Review ambiguous store intents using positive and competing examples.

These short, authored descriptions define service boundaries, not customer records.
They are embedded at startup, never included in provider prompts or ticket contents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# Distinguish interest from an instruction to transact. Detect existing orders,
# specific operations and negation independently of nearest-neighbour similarity.
_TRANSACTION = re.compile(
    r"\b(?:cancel|refund|exchange|return|replacement|pay|delivery|address|ship|"
    r"subscribe|notify|alert|reserve|restock|custom\w*|place|submit|confirm|book|"
    r"ordered|purchased|charged|checkout|quantity|payment|invoice|update|change|"
    r"add|remove|track|now|immediately|on my behalf|for me|my order|please|help|"
    r"assistance|order number|complete|dispatch|back in stock|by tomorrow|cod|emi|"
    r"\d+ (?:units?|pieces?|packs?|cases?|pcs))\b"
)
_INTEREST = re.compile(
    r"\b(?:want(?:ed)?|plan(?:ning)?|looking|like|interested|hoping) (?:to |in )"
    r"(?:buy(?:ing)?|purchas(?:e|ing)|sell(?:ing)?)\b"
)
_STATUS = re.compile(
    r"\b(?:status|progress|tracking|existing|already|when|why|how (?:long|much)|"
    r"read|view|previous|earlier|policy|history|cost|price|chart|which|cancelled)\b"
)
_DIMENSIONS = re.compile(r"\b\d{1,3}\s*(?:inch(?:es)?|cm|mm|ft)?\s*[x×*]\s*\d{1,3}")
_IMPERATIVE = re.compile(
    r"\b(?:book|cancel|place|reserve|track|reschedule|refund|return|confirm|submit|notify|"
    r"unsubscribe|add|ship|send|edit|change|update|modify|remove|order)\b"
)


def read_only_topic(message: str, original: str) -> str:
    """Use explicit information requests, without granting ticket or order operations."""
    if original not in {"query", "account", "request", "other"} or len(message) > 128:
        return original
    if re.search(
        r"取消|退款|扣款|投诉|换绑|修改|更改|申请|下单|登录|密码|开通|注销|兑换|抵扣|"
        r"人工|客服|工单|如果|假如|不要|不想|不需要|没(?:有)?超时|支付|发票|报错|异常|"
        r"(?:给我|帮我|我要|请|麻烦)(?:直接|现在|马上)?(?:预约|安排|寄件|办理|开店)|"
        r"\b(?:agent|human|ticket|cancel|refund|change|if|unless|not)\b",
        message,
        re.I,
    ):
        return original
    if re.search(r"积分|会员等级|会员权益", message) and re.search(
        r"怎么查|如何查|哪[里儿]|什么地方|查看|有效期|过期|清零|什么时候|还剩|剩余|规则", message
    ):
        return "query"
    if (
        re.search(r"预约|配送|开店|寄件", message)
        and re.search(r"介绍|讲解|讲[一下]|了解|咨询|说明", message)
        and re.search(r"流程|规则|条件|政策|步骤", message)
    ):
        return "query"
    if re.search(r"快递|物流|包裹|配送", message) and re.search(
        r"(?:已经|一直|严重)(?:超时|逾期|晚了|延误)", message
    ):
        return "complaint"
    return original


# A bare word in an unrelated context is never enough to overturn a classifier.
_TOPICS = {
    "interest": (
        "query",
        "I am interested in buying a particular brand of shoes",
        "I'd like to purchase these items from the store",
        "Looking to buy some goods from you",
        "I want to buy this model of phone",
        "I would like to sell merchandise through your store",
        "I would like to buy one of your products",
        "Interested in buying products",
        "I am looking to sell a product online",
        "I want to order the blue shirt you sell",
    ),
    "checkout": (
        "request",
        "Show me how to submit a new order",
        "How do I order a new item from your shop",
        "Please place the order on my behalf",
        "I need assistance ordering something",
        "Help me buy a few items",
        "Can you help me make a purchase",
        "I need to modify an order I have placed",
        "How can I update my delivery address",
    ),
    "fees": (
        "billing",
        "Where can I view the cancellation fee",
        "What penalties apply when ending my contract early",
        "How much is the withdrawal charge",
        "Explain the early termination fees",
        "I need to check my payment options",
    ),
    "review": (
        "feedback",
        "How can I leave a product review",
        "Help me post a comment about my experience with your business",
        "How do I give feedback on an item",
        "I want to share my opinion on a service",
    ),
    "claim": (
        "complaint",
        "I need help to lodge a consumer complaint",
        "Where can a customer file a claim against the company",
    ),
    "subscription": (
        "request",
        "Help me subscribe to the mailing list",
        "How can I register to get your newsletter",
    ),
    "custom": (
        "request",
        "Can you make it in my own dimensions",
        "I would like to customize the size of the product",
        "I need a nonstandard width and length",
        "I need a mattress made in size 120 x 195 cm",
        "I would like this product in 45 x 80 inches",
    ),
    "callback": (
        "request",
        "Could you call me on the phone",
        "I would like to schedule a callback",
    ),
    # Competing topics can suppress an override, but cannot grant an action.
    "keep": (
        "",
        "When is my existing order due to arrive",
        "Which size should I choose",
        "How can I see the product's reviews",
        "I have a question about the price of the item",
        "I want updates when the product is available again",
        "What are the dimensions of the product",
        "I have a problem paying for my purchase",
        "Please cancel a previous purchase",
        "Tell me the phone number to call",
    ),
}
_ANCHORS = {
    "checkout": re.compile(
        r"\b(?:how (?:can|do|could) i order|how to order|"
        r"(?:edit|change|modify|update) (?:my |the )?(?:order|(?:delivery |shipping )?address)|"
        r"(?:assist\w*|help).{0,32}(?:buy|purchas\w*|acquir\w*|ordering))\b"
    ),
    "fees": re.compile(r"\b(?:fees?|penalt(?:y|ies)|charges?|payment (?:options|methods))\b"),
    "review": re.compile(r"\b(?:review|comment|opinion|feedback)\b"),
    "claim": re.compile(r"\b(?:complaint|claim|grievance)\b"),
    "subscription": re.compile(r"\b(?:newsletters?|mailing list)\b"),
    "custom": re.compile(r"\b(?:customi[sz]\w*|custom|nonstandard|made to measure)\b"),
    "callback": re.compile(r"\b(?:call me|call ?back)\b"),
}


def contrast_text(message: str) -> str:
    """Delexicalize the product slot only when a statement of interest supplies one."""
    match = _INTEREST.search(message)
    if match and not _TRANSACTION.search(message) and not _DIMENSIONS.search(message):
        if re.search(r"[a-z]", message[match.end() :]) and not _STATUS.search(message):
            return message[: match.end()] + " products in the store"
    return message


@dataclass(frozen=True)
class Match:
    topic: str
    similarity: float
    margin: float

    def resolve(self, text: str, original: str) -> str:
        if self.topic == "keep" or original not in {"other", "request", "query"}:
            return original
        if (
            self.similarity < 0.50
            or self.margin < 0.04
            or re.search(
                r"\b(?:would|should|is|was|could|ca|do|does|did|have|has|wo)n['’]?t\b|"
                r"\b(?:avoid|except|instead|previously|yesterday)\b",
                text,
            )
        ):
            return original
        if self.topic == "interest":
            if not _INTEREST.search(text) or _TRANSACTION.search(text) or _DIMENSIONS.search(text):
                return original
        elif self.topic == "custom" and _DIMENSIONS.search(text) and not _STATUS.search(text):
            if not re.search(r"\b(?:want|need|require|make|fit)\b", text) or not re.search(
                r"(?<![a-z])(?:size|length|width|height|require|make)\b", text
            ):
                return original
        elif not _ANCHORS[self.topic].search(text):
            return original
        if self.topic in {"fees", "review", "claim"} and _IMPERATIVE.search(text):
            return original
        if self.topic in {
            "checkout",
            "custom",
            "callback",
            "subscription",
            "review",
        } and _STATUS.search(text):
            return original
        if self.topic == "subscription" and not re.search(
            r"\b(?:sign up|subscribe|join|register)\b", text
        ):
            return original
        if self.topic == "review" and not re.search(
            r"\b(?:leave|leaving|give|giving|post|write|share|submit|send|provide)\b", text
        ):
            return original
        return _TOPICS[self.topic][0]


class ContrastIndex:
    """Max score per topic, then compare the best two different topics."""

    def __init__(self, encoder, normalize, dimension):
        rows = [
            (topic, normalize(text))
            for topic, (_, *examples) in _TOPICS.items()
            for text in examples
        ]
        self.names, texts = zip(*rows, strict=True)
        self.vectors = np.asarray(encoder(list(texts)), dtype=np.float32)
        if self.vectors.shape != (len(rows), dimension) or not np.allclose(
            np.linalg.norm(self.vectors, axis=1), 1, atol=1e-4
        ):
            raise ValueError("Invalid intent contrast embeddings")
        self.vectors.flags.writeable = False

    def match(self, vector: np.ndarray) -> Match:
        scores = np.einsum("ij,j->i", self.vectors, vector)
        best = int(scores.argmax())
        topic = self.names[best]
        runner_up = max(v for key, v in zip(self.names, scores, strict=True) if key != topic)
        return Match(topic, float(scores[best]), float(scores[best] - runner_up))
