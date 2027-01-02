"""Second opinions on the current service problem. Never used to authorize writes."""

from __future__ import annotations

import re

from echomind.intent.service import _INFO, _REFUSAL, _REPORTED, _text, wants_person

# Repair only a small, closed vocabulary within a speech request. Neither patched
# text nor a training example may be passed to ticket or order tools.
_SPEECH_WORDS = (
    "contact",
    "talk",
    "speak",
    "speaking",
    "chatting",
    "talking",
    "connect",
    "reach",
    "agent",
    "person",
    "human",
    "someone",
    "somebody",
    "operator",
    "assistant",
    "representative",
    "customer",
    "support",
    "service",
    "executive",
    "supervisor",
)
_NO_CONTACT = re.compile(
    r"\b(?:if|unless|later|yesterday|already|previously|instead of talking|without|never|"
    r"hours?|schedule|wait|fees?|cost|charge|phone|number|email|address|call me|"
    r"information|details|bot agent|policy|translator|available|availability|automated|"
    r"insurance|travel|bank|teacher|doctor|lawyer|financial|medical|technical expert|"
    r"real estate|property|software|ai|sales|virtual|earlier|quote|example|translation)\b|"
    r"[“”\"「」『』]|如果|之前|刚才|昨天|上次|以前|收费|电话|号码|邮箱|时间|怎么|如何|流程|能否预约"
)
_BOT_ONLY = re.compile(
    r"\b(?:i )?(?:do not|don'?t) (?:want|need) (?:to (?:talk|speak|chat) (?:to|with) )?"
    r"(?:a |the |this )?(?:chat ?bot|bot|robot)\b[, .!]*|"
    r"(?:不要|不用|不想|不需要)(?:再)?(?:跟|和|用)?机器人(?:客服)?(?:聊天|聊|说话|回答|回复)?[，。! ]*"
)
_FAILURE = re.compile(
    r"\b(?:i )?(?:can'?t|cannot|can not|unable to|couldn'?t|having trouble|struggling to)"
    r"\s*(?=(?:talk|speak|chat|contact|connect|reach|get in touch)\w*\b)"
)
_CHINESE_FAILURE = re.compile(
    r"(?:联系不上|找不到|没法联系|无法联系|接不通|转不了|无法转接|转不到|接不上|没法接通)"
    r"(?:你们的|一个|任何|到)?(?:人工(?:客服|坐席)?(?!智能)|真人客服|客服专员|客服主管)|"
    r"(?:人工(?:客服|坐席)|真人客服)(?:一直|怎么也|总是|根本)?(?:联系不上|接不通|转不了|接不上|没人接)"
)
_EXPERT = re.compile(
    r"\b(?:should|can|could|may) i (?:speak|talk|chat) (?:to|with) (?:an? |your )?(?:expert|specialist)\b"
)
_WANT = re.compile(
    r"(?:please )?(?:i )?(?:want|need|would like) (?:a |an )?(?:somebody|someone|person|operator|assistant)"
    r"(?: (?:please|to help me))?[.?!]*"
)


def _near(word, key):
    if len(word) == len(key):
        diff = [i for i, c in enumerate(word) if c != key[i]]
        return len(diff) == 1 or (
            len(diff) == 2
            and diff[1] == diff[0] + 1
            and word[diff[0]] == key[diff[1]]
            and word[diff[1]] == key[diff[0]]
        )
    a, b = (word, key) if len(word) > len(key) else (key, word)
    return len(a) == len(b) + 1 and any(a[:i] + a[i + 1 :] == b for i in range(len(a)))


def _repair(match):
    word = match[0]
    if word in _SPEECH_WORDS:
        return word
    options = [x for x in _SPEECH_WORDS if len(x) >= 5 and _near(word, x)]
    return options[0] if len(options) == 1 else word


def _base_contact(message: str) -> bool:
    """A failed contact or a request with a typo may justify *offering* support."""
    if len(message) > 384:
        return False
    text = _text(message)
    if _NO_CONTACT.search(text) or _REPORTED.search(text):
        return False
    text = _BOT_ONLY.sub(" ", text).strip()
    if not text or _INFO.search(text):
        return False
    # Inability negates success, not willingness. A second denial still vetoes.
    text = _FAILURE.sub("", text)
    if _REFUSAL.search(text) or re.search(r"\b(?:no|not|avoid|don't|dont)\b|别|拒绝|取消", text):
        return False
    if _CHINESE_FAILURE.search(text) or _EXPERT.search(text) or _WANT.fullmatch(text):
        return True
    if re.search(r"[\u4e00-\u9fff]", text):
        return wants_person(text)
    if not re.search(r"[a-z]", text) or not re.search(
        r"\b(?:to|with|an?|the|talk|chat|contact|speak|connect|reach|direct|through)\b", text
    ):
        return False
    text = re.sub(r"\b(an?)(?=agent\b|operator\b|assistant\b|person\b)", r"\1 ", text)
    text = re.sub(r"\b[a-z]{4,15}\b", _repair, text)
    text = re.sub(r"\bna (?=assistant|agent|operator)", "an ", text)
    text = re.sub(r"\b(speak|talk|chat) t[a-z] (an? )", r"\1 to \2", text)
    return wants_person(text)


_DEPARTMENT = re.compile(
    r"\b(?:customer|client) (?:support|assistance|care|service|services)\b|客服部门|客服中心"
)
_TEAM_ACTION = re.compile(
    r"\b(?:speak|call|talk|contact|reach|phone|chat|connect|mail|email|number|helpline|"
    r"addresses?|telephone|channel|put|assistance|help)\w*\b|联系|致电|咨询|电话|邮箱"
)
_NEGATIVE = re.compile(
    r"\b(?:poor|bad|awful|useless|rude|pathetic|disappointed|terrible|complain\w*|"
    r"never|refund\w*|unhappy|missing|waste|failed|nobody|wrong)\b|差劲|太差|投诉|没收到|退款"
)
_REVIEW_ACTION = re.compile(
    r"\b(?:writ(?:e|ing)|shar(?:e|ing)|submitt?ing|submit|send(?:ing)?|leav(?:e|ing)|"
    r"giv(?:e|ing)|post(?:ing)?|provid(?:e|ing)|add(?:ing)?)\b(?: [a-z]+){0,5} "
    r"(?:comment|feedback|review|opinion)\b"
)
_ACTION = re.compile(
    r"\b(?:can|could|may) i (?:have|get|arrange|schedule) (?:a |the )?delivery "
    r"(?:by|on|at|before|after|of|tomorrow|today)\b|"
    r"\b(?:can|could|may) i (?:get|have) (?:it|this|them) (?:by |before )?(?:today|tomorrow)\b|"
    r"\b(?:get|have) (?:[a-z]+ ){1,4}delivered (?:at|to) (?:my )?home\b|"
    r"\b(?:swap|add|remove|replace) (?:[a-z]+ ){0,5}(?:to|in|from|of) (?:my |the )?(?:order|purchase)\b|"
    r"\b(?:customi[sz]e|customise|customi[sz]ing|customi[sz]ation|custom[- ]size)\b|"
    r"(?:请|帮我|我要|我想)(?:安排|预约|改成|定制|修改)(?:一下)?(?:明天|今天|上门|送货|尺寸|订单)"
)
_BLOCK = re.compile(
    r"\b(?:if|unless|why|fees?|price|cost|charge|refund|cancel|receipt|return|failed|"
    r"charged|tracking|verification|payment|wrong|never|unable|don'?t|not|without|policy|"
    r"free|warranty|trial|benefits|limitations|rules|guarantee|terms|conditions)\b|"
    r"如果|假如|不要|不需要|不用|取消|投诉|退款|费用|多少钱|如何|怎么"
)
# "Looking to" and "interested in" already have a separate contrastive vote.
_INTEREST = re.compile(r"\b(?:want|would like) to (?:buy|purchase)\b")
_TRANSACTION = re.compile(
    r"\b(?:place|submit|make|complete|order|cart|checkout|reserve|for me|"
    r"cancel|subscribe|unsubscribe|confirm|change|modify|send|book|deliver|add|register)\b"
)


def commerce_review(message: str, original: str) -> str:
    """Keep concrete business tasks ahead of broad department or shopping words."""
    if len(message) > 512 or original not in {"query", "request", "other", "feedback"}:
        return original
    text = _text(message)
    if _REVIEW_ACTION.search(text) and not _NEGATIVE.search(text) and not _BLOCK.search(text):
        return "feedback"
    if original == "feedback":
        return original
    if _DEPARTMENT.search(text) and _TEAM_ACTION.search(text):
        if not _NEGATIVE.search(text) and not _TRANSACTION.search(text):
            return "query"
        return original
    if original == "request" and re.search(r"\bif i (?:place|make) (?:an? )?order\b", text):
        return "query"
    if _BLOCK.search(text):
        return original
    if _ACTION.search(text):
        return "request"
    if (
        original == "request"
        and _INTEREST.search(text)
        and not _TRANSACTION.search(text)
        and not re.search(r"\b(?:help me|now)\b", text)
    ):
        return "query"
    return original


# A strong complaint about the interaction can merit an offer of human support.
# Exclude unresolved substantive tasks and requests to file or inspect a grievance.
_SESSION_FAILURE = re.compile(
    r"\b(?:useless|pointless|hopeless|unhelpful|unacceptable|pathetic|waste of (?:my |our )?time|"
    r"no one (?:helps|answers|responds)|nobody (?:helps|answers|responds))\b"
)
_NON_SERVICE = re.compile(
    r"\b(?:product|item|purchase|parcel|package|delivery|shipping|app|website|store|"
    r"complain\w*|file|order id|support ticket|invoice|refund|cancel|payment|login|"
    r"account|password|phone|broken|damaged|agent|robot|not|no need|don'?t|never|without)\b"
)


def breakdown_evidence(message: str, label: str) -> str:
    """Return a short service clause for a second, local vote. Never a write signal."""
    text = _text(message)
    if (
        label != "complaint"
        or len(text) > 140
        or not _SESSION_FAILURE.search(text)
        or _NON_SERVICE.search(text)
        or _REFUSAL.search(text)
        or _INFO.search(text)
        or re.search(r"\d|[?\"“”]", text)
    ):
        return ""
    if not re.search(
        r"\b(?:you|your|u|service|support|chat|help|staff|response|assistant)\b", text
    ):
        if not re.fullmatch(r"(?:this is |a |what a )?waste of (?:my |our )?time[.!]*", text):
            return ""
    # In mixed messages, vote on a grammatical service phrase, not on
    # incidental nouns such as the kind of order. Concrete issues veto above.
    phrase = re.search(
        r"\b(?:useless|unhelpful|unacceptable|pathetic|hopeless) (?:customer )?(?:service|support)\b",
        text,
    )
    return phrase[0] if phrase else text


# Negation of knowledge does not mean a refusal to speak. Remove only this phrase.
_UNCERTAIN = re.compile(
    r"\b(?:i )?(?:do not|don't|dont) (?:know|understand) (?=how\b|what to do\b|anything\b)"
)
_DENIAL = re.compile(
    r"\b(?:no|not|don't|dont|stop|refuse|decline|avoid|hate|cancel|bot|robot|automated|"
    r"connected|called|complaint|status|courier|refund|shipping|never|nobody)\b"
)
_JOINED = re.compile(
    r"\b(live|real|human|support|service|an|the)(agent|operator|representative|assistant|person)\b"
)
# Short words must occur within the complete speech grammar and retain their
# anchor letters. For example, "no" must never be read as the connector "to".
_TO = re.compile(
    r"\b(speak|talk|chat|speaking|talking|chatting|connect|direct|transfer|reach|contact)"
    r" (?:me )?(?:t[a-z]o|to[a-z]|[a-z]to|tome|wtih|wiht|wit) "
)
_ARTICLE = re.compile(r"\b(?:ann|na|aa) (?=operator\b|assistant\b|agent\b|executive\b)")
_LIVE = re.compile(
    r"\b(?:li[a-z]ve|liv[a-z]e|l[a-z]ive) (?=agent\b|operator\b|person\b|assistant\b)"
)


def _spelling_contact(message: str) -> bool:
    """Require a complete speech phrase after repair. Only the original message can grant consent."""
    if len(message) > 240:
        return False
    text = _text(message)
    if (
        not text.isascii()
        or _INFO.search(text)
        or _REPORTED.search(text)
        or _NO_CONTACT.search(text)
    ):
        return False
    stripped = _UNCERTAIN.sub("", text)
    if _REFUSAL.search(stripped) or _DENIAL.search(stripped):
        return False
    fixed = _JOINED.sub(r"\1 \2", stripped)
    fixed = _TO.sub(r"\1 to ", fixed)
    fixed = _ARTICLE.sub("an ", fixed)
    fixed = _LIVE.sub("live ", fixed)
    if fixed == text:
        return False
    fixed = re.sub(r"\b[a-z]{4,15}\b", _repair, fixed)
    return wants_person(fixed)


def contact_intent(message: str) -> bool:
    return _base_contact(message) or _spelling_contact(message)
