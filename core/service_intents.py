"""Conservative second opinions on the current turn. No ticket permissions here."""

from __future__ import annotations

import re
import unicodedata


def _text(message: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", message).casefold().replace("’", "'").split())


# A request to speak to a person and a request for contact details need different
# answers. In particular, "customer service" alone denotes a department.
_PERSON = (
    r"(?:agents?|representative|operator|supervisor|manager|executive|human|"
    r"person|someone|somebody|assistant|real people)"
)


def _misspellings(word: str) -> set[str]:
    """One dropped letter or swapped pair. Only used inside a service phrase."""
    omissions = {word[:i] + word[i + 1 :] for i in range(len(word))}
    return omissions | {
        word[:i] + word[i + 1] + word[i] + word[i + 2 :] for i in range(len(word) - 1)
    }


_ROLE_TYPOS = {
    typo: word
    for word in ("agent", "operator", "assistant", "customer", "representative", "executive")
    for typo in _misspellings(word)
}
_SPEECH = re.compile(
    r"\b(?:speak(?:ing)?|talk(?:ing)?|chat(?:ting)?|connect(?:ing)?|contact(?:ing)?|"
    r"reach(?:ing)?|get in touch|transfer|put|direct|pass|route|escalate)\b"
    r"(?: (?:me|to|through|with|over|a|an|the|your|some|real|live|actual|human|"
    r"support|service|care|customer|customer's|coust[a-z]{2,6}|damn|bloody|"
    rf"fucking|goddamn)){{0,7}} {_PERSON}\b"
)
_PERSON_ONLY = re.compile(
    rf"(?:a |an |the )?(?:chat|live|support|real|human|customer service) {_PERSON}"
    r"(?: please)?[.!?]*"
)
_CN_SPEECH = re.compile(
    r"(?:想|要|需要|能否|能不能|可以|麻烦|请|帮我|帮忙|叫|换|找|转|接|让|给我)"
    r"(?:再|现在|直接|我|请|帮我|接通|联系|转接|让|给|找|安排|和|跟|与|换|个|一个|一位|到|你们的){0,5}"
    r"(?:真人(?!秀|剧|电影)(?:客服|坐席)?|人工(?:客服|坐席|服务)|客服专员|"
    r"客服主管|坐席人员|活人|人工接听)|"
    r"(?:和|跟|与)(?:个|一位|你们的)?(?:真人|人工|客服专员|客服主管)(?:聊|说|谈|沟通|交流)"
)
_INFO = re.compile(
    r"\b(?:if|unless|tomorrow|later|yesterday|previously|already|said|told|asked|"
    r"hours?|fees?|costs?|phone|number|address|availability|available|open|"
    r"contact (?:details|info)|e-?mail address|how (?:long|much)|when|policy|"
    r"translate|example|quote|virtual|ai|digital|automated|personal assistant|"
    r"what (?:does|is)|third party|sales rep|shipping agent|travel agent|insurance agent|"
    r"else|from (?:the )?(?:bank|store|courier)|about (?:the )?process)\b|"
    r"如果|假如|要是|万一|到时候|之前|已经|上次|昨天|刚才|说过|告诉我|原话|"
    r"明天|以后|下次|等会|稍后|流程|步骤|入口|费用|收费|付费|免费|电话|邮箱|号码|"
    r"营业|几点|在线吗|在吗|多久|怎么转|如何|申请条件|什么意思|翻译|机器人客服"
)
_REFUSAL = re.compile(
    r"\b(?:without|avoid|never|no (?:need|more|agent|human|operator)|"
    r"(?:not|don'?t|can'?t|cannot|won'?t|wouldn'?t) (?:want|need|wish|like|let|connect|"
    r"transfer|speak|talk|chat|contact|help|put|direct|route|pass)|stop (?:trying|asking))\b|"
    r"不(?:想|要|必|需|用|打算|希望|同意)|别(?:再|帮我|给我|转|找|叫)|无需|拒绝|暂缓|取消转"
)
_REPORTED = re.compile(
    r"\b(?:spoke|talked|contacted|connected|trying to avoid|need(?:ed)? to know (?:the )?hours)\b|"
    r"转过|转了|接过|接了|刚刚|(?<![和与跟])(?:人工|真人|主管|专员)(?:客服|坐席)?(?:说|给|发|告诉|答复|回复了)"
)


def wants_person(message: str) -> bool:
    """Additional human-contact intent. Callers must ask for an explicit confirmation."""
    text = _text(message)
    if not text or len(text) > 512 or _INFO.search(text) or _REPORTED.search(text):
        return False
    if _REFUSAL.search(text) or re.search('[“”"「」『』]', text):
        return False
    if re.search("[a-z]", text):
        text = re.sub(r"\b[a-z]{4,14}\b", lambda m: _ROLE_TYPOS.get(m[0], m[0]), text)
    return bool(_SPEECH.search(text) or _PERSON_ONLY.fullmatch(text) or _CN_SPEECH.search(text))


def incomplete_contact(message: str) -> bool:
    """A bare request to talk needs corroboration from the optional example bank."""
    return bool(
        re.fullmatch(
            r"(?:(?:hi|hello|please) )?(?:i )?(?:want|need|would like|wish) "
            r"(?:to )?(?:speak|talk|chat)(?: please)?[.!?]*",
            _text(message),
        )
    )


def qualified_contact(message: str) -> bool:
    """Prevent a new ticket through a role missing from the original service vocabulary."""
    text = _text(message)
    if not re.search(
        r"\b(?:person|operator|assistant|executive|someone|somebody)\b|客服主管|客服专员|活人", text
    ):
        return False
    return bool(
        _REFUSAL.search(text)
        or re.search(
            r"\b(?:if|unless|tomorrow|later|yesterday|after hours|fees?|contact details)\b"
            r"|如果|假如|要是|下次|明天|稍后|联系方式|收费",
            text,
        )
    )


# "I don't know how to file ..." is a procedural complaint. Do not throw the
# entire turn away because of a negation that modifies "know", not "file".
_FILE = re.compile(
    r"\b(?:file|filing|make|making|submit|submitting|raise|raising|lodge|lodging|"
    r"register|registering|send|sending|place|placing|open|report|put in)\b"
    r"(?: [a-z]+){0,4} (?:complaint|grievance|reclamation|customer claim|consumer claim)\b|"
    r"\b(?:how|where|want|need|wish|help|like)\b.{0,35}\b(?:complain|complaint|reclamation)\b|"
    r"(?:想要?|要|申请|发起|提交|如何|怎么|哪里|帮我|要求|正式|打算)(?:进行|发起|提出|提交)?投诉|"
    r"投诉(?:渠道|入口|途径|流程|你们|服务态度|快递员|配送员)"
)
_FILE_EXCLUSION = re.compile(
    r"\b(?:previous|past|already|existing|withdraw|cancel|track|status|resolved|closed|"
    r"insurance|warranty|tax|damage claim|no complaints?|never|without|avoid|"
    r"(?:not|don'?t|wouldn'?t) (?:want|need|wish|like|file|lodge|make|submit|raise|complain))\b|"
    r"不(?:想|要|用|会|打算|准备)|别|无须|无需|不是|没有|撤回|取消|进度|状态|已(?:经)?投诉|投诉过"
)
_MISSING = re.compile(
    r"\b(?:not|never|no|haven'?t|hasn'?t|didn'?t|yet to) (?:yet |been |ever )?"
    r"(?:receiv(?:e|ed)|reciev(?:e|ed)|got|gotten|arriv(?:e|ed)|deliver(?:ed)?|here)\b|"
    r"\b(?:nothing (?:arrived|came)|still (?:waiting|missing)|has gone missing|"
    r"not (?:at|outside) my door)\b|没(?:有)?(?:收|拿|送)到|未(?:收到|送达)|没见到|找不到包裹"
)
_GOODS = re.compile(
    r"\b(?:orders?|parcels?|packag(?:e|es)|items?|products?|shipment|delivery|goods)\b|"
    r"快递|包裹|物流|货物|商品|订单|配送|签收|送达"
)
_CONTRADICTION = re.compile(
    r"\b(?:marked|says?|shows?|showing|message|notified|notification)\b.{0,72}\bdelivered\b|"
    r"(?:显示|通知|提示|标记|短信|已经|已)(?:已|我|经|被|为|成功|本人|您|订单){0,6}(?:签收|送达|妥投)"
)
_WAIT = re.compile(
    r"\b(?:been|wait(?:ed|ing)|over|past|almost|last|for) "
    r"(?:(?:a|an|one|two|three|several|many|\d+) )?(?:days?|weeks?|months?)\b|"
    r"(?:等了|过去|已经|都|将近|快)(?:[一二两三四五六七八九十几多\d]+|半)(?:天|周|个?月)"
)
_UNRESOLVED = re.compile(
    r"\b(?:still|no (?:update|sign|progress|response)|not clear|nothing|no news|waiting)\b|"
    r"还没|未到|没动静|没消息|无进展|没有进展|没更新|没有更新|没下文|未处理|无人处理|没解决|不发货"
)
_PROTECT = re.compile(
    r"\b(?:refund|return|cancel|verification|confirmation|e-?mail|invoice|payment|"
    r"money|password|code|otp|receipt|replacement|address change)\b|"
    r"退款|退货|取消订单|改地址|验证码|确认码|发票|支付|扣款|密码|登录"
)
_CONDITION = re.compile(
    r"\b(?:if|unless|suppose|hypothetical|what happens|in case|would happen)\b|"
    r"如果|假如|万一|要是|假设|会不会|还没下单"
)
_REVIEW = re.compile(
    r"\b(?:write|share|post|leave|give|submit|send|add|publish)\b(?: [a-z]+){0,5} "
    r"(?:review|opinion|feedback|comment)\b|(?:写|发表|提交|发布)(?:个|一下|商品)?评价"
)


def service_label(message: str, original: str) -> str:
    """Use corroborating action/object or elapsed-time/problem cues, never bare dates."""
    if (
        original not in {"query", "request", "other", "complaint", "feedback", "billing"}
        or len(message) > 768
    ):
        return original
    text = _text(message)
    filing = _FILE.search(text)
    if filing and not _FILE_EXCLUSION.search(text) and not _PROTECT.search(text):
        return "complaint"
    if original == "billing":
        return original
    if original == "complaint" and re.search(
        r"(?:撤回|取消|不想|不要|不用|查看|查询).{0,5}投诉|投诉(?:进度|状态)|"
        r"\b(?:withdraw|track|status of|cancel) (?:my |the )?complaint\b|"
        r"\b(?:order confirmation|verification code|confirmation e-?mail)\b",
        text,
    ):
        return "query"
    if _PROTECT.search(text):
        return original
    if original == "complaint" and re.search(
        r"\b(?:which|what) (?:size|brand|model|color|colour) (?:do|should|can|could) i "
        r"(?:buy|choose|order|pick|get)\b|(?:选|买|订)(?:什么|哪个|哪种)(?:型号|尺寸|颜色|尺码)",
        text,
    ):
        return "query"
    if _REVIEW.search(text) and not re.search(
        r"\b(?:complaint|bad|poor|awful|negative|wrong|terrible|damaged)\b|投诉|差评|不满", text
    ):
        return "feedback"
    missing = _MISSING.search(text)
    # A specific delivery notification contradicts the first-person report.
    # A purely hypothetical future failure is a policy question.
    if _CONDITION.search(text) and not (
        missing and _CONTRADICTION.search(text) and re.search(r"\bi (?:did|have) not\b|我却", text)
    ):
        return "query" if original == "complaint" and _GOODS.search(text) else original
    if _GOODS.search(text) and (missing or (_WAIT.search(text) and _UNRESOLVED.search(text))):
        return "complaint"
    return original
