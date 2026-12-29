"""Resolve conflicts between information requests and operations, without granting tools.

These tests apply to the current utterance, not to retrieved examples or a model's
generated text. They can refine an ambiguous commerce label, never authorize a
handoff or modify the entities used for an order action.
"""

import re
import unicodedata

# Restrict the question cues to the service clause. "转人工，我想问退款要几天"
# is a request to transfer followed by a question about something else.
_SERVICE = re.compile(
    r"人工|真人|工单|经理|\b(?:agent|supervisor|representative|manager|human|"
    r"customer (?:care|service|support)|live chat|call cent(?:er|re))s?\b",
    re.I,
)
_INFORMATION = re.compile(
    r"如何|怎么(?:样|才能|可以)?(?:转|找|联|接|申请|创|提)|哪些步骤|"
    r"步骤|流程|操作方法|入口|什么条件|需要准备|是否需要|是不是必须|"
    r"(?:上班|下班|工作时间|服务时间|营业时间|几点|在线时间|什么时候在线|联系方式|收费|免费|排队|等待多久|多久回复|怎么收费)|"
    r"(?:转接?(?:到)?(?:人工|真人)(?:客服|服务)?|(?:创建|提交|申请)工单)"
    r"(?:后|前|之前|之后|了|过|的话|是不是|是|代表|意味|要等|要多久|需要|可以|能否|会|能不能|申请|能查|能做)|"
    r"\b(?:how (?:can|do|would) i|how (?:long|much|to)|when|hours?|opening|schedule|"
    r"contact (?:details?|info(?:rmation)?)|fees?|availability)\b",
    re.I,
)
_CLAUSE = re.compile(r"[。！？!?；;，,\n]+")
_DIRECT = re.compile(
    r"(?:请|帮我|给我|现在|我要|我想|麻烦)(?:直接|立刻|帮我|给我)?"
    r"(?:转(?:接)?人工|找人工|找经理|接通真人|创建工单|提交工单)"
    r"|\b(?:connect|transfer) me (?:to|with)\b",
    re.I,
)


# Positive user commands are deliberately narrower than a mention of "人工客服".
# A past event or a conditional question does not authorize a new write.
_CN_TARGET = r"(?:(?:人工|真人)(?:客服|服务|坐席)?(?!智能|秀|剧|工艺|费|成本|审核|操作|翻译)|经理)"
_CONDITIONAL = re.compile(
    r"假如|如果|假设|要是|万一|假使|一旦|到时候|的话|等到|明天再|"
    r"\b(?:if|unless|in case|only when)\b",
    re.I,
)
_CN_COMMAND = re.compile(
    r"(?:^|[，。！？、：；,.!?:;\n]|\s|(?=帮我|给我|替我|麻烦|请转))"
    r"(?:(?:物流|配送|快递|订单|退款|售后|账单|技术|账号|账户|支付|充值)(?:问题|业务)?)?"
    r"(?:你好|您好|请问|可以|能否|能不能|可否|请|麻烦|拜托|现在|申请|有人|帮忙|马上|立刻|赶快|尽快|赶紧|"
    r"我(?:要|想要?|需要|希望|决定|要求)|帮我|给我|为我|替我|让|你们?|直接|再|能够?|快|\s){0,9}"
    rf"(?:(?:转接?(?:到)?|对接|接通|接入|联系|找|接|切换到|呼叫)(?:一下|一个|个|一位|你们的)?{_CN_TARGET}"
    rf"|(?:和|与|跟){_CN_TARGET}(?:联系|沟通|交流|对话|通话)"
    r"|(?:提交|创建|登记|开)(?:一个|一张)?(?:人工)?工单"
    r"|(?:人工|真人)(?:客服|坐席)?(?:处理|接听|跟进|接手|回复)"
    r"|(?:人工(?:客服|坐席|服务)?|真人客服)(?=$|[。！？,.!?，\s]))"
)
_UNCERTAIN = re.compile(
    r"是不是|是否必须|转人工未成功|转人工失败了|"
    r"\b(?:after hours|later|tomorrow|yesterday|earlier)\b",
    re.I,
)
_SERVICE_CONTACT = re.compile(
    r"(?:人工|真人|工单)(?:客服|服务|坐席)?(?:的)?(?:邮箱|电话|号码|在线吗|有吗|在吗|在不在|还在吗)|"
    r"\b(?:agent|representative|human|supervisor|manager|customer (?:care|support|service))"
    r"(?:'s|’s)?\s+(?:e-?mail|phone|number|address)|"
    r"(?:电话|邮箱|号码)(?:是多少|在哪里|怎么找)|\b(?:phone|e-?mail) (?:number|address)\b",
    re.I,
)
_CONNECT_QUALIFIED = re.compile(
    r"(?:真人|人工)(?:客服|坐席)?在吗[，,。？? ]+(?:请|帮我|给我|直接)*(?:接通|转接)(?:一下)?[。？?!！ ]*$"
)


def explicit_handoff_cn(message: str) -> bool:
    if not _SERVICE.search(message) or _CONDITIONAL.search(message):
        return False
    if _CONNECT_QUALIFIED.search(message):
        return True
    return any(
        not re.search(
            r"刚才|之前|昨天|上次|据说|以前|已经|怎么还|(?:人工|真人)(?:客服|坐席)?(?:说|告诉|回复了)",
            c,
        )
        and _CN_COMMAND.search(c)
        and not _UNCERTAIN.search(c)
        and not _INFORMATION.search(c)
        and not _SERVICE_CONTACT.search(c)
        for c in _CLAUSE.split(message)
    )


def handoff_inquiry(message: str) -> bool:
    """A policy, availability or contact question is not authorization to create a ticket."""
    if not _SERVICE.search(message):
        return False
    # The condition can precede a comma and the action can follow it.
    if _CONDITIONAL.search(message):
        return True
    if _CONNECT_QUALIFIED.search(message):
        return False
    mentions = [c for c in _CLAUSE.split(message) if _SERVICE.search(c)]
    info = False
    for clause in mentions:
        if (
            _INFORMATION.search(clause)
            or _SERVICE_CONTACT.search(clause)
            or _UNCERTAIN.search(clause)
        ):
            info = True
        elif _DIRECT.search(clause) or _CN_COMMAND.search(clause):
            return False
    return info


# More specific operations take precedence over generic words like "available",
# "let me know" and "需要". English abbreviations require a token boundary.
_PAYMENT = re.compile(
    r"\b(?:cash[- ]on[- ]delivery|pay (?:at|on|upon) delivery|pay in cash|"
    r"instalments?|installments?|payment (?:plans?|methods?|options?)|"
    r"credit cards?|debit cards?|refunds?|money back|modes? of payment[s]?|down payments?|"
    r"send (?:it |my order |them )?back|(?:start|initiate|request) (?:a )?return|return[s]? policy|"
    r"return (?:this|it|my|the|an|policy|process|shipping|period)|"
    r"(?:product |item )?(?:exchanges?|replacements?))\b"
    r"|货到付款|到付方式|分期(?:付款|支付|免息)|换货|退换|退货运费"
)
_PAYMENT_ABBR = re.compile(r"\b(?:c\.?o\.?d|e\.?m\.?i)s?\b")
_NON_PAYMENT = re.compile(
    r"\b(?:fish|fillets?|interference|electromagnetic|detector|shielding|exchange rate|"
    r"replacement parts?|currency|stock exchange|exchange student|gift exchange)\b"
)
_DELAY = re.compile(
    r"\b(?:delay(?:ed|s)?|overdue|(?:is|arrived|arriving|running) (?:very )?late|"
    r"missed (?:the )?delivery|past due|taking (?:so|too) long|delivery date has passed|"
    r"delivery time has passed|time has passed|lost|slow|"
    r"still (?:waiting|not (?:here|delivered|arrived))|"
    r"(?:not|never|haven't|hasn't|didn't|havent|hasnt|didnt|yet to) "
    r"(?:yet )?(?:receiv(?:e|ed)|arriv(?:e|ed)|deliver(?:ed)?|got|get my))\b"
    r"|物流停滞|迟迟(?:没|未)|还(?:没|未)(?:收到|到货|送到|送达)|一直没送到|一直不(?:发|送)货"
)
_SHIPMENT = re.compile(
    r"\b(?:orders?|parcels?|packag(?:e|es)|shipping|shipments?|item|deliver(?:y|ed|ing)?)\b"
    r"|包裹|快递|配送|物流|订单|发货|到货|送到"
)
_NOT_A_DELAY = re.compile(
    r"\b(?:if|no delays?|without delay|before|not late|promotional|what if|"
    r"refund|verification|password|e-?mail|confirmation|payment|code)\b"
    r"|假如|如果|验证码|退款|支付|款项|没有延误"
)
_ORDER_ACTION = re.compile(
    r"\b(?:plac(?:e|ing)|mak(?:e|ing)|accept(?:ing)?|tak(?:e|ing)) "
    r"(?:(?:a|an|any|new|online|fresh|prepaid|my|the|another|cod) ){0,2}orders?\b|"
    r"\b(?:i(?:'d| would)? (?:like|want|need|wish) to order|"
    r"call me(?: back)?|(?:arrange|schedule|request|need) (?:a )?call ?back|"
    r"customi[sz](?:e|ed|ation|ing)|custom[- ](?:made|sizes?|sized|length|dimensions?)|"
    r"(?:chang(?:e|ing)|modify|alter) (?:the |my )?size|size change|"
    r"(?:resum(?:e|ing)|restart(?:ing)?|start(?:ing)?) (?:your |the |to )?"
    r"(?:servic(?:e|es)|deliver(?:ing|y|ies)|shipping))\b"
    r"|(?:代我|给我|替我|帮我)(?:下单|下个单|下一单|订购|定制|改尺寸)|定做|定制尺寸|安排回电"
)
_ADVICE = re.compile(
    r"\b(?:recommend(?:ation|ations|ed)?|suggest(?:ion|ions)?|advise|advice|"
    r"which (?:product|one|brand|size)|what (?:product|size|brand)|"
    r"best (?:product|way|one)|choose (?:a|an|between)|price|cost|how much|"
    r"available (?:in|at)|items? in stock|franchises?|where (?:to|can i) buy)\b"
    r"|(?:帮我|给我|能否|请|可以)(?:推荐|挑选|介绍)|(?:还|大概)?需要(?:多久|几天|多少天|多长时间)"
)
_PENDING_ACTION = re.compile(
    r"\b(?:cancel|modify|change|update|alert|notify|restock|reserve|remind|"
    r"back in stock|unsubscribe|sign up|book|place|subscribe|order for me)\b"
    r"|帮我(?:修改|取消|预约|退订)|改(?:址|地址)|取消|下单|提醒|通知|预订|预约|怎么办理"
)


_CONFLICT = re.compile(
    r"\b(?:cancel|unsubscribe|stop|edit|correct|reschedule|not interested|don't|do not|"
    r"trial|warranty|chart|benefits|features|price list|how to track)\b"
    r"|不要|不想|不需要|不打算|取消|撤回|保修|尺寸表"
)


def commerce_intent(message: str, label: str) -> str:
    """Return the original decision unless the current turn gives a clearer signal."""
    if label not in {"other", "query", "request"}:
        return label
    text = unicodedata.normalize("NFKC", message).casefold().replace("’", "'")
    text = " ".join(text.split())
    if _SERVICE.search(text) or _CONFLICT.search(text):
        return label
    if _ORDER_ACTION.search(text):
        return "request"
    if (_PAYMENT.search(text) or _PAYMENT_ABBR.search(text)) and not _NON_PAYMENT.search(text):
        return "billing"
    if _SHIPMENT.search(text) and _DELAY.search(text) and not _NOT_A_DELAY.search(text):
        return "complaint"
    if _ADVICE.search(text) and not _PENDING_ACTION.search(text):
        return "query"
    return label
