"""Small, auditable Chinese support glossary for the keyword branch of retrieval."""

import re

# Expand both sides. Keep the raw vector input unchanged so existing indexes remain valid.
_SYNONYMS = (
    ("退款", "退钱", "退费", "返款", "退款项", "refund"),
    ("运费", "邮费", "快递费", "邮资"),
    ("退货", "寄回", "退回商品"),
    ("质量", "瑕疵", "缺陷"),
    ("配送", "快递", "寄送", "送达", "送货"),
    ("账户", "账号", "帐号", "帐户"),
    ("密码", "口令", "password"),
    ("崩溃", "闪退", "死机", "crash"),
    ("登录", "登陆", "login"),
    ("加载慢", "卡顿", "加载太慢"),
    ("支付", "付款", "付钱"),
    ("积分", "积点"),
)
_STOP = {
    "可以",
    "请问",
    "提供",
    "收到",
    "什么",
    "怎么",
    "如何",
    "需要",
    "用户",
    "我的",
    "能否",
    "一直",
    "普通",
    "了解",
    "麻烦",
    "帮我",
    "确认",
    "知道",
    "说明",
    "相关",
    "规则",
    "详细",
    "说说",
    "一下",
    "问题",
    "吗",
    "呢",
}

# Shared nouns alone cannot substantiate a policy for a specific operation.
_OPERATIONS = (
    ("发票", "开票", "专票", "普票"),
    ("注销", "销户", "删除账号", "删除账户"),
    ("转让", "转赠", "赠送"),
    ("海外", "国际", "境外", "跨境"),
    ("保价", "保值"),
    ("货到付款", "到付"),
    ("补差价", "退差价", "价保", "保价退款"),
    ("挂失", "报失"),
    ("换货", "更换商品"),
)


# A related article is not evidence for a requested service. These are positive
# source requirements, not a list of questions to reject. Imported text that
# covers the named operation is immediately eligible for retrieval.
_DETAILS = (
    ("优惠券", "优惠码", "代金券", "店铺券", "购物券", "折扣券", "兑换券", "退券", "补券", "返券"),
    ("礼品卡", "储值卡", "购物卡"),
    ("保修", "质保", "维修期"),
    ("退差额", "价格保护", "退差价", "补差价", "价保"),
    ("拆单", "分单", "拆分发货", "拆包发货", "分箱", "分开发货", "分包裹"),
    ("合并发货", "订单合并", "合并订单", "合单", "合箱"),
    ("导出", "批量下载", "下载明细", "下载记录"),
    ("自提柜", "快递柜", "取件柜", "寄存柜"),
    ("签收凭证", "签收照片", "签收底单", "签收证明", "签收回单"),
    ("指定快递", "指定物流", "选择快递公司", "指定承运", "指定配送商"),
    ("预约配送", "定时配送", "预约送货", "指定送达时间"),
    ("人脸", "刷脸", "面容识别"),
    ("指纹", "指纹识别"),
    ("扫码登录", "扫码认证", "扫码授权", "扫码登陆"),
    ("招聘", "应聘", "入职", "招募", "投递简历"),
    ("提现", "换现金", "兑换现金", "折现"),
    ("返现", "返利", "现金返还"),
    ("赔偿", "补偿金", "索赔", "理赔"),
    ("恢复积分", "积分恢复", "补回积分", "找回积分", "积分延期"),
)
# Match separated verbs and objects in the same service clause.
_RELATIONS = (
    (re.compile(r"(?:拆|分)(?:成|为|开).{0,8}(?:箱|包裹|寄|发货|送货)"), "拆单"),
    (re.compile(r"(?:下载|保存).{0,8}(?:表格|明细|文件|账单|记录)"), "导出"),
    (re.compile(r"(?:指定|自选|选择).{0,8}(?:快递|物流|承运|配送商)"), "指定快递"),
    (re.compile(r"(?:预约|指定).{0,10}(?:送货|送达|派送|配送|收货)"), "预约配送"),
    (re.compile(r"(?:积分|积点).{0,12}(?:恢复|延期|补回|找回)"), "恢复积分"),
)
_NEGATED_TOPIC = re.compile(
    r"(?:不问|不是问|不想问|不用|无需|不需要|不考虑|不打算|不用管|不想|先不|别提)(?:再|问|咨询|申请|了解|办理|使用|开|办|谈|要|给我|这个|我的){0,3}$"
)
_ASKS_POLICY = re.compile(
    r"[?？]|怎么|能否|可以|如何|是否|支持|收费|多久|几点|想知道|办理|申请|帮我|需要|请问|多少|什么时候|有没有"
)


def _active(clause: str, start: int) -> bool:
    # In a yes/no question the operation is still the subject. A change of
    # subject in a separate clause can instead explicitly discard the topic.
    prefix = clause[max(0, start - 36) : start]
    return bool(
        re.search(r"(?:不需要|不用|无需)(?:开|办|使用)?$", prefix) and clause.endswith(("吗", "么"))
    ) or not _NEGATED_TOPIC.search(prefix)


def _requested(query: str, groups):
    requirements = []
    for clause in re.split(r"[，。！？；,.!?;\n]", query):
        for group in groups:
            if group in requirements:
                continue
            if any(
                _active(clause, match.start())
                for term in group
                if term in clause
                for match in re.finditer(re.escape(term), clause)
            ):
                requirements.append(group)
    return requirements


def detail_requirements(query: str) -> list[tuple[str, ...]]:
    if not _ASKS_POLICY.search(query):
        return []
    # A payment instrument in the background of a separate question need not be
    # mentioned by the answer (e.g. “用优惠券下单了，退款多久能到账”).
    query = re.sub(
        r"(?:使用|用了?|通过)(?:店铺券|代金券|优惠券|购物券|礼品卡)(?:下单|支付|买了|购买|付的款)[了的]?[，,]",
        "",
        query,
    )
    required = _requested(query, _DETAILS)
    for clause in re.split(r"[，。！？；,.!?;\n]", query):
        for pattern, action in _RELATIONS:
            match = pattern.search(clause)
            if match and _active(clause, match.start()):
                group = next(item for item in _DETAILS if item[0] == action)
                if group not in required:
                    required.append(group)
    return required


def terms(text: str) -> set[str]:
    """The stable vocabulary used for ngram_v1 vectors."""
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.lower())
    tokens = set()
    for word in words:
        if word.isascii() or len(word) == 1:
            tokens.add(word)
        else:
            tokens.update(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


_COMMON_EN = frozenset(
    "a an the i me my we you your our and or to as of at from by on between over for in with into "
    "it its this that there is am are be was were been do does did has have had can will would "
    "should could what why how which where when who if s".split()
)


def content_terms(tokens: set[str]) -> set[str]:
    """Remove common English function words from the FTS query, preserving all other terms."""
    return tokens - _COMMON_EN or tokens


def concepts(text: str) -> set[str]:
    """Canonical product vocabulary, distinct from incidental bigrams."""
    text = text.lower()
    return {group[0] for group in _SYNONYMS + _OPERATIONS if any(t in text for t in group)}


def lexical_terms(text: str) -> set[str]:
    text = text.lower()
    tokens = {t for t in terms(text) if len(t) > 1 or t.isascii()}
    tokens.update(concepts(text))
    return tokens - _STOP


# Split conversational filler before making bigrams. Dropping only the completed
# tokens would keep spurious boundary pairs such as "要提" in "需要提供".
_FILLER = re.compile(r"请问|麻烦|帮我|能否|如何|怎么|了解|确认|一下|需要|提供|知道|什么")
_RETURN = r"(?:退货|寄回|退件|寄还|退回商品)"
_FEE = r"(?:邮费|邮资|快递费|运费)"
_IN_CLAUSE = r"[^，,。！？?!；;\n]{0,8}"
RETURN_POSTAGE = re.compile(_RETURN + _IN_CLAUSE + _FEE + "|" + _FEE + _IN_CLAUSE + _RETURN)
# Generic errors also describe unrelated products. Only expand when a software
# or service context appears in the same clause as the symptom.
_SOFTWARE = r"(?:软件|程序|客户端|应用|(?<![a-z])app(?![a-z]))"
_NEAR = r"[^。！？；，,\n]{0,6}"
_QUERY_HINTS = (
    (re.compile(_SOFTWARE + _NEAR + r"(报错|出错|闪退|崩溃)", re.I), "应用 错误"),
    (re.compile(r"(登录|支付|网页|服务器|系统)" + _NEAR + r"(报错|出错|故障码)"), "错误"),
    (re.compile(r"无法登[录陆]|登[录陆]不了|登不[上进]|登[录陆]失败"), "登录失败"),
    (re.compile(r"(加载|响应|打开|网页|页面).{0,4}(慢|卡住|卡顿)|一直转圈"), "加载慢"),
    (re.compile(r"送到|送抵|派送|几天到货|何时到货"), "配送 送达"),
    (
        re.compile(
            r"(?:消费|买东西|花|每元|每块)[^，。！？]{0,14}(?:攒|积|挣|赚|得|送)[^，。！？]{0,5}分"
        ),
        "消费 积分",
    ),
)


def query_terms(text: str) -> set[str]:
    """Map support paraphrases to vocabulary already present in the FTS index."""
    # In "退件快递费" the token "快递" would otherwise add an outbound 配送
    # title hit. Only disambiguate that phrase, preserving independent clauses.
    cleaned = RETURN_POSTAGE.sub(lambda m: m.group().replace("快递费", "运费") + " 退货运费 ", text)
    tokens = lexical_terms(_FILLER.sub(" ", cleaned))
    for pattern, expansion in _QUERY_HINTS:
        if pattern.search(text):
            tokens.update(lexical_terms(expansion))
    for group in detail_requirements(text):
        tokens.update(lexical_terms(" ".join(group)))
    return tokens


def required_operations(query: str) -> list[tuple[str, ...]]:
    """Keep the existing routing contract for shipping and compressed history."""
    return [group for group in _OPERATIONS if any(term in query for term in group)]


def knowledge_requirements(query: str) -> list[tuple[str, ...]]:
    """Topic constraints for evidence retrieval and for checking rewrites."""
    return list(dict.fromkeys(_requested(query, _OPERATIONS) + detail_requirements(query)))


def supports_operation(operations: list[tuple[str, ...]], source: str) -> bool:
    if not operations or any(term in source for group in operations for term in group):
        return True
    names = {group[0] for group in operations}
    return any(name in names and pattern.search(source) for pattern, name in _RELATIONS)


def excerpt(question: str, content: str) -> str:
    """Pick source sentences verbatim, retaining the order of the original policy."""
    sentences = [s.strip() for s in re.split(r"(?<=[。！？])|\n", content) if s.strip()]
    if len(sentences) <= 3:
        return content
    query_tokens = lexical_terms(question)
    matched = [s for s in sentences if query_tokens & lexical_terms(s)]
    # Include surrounding conditions when a short question matches a policy heading only.
    if not matched or (len(matched) == 1 and matched[0] == sentences[0]):
        return content
    return "\n".join(matched[:5])
