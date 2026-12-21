"""Build the versioned synthetic retrieval regression set."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "evaluation" / "datasets" / "retrieval_regression.json"
PREFIXES = ["请问", "想了解一下", "麻烦帮我确认", "我需要知道", "能否说明"]

GROUPS = [
    (
        "退款政策",
        "billing",
        [
            "已经发货了还能退货吗",
            "无理由退费有时间限制吗",
            "质量有问题谁承担退货运费",
            "审核完钱会退到哪里",
            "申请退款后几天到账",
            "超过七天还能退款吗",
            "退款会退回原来的支付账户吗",
            "商品质量问题退货运费谁出",
            "退货流程完成后多久退款",
            "退款政策怎么规定",
        ],
    ),
    (
        "订单查询",
        "order",
        [
            "已经发货了多久能看到物流",
            "下单后怎么查看物流信息",
            "订单显示异常怎么办",
            "订单号可以查到什么状态",
            "物流信息一般多久更新",
            "发货一周还没收到包裹怎么办",
            "怎么查询我的订单进度",
            "订单状态在哪里看",
            "运输中的订单如何查物流",
            "订单异常需要提供什么",
        ],
    ),
    (
        "账户安全",
        "account",
        [
            "忘记密码可以用邮箱恢复吗",
            "如何防止账户异常登录",
            "两步验证在哪里开启",
            "密码忘了怎么重置",
            "账户被异常登录怎么办",
            "怎样提高账号安全性",
            "绑定手机号能找回密码吗",
            "安全设置在哪里打开",
            "客服会索要我的密码吗",
            "如何修改登录密码",
        ],
    ),
    (
        "技术故障排查",
        "technical",
        [
            "打开应用就崩溃了",
            "网页加载太慢了",
            "服务器返回了500",
            "登录一直报401怎么办",
            "应用打开后闪退怎么处理",
            "接口请求超时如何排查",
            "页面显示错误代码怎么办",
            "系统无法登录是什么原因",
            "服务响应很慢怎么解决",
            "程序报错需要提供哪些信息",
        ],
    ),
    (
        "会员与积分",
        "membership",
        [
            "金卡会员有几折优惠",
            "生日月还有双倍积分吗",
            "消费积分什么时候过期",
            "升级银卡需要花多少钱",
            "积分可以抵扣订单吗",
            "会员等级有什么权益",
            "积分多久会清零",
            "如何查看我的会员等级",
            "生日有没有额外积分",
            "会员优惠怎么使用",
        ],
    ),
    (
        "配送说明",
        "shipping",
        [
            "同城配送是当天送吗",
            "加急寄送要多少运费",
            "想改一下收货地址",
            "普通快递几天到",
            "配送范围包括哪些地区",
            "发货后多久送到",
            "修改收货地址怎么操作",
            "加急配送费用如何计算",
            "可以选择配送时间吗",
            "物流配送延迟怎么办",
        ],
    ),
]
OUT_OF_SCOPE = [
    "怎么办理护照",
    "哪种咖啡豆适合手冲",
    "明天北京的天气怎么样",
    "能推荐一本小说吗",
    "附近有没有宠物医院",
    "如何学习日语",
    "帮我写一首诗",
    "今年的股票行情如何",
]


def build():
    answerable = [
        {"query": prefix + query, "expected_title": title, "category": category}
        for title, category, queries in GROUPS
        for query in queries
        for prefix in PREFIXES
    ]
    out_of_scope = [
        {"query": prefix + query, "category": "out_of_scope"}
        for query in OUT_OF_SCOPE
        for prefix in PREFIXES
    ]
    payload = {
        "version": "2026-12-20",
        "source": "synthetic_template_regression",
        "description": "基于脱敏客服知识库主题生成的回归数据。该数据用于稳定性和排序回归，不代表真实线上质量。",
        "answerable": answerable,
        "out_of_scope": out_of_scope,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
