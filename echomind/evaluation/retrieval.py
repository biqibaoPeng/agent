"""Evaluate retrieval on a scratch Chroma collection without touching application data."""

import argparse
import json
from pathlib import Path

import chromadb

from echomind.retrieval.knowledge_base import KnowledgeBase

# One relevant source per positive query. Unanswerable queries have no target.
CASES = [
    ("已经发货了还能退货吗", "退款政策"),
    ("无理由退费有时间限制吗", "退款政策"),
    ("质量有问题，谁承担退货运费", "退款政策"),
    ("审核完钱会退到哪里", "退款政策"),
    ("已发货一周还是没有收到包裹", "订单查询"),
    ("下单后怎么查看物流信息", "订单查询"),
    ("订单显示异常怎么办", "订单查询"),
    ("忘记密码可以用邮箱恢复吗", "账户安全"),
    ("如何防止账户异常登录", "账户安全"),
    ("两步验证在哪里开启", "账户安全"),
    ("打开应用就崩溃了", "技术故障排查"),
    ("网页加载太慢了", "技术故障排查"),
    ("服务器返回了500", "技术故障排查"),
    ("金卡会员有几折优惠", "会员与积分"),
    ("生日月还有双倍积分吗", "会员与积分"),
    ("消费积分什么时候过期", "会员与积分"),
    ("同城配送是当天送吗", "配送说明"),
    ("加急寄送要多少运费", "配送说明"),
    ("想改一下收货地址", "配送说明"),
    ("怎么办理护照", None),
    ("哪种咖啡豆适合手冲", None),
    ("明天北京的天气怎么样", None),
    ("能推荐一本小说吗", None),
]


# Harder paraphrases and near-domain negatives. Keep separate from the smoke set.
CHALLENGES = [
    ("拿到的东西有瑕疵，寄回去邮费谁出", "退款政策"),
    ("钱打回原来的卡要等几个工作日", "退款政策"),
    ("发出以后多久能看到物流轨迹", "订单查询"),
    ("想给账号再加一层保护", "账户安全"),
    ("忘了口令要怎样找回", "账户安全"),
    ("手机上的软件一打开就闪退", "技术故障排查"),
    ("收到401提示", "技术故障排查"),
    ("攒了100分可以当多少钱花", "会员与积分"),
    ("升级银卡需要花多少钱", "会员与积分"),
    ("普通快递几天到", "配送说明"),
    ("可以补开增值税发票吗", None),
    ("能把会员权益转赠朋友吗", None),
    ("提供海外配送吗", None),
    ("怎么注销账户", None),
]

DATASET_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "retrieval_regression.json"


def load_dataset(path: Path = DATASET_PATH):
    """Load a versioned regression set without mutating application data."""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    answerable = [(item["query"], item["expected_title"]) for item in payload["answerable"]]
    out_of_scope = [(item["query"], None) for item in payload["out_of_scope"]]
    return answerable + out_of_scope


def evaluate(kb, cases=CASES):
    """Score raw retrieval before any provider rewrite or reranking."""
    ranks = []
    rejected = 0
    unknown = 0
    misses = []
    for question, expected in cases:
        hits = [doc["title"] for doc in kb.search(question, top_k=3)]
        if expected is None:
            unknown += 1
            rejected += not hits
            if not hits:
                continue
        else:
            rank = hits.index(expected) + 1 if expected in hits else 0
            ranks.append(rank)
            if rank == 1:
                continue
        misses.append({"query": question, "expected": expected, "retrieved": hits})
    count = len(ranks)
    return {
        "total": len(cases),
        "answerable": count,
        "hit@1": round(ranks.count(1) / count, 4) if count else None,
        "recall@3": round(sum(bool(r) for r in ranks) / count, 4) if count else None,
        "mrr@3": round(sum(1 / r for r in ranks if r) / count, 4) if count else None,
        "out_of_scope": unknown,
        "empty_on_out_of_scope": rejected,
        "misses_or_rank_below_first": misses,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--neural", action="store_true", help="Use Chroma's default ONNX model")
    parser.add_argument(
        "--challenge", action="store_true", help="Run harder paraphrases and near misses"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run the versioned larger synthetic regression set",
    )
    parser.add_argument("--dataset", type=Path, help="Run a custom JSON dataset")
    args = parser.parse_args()
    client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    index = KnowledgeBase(client=client, local=not args.neural)
    try:
        if args.dataset:
            cases = load_dataset(args.dataset)
        elif args.benchmark:
            cases = load_dataset()
        else:
            cases = CHALLENGES if args.challenge else CASES
        report = evaluate(index, cases)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        index.close()
