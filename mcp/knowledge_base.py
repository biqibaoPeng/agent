"""Chunked Chroma retrieval. Demo and neural indexes use separate collections."""

import asyncio
import hashlib
import json
import logging
import math
import os
import sqlite3
import threading
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, List

import chromadb
import numpy as np

from core.lexicon import (
    concepts,
    content_terms,
    knowledge_requirements,
    lexical_terms,
    query_terms,
    supports_operation,
    terms,
)
from core.retrieval_fusion import confidence, rrf
from mcp.compact_minilm import compact_minilm
from mcp.keyword_postings import MAX_ROWS, PassagePostings
from mcp.knowledge_reranker import cross_rank, select_sources

# Match the prior to the corpus. Keep the calibrated FAQ policy unchanged.
RANKERS = {
    "rrf": rrf,
    "confidence": confidence,
    "balanced": partial(confidence, lexical_prior=0.5),
    "semantic": partial(confidence, lexical_prior=0.25),
    "catalog": partial(confidence, lexical_prior=0.25),
    "passage": partial(confidence, lexical_prior=0.10),
}

logger = logging.getLogger(__name__)

# The only corpus covered by the paired /chat study. IDs already incorporate
# title, chunk index and text. Adding a document invalidates automatic routing.
CALIBRATED_SIZE = 6
CALIBRATED_SHA = "6e345c39d638d70c408182ce1ea1af069bc771db94be747f8f869364c787414f"


def chunk_id(title: str, index: int, text: str) -> str:
    return hashlib.sha256(json.dumps([title, index, text], ensure_ascii=False).encode()).hexdigest()


class LocalEmbedding:
    """Normalized Chinese bigram/ASCII token vectors. No external model download."""

    def __call__(self, input):
        vectors = []
        for text in input:
            vec = [0.0] * 1024
            for token in terms(text) or {text}:
                h = hashlib.sha256(token.encode()).digest()
                vec[int.from_bytes(h[:2], "big") % len(vec)] += 1 if h[2] & 1 else -1
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            vectors.append(np.asarray(vec, dtype=np.float32) / norm)
        return vectors


def chroma_settings():
    # Disable local buffering too. The stock product telemetry client can race on reads.
    return chromadb.Settings(
        anonymized_telemetry=False,
        chroma_product_telemetry_impl="monitor.chroma_telemetry.DisabledTelemetry",
    )


def connect_chroma(host, port, path):
    settings = chroma_settings()
    if host:
        return chromadb.HttpClient(host=host, port=port, settings=settings)
    return chromadb.PersistentClient(path=_storage_path(path), settings=settings)


def _storage_path(path):
    """Avoid losing HNSW files under a non-ASCII Windows project directory."""
    path = str(path)
    if os.name == "nt" and not path.isascii():
        try:
            relative = os.path.relpath(path)
        except ValueError:  # On a different drive.
            relative = path
        if relative.isascii():
            return relative
        logger.warning("Use an ASCII Chroma path on Windows to ensure HNSW persistence")
    return path


def collection(client, name, local):
    if local:
        return client.get_or_create_collection(
            name=name + "_ngram_v1",
            embedding_function=LocalEmbedding(),
            metadata={"hnsw:space": "cosine"},
        )
    return client.get_or_create_collection(name=name, embedding_function=compact_minilm())


class KeywordIndex:
    """A disposable per-worker FTS5 index. Chroma remains the source of truth."""

    def __init__(self):
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute(
            "CREATE VIRTUAL TABLE chunks USING fts5(id UNINDEXED, title, body, concepts)"
        )
        self._lock = threading.Lock()
        self.size = 0
        self._postings = None
        self._passages = False

    def close(self):
        with self._lock:
            self._postings = None
            self._db.close()

    def prepare_passages(self):
        """Opt in after startup loading. Small indexes can cross the limit on import."""
        with self._lock:
            self._passages = True
            self._refresh_postings([])

    def _refresh_postings(self, records):
        if not self._passages or self.size < 4096:
            return
        # Publish only after the SQL commit and a successful incremental update.
        # An oversized import permanently selects ordinary FTS for this worker.
        current, self._postings = self._postings, None
        if self.size <= MAX_ROWS:
            try:
                if current is None:
                    self._postings = PassagePostings.build(
                        self._db.execute(
                            "SELECT id, title, body, concepts FROM chunks ORDER BY rowid"
                        )
                    )
                elif current.extend(records):
                    self._postings = current
            except (MemoryError, OverflowError):
                logger.warning("Passage postings unavailable, using FTS5")
        if self._postings is None:
            self._passages = False

    def add(self, rows):
        records = [
            (
                key,
                " ".join(sorted(lexical_terms(title))),
                " ".join(sorted(lexical_terms(body))),
                " ".join(sorted(concepts(title + " " + body))),
            )
            for key, title, body in rows
        ]
        with self._lock:
            with self._db:
                self._db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)", records)
            self.size += len(records)
            self._refresh_postings(records)

    def search(self, tokens, limit, *, fast=True) -> dict[str, float]:
        if not tokens or limit <= 0:
            return {}
        # Tokens contain only ASCII alphanumerics or CJK characters. Limit FTS work.
        words = sorted(tokens)[:64]
        with self._lock:
            if fast and self._postings is not None:
                return self._postings.search(words, limit)
            expression = " OR ".join(f'"{token}"' for token in words)
            rows = self._db.execute(
                "SELECT id, bm25(chunks, 0, 2, 1, 4) AS distance FROM chunks "
                "WHERE chunks MATCH ? ORDER BY distance, id LIMIT ?",
                (expression, limit),
            ).fetchall()
        # SQLite FTS5 returns better matches as smaller (negative) values.
        return {key: -distance for key, distance in rows}


@dataclass
class Candidates:
    """Retain both ordered score lists so alternate rankers can share one retrieval."""

    lexical: dict[str, float]
    dense: dict[str, float]
    documents: dict[str, dict]
    title_hits: set[str]
    sources: dict[str, str] = field(default_factory=dict)

    def rank(self, top_k: int, fusion=confidence) -> list[dict]:
        scores = fusion(self.lexical, self.dense)
        items = []
        for key, doc in self.documents.items():
            value = scores[key] + (0.15 if key in self.title_hits else 0.0)
            items.append({**doc, "score": round(value, 6)})
        return sorted(items, key=lambda item: (-item["score"], item["id"]))[:top_k]


class KnowledgeBase:
    fast_search = True

    def __init__(
        self,
        chroma_host="",
        chroma_port=8000,
        chroma_path="./data/chroma",
        *,
        client=None,
        local=False,
        fusion="confidence",
        encoder=None,
        reranker=None,
        fast_search=True,
    ):
        if local and encoder is not None:
            raise ValueError("Use the dedicated local demo collection")
        if fusion not in RANKERS:
            raise ValueError("unknown retrieval fusion")
        self.fusion = fusion
        self.fast_search = fast_search
        self.client = client or connect_chroma(chroma_host, chroma_port, chroma_path)
        self.local = local
        self.encoder = encoder
        self.reranker = reranker
        self._collection = (
            encoder.collection(self.client)
            if encoder is not None
            else collection(self.client, "knowledge_base", local)
        )
        if encoder is not None:
            from mcp.knowledge_encoder import check_sources

            check_sources(self.client, self._collection)
        self._lock = threading.Lock()
        self._keywords = KeywordIndex()
        self._calibrated = False
        self._calibrated_texts: tuple[str, ...] = ()
        try:
            if not self.doc_count:
                self._load_default_docs()
            else:
                self._load_keywords()
            if self.fast_search and self.fusion == "passage":
                self._keywords.prepare_passages()
        except Exception:
            self._keywords.close()
            raise
        if (
            self.doc_count == CALIBRATED_SIZE
            and self.encoder is None
            and self.fusion == "confidence"
        ):
            sample = self._collection.get(
                limit=CALIBRATED_SIZE + 1, include=["documents", "metadatas"]
            )
            ids = sample["ids"]
            if hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() == CALIBRATED_SHA:
                records = list(zip(ids, sample["documents"], sample["metadatas"], strict=True))
                # Recompute identities too. An out-of-band upsert can keep an old ID.
                self._calibrated = all(
                    meta and key == chunk_id(meta.get("title"), meta.get("chunk_index"), body)
                    for key, body, meta in records
                )
                if self._calibrated:
                    self._calibrated_texts = tuple(
                        meta["title"] + " " + body for key, body, meta in records
                    )

    def calibrated_corpus(self) -> bool:
        return self._calibrated

    def confirmed_policy_gap(self, query: str) -> bool:
        """Prove there is no eligible source using the same filter required of every rewrite."""
        if not self._calibrated or len(self._calibrated_texts) != CALIBRATED_SIZE:
            return False
        ops = knowledge_requirements(query)
        return bool(ops) and not any(
            supports_operation(ops, text) for text in self._calibrated_texts
        )

    def _load_keywords(self):
        page_size = 2048
        for start in range(0, self.doc_count, page_size):
            batch = self._collection.get(
                limit=page_size, offset=start, include=["documents", "metadatas"]
            )
            self._keywords.add(
                (key, (meta or {}).get("title", ""), body)
                for key, meta, body in zip(batch["ids"], batch["metadatas"], batch["documents"])
            )

    def close(self):
        self._keywords.close()

    def add_documents(self, documents: list[dict[str, str]]) -> int:
        # Index immutable chunks by full identity. Different content is a new source.
        rows = {}
        for doc in documents:
            title = doc["title"].strip()
            content = doc["content"].strip()
            chunks = self._chunk_text(content)
            source = chunk_id(title, -1, content) if len(chunks) > 1 else None
            for i, chunk in enumerate(chunks):
                key = chunk_id(title, i, chunk)
                meta = {"title": title, "chunk_index": i, "total_chunks": len(chunks)}
                if source:
                    meta["source_id"] = source
                rows[key] = (chunk, meta)
        added = 0
        with self._lock:
            keys = list(rows)
            for start in range(0, len(keys), 128):
                batch = keys[start : start + 128]
                existing = set(self._collection.get(ids=batch, include=[])["ids"])
                ids = [k for k in batch if k not in existing]
                if ids:
                    self._calibrated = False
                    self._collection.upsert(
                        ids=ids,
                        documents=[rows[k][0] for k in ids],
                        metadatas=[rows[k][1] for k in ids],
                    )
                    self._keywords.add((k, rows[k][1]["title"], rows[k][0]) for k in ids)
                    added += len(ids)
        return added

    def ranking_enabled(self) -> bool:
        # Keep the fingerprinted FAQ's first-hit calibration until an import.
        return self.reranker is not None and not self.calibrated_corpus()

    def recall_depth(self, top_k: int) -> int:
        k = min(max(1, top_k), 20)
        if self.fusion in {"catalog", "passage"}:
            return min(100, max(30, k * 10))
        return max(10, k * 3)

    def rank_depth(self, top_k: int) -> int:
        """Apply the same cap to direct ranking and the combined rewrite pool."""
        if self.fusion == "passage":
            return min(45, max(10, top_k * 5))
        return self.recall_depth(top_k)

    def rank_prior(self) -> float:
        return {"catalog": 3.0, "passage": 8.0}.get(self.fusion, 1.5)

    def _recall(self, query: str, top_k: int):
        tokens = lexical_terms(query) if self.fusion == "rrf" else query_terms(query)
        if self.fusion in {"semantic", "passage"}:
            tokens = content_terms(tokens)
        (pool,) = self.candidate_sets(query, top_k, [tokens])
        k = min(max(1, top_k), 20)
        depth = self.rank_depth(k) if self.ranking_enabled() else k
        return pool.rank(depth, RANKERS[self.fusion]), pool.sources

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        query = query.strip()
        hits, sources = self._recall(query, top_k)
        k = min(max(1, top_k), 20)
        if not self.ranking_enabled() or len(hits) < 2:
            return hits[:k]
        try:
            return self._rank(query, hits, sources, k)
        except Exception as exc:
            logger.warning("知识重排回退 %s", type(exc).__name__)
            return hits[:k]

    def _rank(self, query, hits, sources, k):
        ranked = cross_rank(
            hits,
            self.reranker.score(query, hits),
            prior=self.rank_prior(),
            sources=sources if self.fusion == "passage" else None,
        )
        return select_sources(query, ranked, sources, k)

    async def candidate_handler(self, params, context):
        """A rewrite branch recalls only. It never spends its own inference budget."""
        hits, _ = await asyncio.to_thread(self._recall, params["query"].strip(), params["top_k"])
        return hits

    def rank_merged(self, query, hits, k):
        # Look up the parents of the bounded merged set. Keep source metadata
        # out of tool responses and model prompts, including on failures.
        info = self._collection.get(ids=[hit["id"] for hit in hits], include=["metadatas"])
        sources = {
            key: self._source_id(key, meta or {})
            for key, meta in zip(info["ids"], info["metadatas"], strict=True)
        }
        return self._rank(query, hits, sources, k)

    @staticmethod
    def _source_id(key, meta):
        # Older imports use <source>:<ordinal>. Never group by title alone.
        source = meta.get("source_id")
        if isinstance(source, str) and source:
            return source
        if meta.get("total_chunks", 1) != 1:
            prefix, sep, index = key.rpartition(":")
            if prefix and sep and index == str(meta.get("chunk_index")):
                return prefix
        return key

    def candidate_sets(
        self, query: str, top_k: int, token_sets: list[set[str]]
    ) -> list[Candidates]:
        """Retrieve vectors once, including when comparing two lexical tokenizations."""
        count = 0
        if any(token_sets):
            # Chunks in this service are append-only. Once we have indexed a full
            # window the exact count cannot change k or depth. Chroma still reads
            # the live documents on every request. Small/FAQ collections retain
            # the existing count and calibration checks.
            count = (
                self._keywords.size
                if self.fast_search and self._keywords.size >= self.recall_depth(20)
                else self.doc_count
            )
        if count and count != CALIBRATED_SIZE:
            self._calibrated = False
        k = min(max(1, top_k), 20, count)
        if not k:
            return [Candidates({}, {}, {}, set()) for _ in token_sets]
        # Independent candidate lists make title-only and rare keyword hits reachable
        # even when the embedding model ranks them outside its top-k.
        operations = knowledge_requirements(query)
        depth = min(count, self.recall_depth(k))
        if self.encoder is not None:
            results = self._collection.query(
                query_embeddings=[self.encoder.query(query)], n_results=depth
            )
        else:
            results = self._collection.query(query_texts=[query], n_results=depth)
        documents = {
            key: (body, meta)
            for key, body, meta in zip(
                results["ids"][0], results["documents"][0], results["metadatas"][0]
            )
        }
        distances = results.get("distances") or [[]]
        dense = {
            key: -float(distance)
            for key, distance in zip(results["ids"][0], distances[0], strict=True)
        }
        return [
            self._join_candidates(tokens, depth, operations, dense, documents.copy())
            if tokens
            else Candidates({}, {}, {}, set())
            for tokens in token_sets
        ]

    def _join_candidates(self, tokens, depth, operations, dense, documents) -> Candidates:
        lexical = self._keywords.search(tokens, depth, fast=self.fast_search)
        missing = [key for key in lexical if key not in documents]
        if missing:
            extra = self._collection.get(ids=missing, include=["metadatas", "documents"])
            documents.update(
                {
                    key: (body, meta)
                    for key, body, meta in zip(extra["ids"], extra["documents"], extra["metadatas"])
                }
            )

        accepted = {}
        title_hits = set()
        sources = {}
        # Product names can split a Chinese compound with a brand or a modifier.
        # Only the explicit catalog profile admits two distinct non-adjacent
        # characters as an anchor. Policy requirements still apply to every hit.
        characters = (
            {c for token in tokens for c in token if "\u4e00" <= c <= "\u9fff"}
            if self.fusion == "catalog"
            else set()
        )
        for key, (doc, meta) in documents.items():
            meta = meta or {}
            title = meta.get("title", "")
            # A nearest neighbour always exists. Require an anchor in the current
            # query (or in one of its rewrites) before giving a source to the agent.
            source = title + " " + doc
            if not supports_operation(operations, source):
                continue
            if key not in lexical:
                if self.fast_search:
                    # The two anchors form an OR. Short-circuit the inexpensive
                    # character test first, after the mandatory policy filter.
                    if (
                        len(characters) < 2 or len(characters.intersection(source)) < 2
                    ) and tokens.isdisjoint(lexical_terms(source)):
                        continue
                elif not tokens.intersection(lexical_terms(source)) and (
                    len(characters) < 2 or len(characters.intersection(source)) < 2
                ):
                    continue
            if (title or not self.fast_search) and tokens.intersection(lexical_terms(title)):
                title_hits.add(key)
            source = self._source_id(key, meta)
            if source != key:
                sources[key] = source
            accepted[key] = {
                "id": key,
                "title": title,
                "content": doc,
                "chunk": meta.get("chunk_index", 0),
            }
        return Candidates(lexical, dense, accepted, title_hits, sources)

    @property
    def doc_count(self):
        return self._collection.count()

    async def search_handler(self, params, context):
        return await asyncio.to_thread(self.search, params["query"], params.get("top_k", 5))

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 500):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            if end < len(text):
                split = max(text.rfind(c, start + chunk_size // 2, end) for c in "。\n！？")
                if split >= 0:
                    end = split + 1
            part = text[start:end]
            if part.strip():
                chunks.append(part)
            start = end
        return chunks

    def _load_default_docs(self) -> None:
        """导入默认知识库文档（客服场景常见问题）。"""
        default_docs = [
            {
                "title": "退款政策",
                "content": (
                    "退款政策说明。"
                    "用户在购买后 7 天内可以申请无理由退款。"
                    "退款申请提交后，系统会在 1-3 个工作日内审核。"
                    "审核通过后，款项将在 5-7 个工作日内退回原支付账户。"
                    "如果商品已发货，需要先完成退货流程才能退款。"
                    "退货运费由用户承担，除非是商品质量问题。"
                    "超过 7 天但未超过 30 天的订单，需要提供商品质量问题的证据才能退款。"
                ),
            },
            {
                "title": "订单查询",
                "content": (
                    "订单查询指南。"
                    "用户可以通过订单号查询订单状态。"
                    "订单状态包括：待支付、已支付、已发货、运输中、已签收、已完成。"
                    "如果订单显示已发货但超过 7 天未收到，可以联系客服申请查件。"
                    "物流信息通常在发货后 24 小时内更新。"
                    "如果订单显示异常，请提供订单号联系客服处理。"
                ),
            },
            {
                "title": "账户安全",
                "content": (
                    "账户安全说明。"
                    "建议用户定期修改密码，密码长度至少 8 位，包含字母和数字。"
                    "如果忘记密码，可以通过绑定的手机号或邮箱重置。"
                    "发现账户异常登录时，系统会自动锁定账户并发送通知。"
                    "用户可以在安全设置中开启两步验证，提高账户安全性。"
                    "不要将密码分享给他人，客服人员不会索要用户密码。"
                ),
            },
            {
                "title": "技术故障排查",
                "content": (
                    "常见技术问题排查。"
                    "应用崩溃：请尝试清除缓存后重启应用，如果问题持续请更新到最新版本。"
                    "登录失败 401 错误：表示认证失败，请检查用户名密码是否正确，或尝试重置密码。"
                    "页面加载慢：检查网络连接，尝试切换 WiFi 或移动数据。"
                    "支付失败：确认银行卡余额充足，检查是否开启了网上支付功能。"
                    "500 服务器错误：这是服务端问题，请稍后重试，如果持续出现请联系技术支持。"
                ),
            },
            {
                "title": "会员与积分",
                "content": (
                    "会员积分规则。"
                    "每消费 1 元累积 1 积分。"
                    "积分可以在下次购物时抵扣，100 积分 = 1 元。"
                    "会员等级分为：普通会员、银卡会员（累计消费 1000 元）、金卡会员（累计消费 5000 元）。"
                    "银卡会员享受 95 折优惠，金卡会员享受 9 折优惠。"
                    "积分有效期为 1 年，过期自动清零。"
                    "生日当月消费可获得双倍积分。"
                ),
            },
            {
                "title": "配送说明",
                "content": (
                    "配送服务说明。"
                    "标准配送：3-5 个工作日送达，免运费（订单满 99 元）。"
                    "加急配送：1-2 个工作日送达，运费 15 元。"
                    "同城配送：当日达或次日达，运费 10 元。"
                    "偏远地区可能需要额外 2-3 天。"
                    "配送时间为每天 9:00-18:00，节假日可能延迟。"
                    "如果需要修改收货地址，请在发货前联系客服。"
                ),
            },
        ]
        self.add_documents(default_docs)
        logger.info(f"已导入默认知识库: {len(default_docs)} 篇文档")
