"""Search policy layered on the generic tool registry."""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

from echomind.providers.client import before_deadline, extract_text_content
from echomind.retrieval.catalog import recall as catalog_recall
from echomind.retrieval.passages import ranking as answer_ranking
from echomind.retrieval.routing import prefer_original
from echomind.tools.contracts import ToolResult
from echomind.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class ToolManager(ToolRegistry):
    """Orchestrate query rewriting, candidate fusion, ranking and fallbacks."""

    async def rewrite_query(self, query: str, n: int = 3) -> List[str]:
        """
        用 LLM 将原始查询改写为 n 个不同角度的子查询。

        目的：单一查询往往只能召回某一角度的文档，
        多角度子查询并行检索后合并，保留原始查询。

        示例：
          原始: "退款流程"
          改写: ["如何申请退款", "退款需要多少天", "退款政策是什么"]
        """
        if self._client is None:
            return [query]
        prompt = f"""将以下用户查询改写为 {n} 个不同角度的搜索子查询，用于检索知识库。
要求：每个子查询角度不同，覆盖原始问题的不同方面。
原始查询: "{query}"
返回 JSON 数组，例如: ["子查询1", "子查询2", "子查询3"]"""
        prompt = self._clean_text(prompt)
        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=256,
                temperature=0.3,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("["), raw.rfind("]") + 1
            queries = json.loads(raw[s:e])
            if not isinstance(queries, list):
                raise ValueError("查询改写结果必须是数组")
            queries = [
                self._clean_text(q).strip()
                for q in queries
                if isinstance(q, str) and q.strip() and len(q) <= 500
            ]
            # 原始查询也保留，去重
            return list(dict.fromkeys([self._clean_text(query).strip()] + queries))[
                : max(1, min(n + 1, 10))
            ]
        except Exception as ex:
            logger.warning(f"查询改写失败，使用原始查询: {type(ex).__name__}")
            return [query]

    def routing_ready(self, name: str) -> bool:
        tool = self._tools.get(name)
        return tool is not None and (tool.routing_ready is None or tool.routing_ready())

    async def search_with_rewrite(
        self,
        tool_name: str,
        query: str,
        top_k: int = 5,
        context: Optional[Dict[str, Any]] = None,
        *,
        probe_original: bool = False,
        optional_until: float | None = None,
        allow_generation: bool = True,
    ) -> ToolResult:
        """Optionally try the original query, otherwise rewrite, merge and rank."""
        # A search request has no role grant. Check before calling the rewriter.
        tool = self._tools.get(tool_name)
        if tool is not None and tool.allowed_roles is not None:
            return ToolResult(False, None, tool_name, error="工具未授权")
        recall_k = max(top_k, 5)
        ranker = tool.local_ranker if tool is not None else None
        if ranker is not None and not ranker.ranking_enabled():
            ranker = None
        answer_until = optional_until
        if ranker is not None or not self.routing_ready(tool_name):
            probe_original, optional_until = False, None

        async def recall(text):
            if ranker is not None:
                return await self.call(
                    tool_name, {"query": text, "top_k": top_k}, context, candidate_pool=True
                )
            return await self.call(
                tool_name, {"query": text, "top_k": recall_k}, context, use_cache=True
            )

        # A timeout or a weak hit always goes through the full path. An ordinary
        # miss does too, unless every document would fail the original policy filter.
        initial = []
        original = self._clean_text(query).strip()
        answer_mode = "off"
        if tool_name == "knowledge_search" and hasattr(type(ranker), "answer_mode"):
            answer_mode = ranker.answer_mode(original)
        if (
            allow_generation
            and probe_original
            and tool_name == "knowledge_search"
            and self._client is not None
        ):
            version = self._generation
            initial = await asyncio.gather(recall(original), return_exceptions=True)
            if version != self._generation:
                # Ingestion invalidated the original while it was in flight.
                initial = []
            candidates = self._merge_hits(tool_name, query, initial)
            if not self.routing_ready(tool_name):
                optional_until = None
            elif (
                initial
                and candidates == []
                and initial[0].data == []
                and tool.confirmed_gap is not None
                and tool.confirmed_gap(query)
            ):
                return ToolResult(True, [], tool_name, confirmed_gap=True)
            elif candidates and prefer_original(query, candidates):
                return ToolResult(True, candidates[:top_k], tool_name, direct=True)

        # Share an absolute deadline between both optional calls. Actual knowledge
        # lookup still uses its tool timeout and the enclosing chat deadline.
        if self._client is None:
            optional_until = None
        variants = None
        if answer_mode in {"local", "live"}:
            # Both E5 instructions use the original question. Don't mix rewrite
            # scores or spend an additional provider request on paraphrases.
            sub_queries = [original]
        elif (
            allow_generation
            and self._client is not None
            and tool_name == "knowledge_search"
            and getattr(ranker, "catalog_probe", False) is True
            and catalog_recall.product_probe(original)
        ):
            # Resolve literal SKUs locally first. Unsupported tools never reach here.
            version = self._generation
            initial = await asyncio.gather(recall(original), return_exceptions=True)
            if version != self._generation:
                initial = []
            if self._merge_hits(tool_name, query, initial) == []:
                variants = await catalog_recall.aliases(self._client, self._model, original)
            sub_queries = [original, *(variants or [])]
        else:
            sub_queries = (
                await before_deadline(optional_until, self.rewrite_query, query, n=3)
                if allow_generation
                else [original]
            )
        budget_stage = None
        if sub_queries is None:
            sub_queries, budget_stage = [query], "rewrite"
        if initial:
            sub_queries = [s for s in sub_queries if s not in (original, query)]
        logger.debug("召回分支数 %d", len(sub_queries))
        results = await asyncio.gather(*(recall(q) for q in sub_queries), return_exceptions=True)
        recalls = [*initial, *results]
        candidates = self._merge_hits(tool_name, query, recalls)
        if candidates is None:
            return ToolResult(
                False, [], tool_name, error="知识检索不可用", budget_stage=budget_stage
            )
        if variants is not None:
            candidates = [h for h in candidates if catalog_recall.alias_match(h, variants)]
        if ranker is not None and len(candidates) >= 2:
            # Score once against the user's original intent, after filtering every
            # branch. Reserve original hits so rewrite scores cannot crowd them out.
            original_hits = self._merge_hits(tool_name, query, recalls[:1]) or []
            reserved = original_hits[:top_k]
            keys = {self._hit_key(hit) for hit in reserved}
            pool = reserved + [hit for hit in candidates if self._hit_key(hit) not in keys]
            try:
                ranked = await asyncio.wait_for(
                    asyncio.to_thread(
                        ranker.rank_merged,
                        " ".join([query, *variants])
                        if variants
                        else (original if answer_mode != "off" else query),
                        pool[: ranker.rank_depth(top_k)],
                        top_k,
                    ),
                    timeout=tool.timeout_s,
                )
            except Exception as exc:
                logger.warning("知识重排回退 %s", type(exc).__name__)
                return ToolResult(True, pool[:top_k], tool_name)
            result = ToolResult(True, ranked, tool_name, reranked=True)
            if answer_mode in {"local", "live"}:
                result.answer_ranking = "local"
            if answer_mode == "live" and allow_generation and self._client is not None:
                slate = answer_ranking.shortlist(ranked, pool)
                order = await answer_ranking.vote(
                    self._client, self._model, original, slate, top_k, until=answer_until
                )
                if order is not None:
                    positions = answer_ranking.result_order(order, top_k)
                    result.data = [slate[i - 1] for i in positions]
                    result.answer_ranking = "live"
                else:
                    result.answer_ranking = "fallback"
            return result
        if ranker is None and budget_stage is None and allow_generation:
            deadline = optional_until if len(candidates) > top_k else None
            ranking = await before_deadline(deadline, self._rerank, query, candidates, top_k)
            if ranking is not None:
                ranked, reordered = ranking
                if reordered or deadline is None:
                    return ToolResult(True, ranked, tool_name, reranked=reordered)
            else:
                budget_stage = "rerank"
            # Scores across different queries are not comparable. If the ranker
            # is unavailable, protect original hits from high-scoring rewrites.
            # rewrite_query always puts the original first, as does the probe.
            original_hits = self._merge_hits(tool_name, query, recalls[:1]) or []
            seen = {self._hit_key(item) for item in original_hits}
            candidates = original_hits + [
                item for item in candidates if self._hit_key(item) not in seen
            ]
        return ToolResult(True, candidates[:top_k], tool_name, budget_stage=budget_stage)

    @staticmethod
    def _hit_key(item):
        return item.get("id") or (item.get("title"), item["content"])

    def _merge_hits(self, tool_name, query, results):
        """Filter identically on both paths. None signals failure, [] a genuine miss."""
        merged = {}
        tool = self._tools.get(tool_name)
        available = False
        for r in results:
            if (
                not isinstance(r, ToolResult)
                or not r.success
                or r.error
                or not isinstance(r.data, list)
            ):
                continue
            available = True
            for item in r.data:
                if not isinstance(item, dict) or item.get("fallback") or not item.get("content"):
                    continue
                if tool and tool.accept_result and not tool.accept_result(query, item):
                    continue
                key = self._hit_key(item)
                if key not in merged or item.get("score", 0) > merged[key].get("score", 0):
                    merged[key] = item
        if not available:
            return None
        return sorted(merged.values(), key=lambda x: -x.get("score", 0))

    # ── 结果重排（解决召回不好）──────────────────────────────────────────────

    async def _rerank(self, query: str, items: List[Any], top_k: int) -> tuple[List[Any], bool]:
        """
        用 LLM 对召回结果重新打分排序。

        解决问题：向量检索的相似度分数不等于"对用户有用"，
        模型返回候选索引。无效索引会被跳过，遗漏项保留原有顺序。
        """
        if self._client is None or len(items) <= top_k:
            return items[:top_k], False

        # 将结果序列化为文本供 LLM 评分
        items_text = "\n".join(
            f"{i}. {json.dumps(item, ensure_ascii=False)[:200]}" for i, item in enumerate(items)
        )
        prompt = f"""根据用户查询，对以下检索结果按相关性打分（0-10），返回 JSON 数组。
用户查询: "{query}"
检索结果:
{items_text}

返回格式（按相关性降序排列的索引列表）: [最相关的索引, ..., 最不相关的索引]
只返回 JSON 数组，不要其他文字。"""
        prompt = self._clean_text(prompt)

        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=256,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("["), raw.rfind("]") + 1
            order: List[int] = json.loads(raw[s:e])
            if not isinstance(order, list):
                raise ValueError("invalid rank format")
            reranked = []
            seen = set()
            for i in order:
                if type(i) is int and 0 <= i < len(items) and i not in seen:
                    reranked.append(items[i])
                    seen.add(i)
            reranked.extend(item for i, item in enumerate(items) if i not in seen)
            return reranked[:top_k], bool(seen)
        except Exception as ex:
            logger.warning(f"重排失败，返回原始顺序: {type(ex).__name__}")
            return items[:top_k], False
