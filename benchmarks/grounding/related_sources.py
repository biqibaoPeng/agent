"""Optional related-source retrieval over one immutable, already-authorized corpus.

Sources are the original chunks. Public entity annotations can only link their
titles; neither an annotation nor a model-created summary is output as evidence.
"""

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from itertools import zip_longest

from echomind.lexicon import knowledge_requirements, query_terms, supports_operation

_WORD = re.compile(r"[^\W_]+")
_PARENS = re.compile(r"\s*\([^()]+\)\s*$")
_STOP = frozenset(
    "a an and any are at be both by can did do does earlier either for first from had has "
    "have he her his in is it its last later more most name of on or other s same she than "
    "that the their these they this to two was were what when where which who whose with".split()
)


def _words(value):
    plain = unicodedata.normalize("NFKD", value.casefold())
    return tuple(_WORD.findall("".join(c for c in plain if not unicodedata.combining(c))))


def _terms(tokens):
    # Light lexical matching between relation descriptions and natural questions.
    return {
        re.sub("(?:ing|ed|or|er|s)$", "", w) if len(w) > 5 else w for w in tokens if w not in _STOP
    }


def _check_budget(top_k):
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError("Invalid evidence budget")


class RelatedSources:
    """Rerank one library's hybrid matches. No request-time role or index merging."""

    def __init__(self, chunks, groups):
        self.chunks = {}
        self.articles = defaultdict(list)
        self.aliases = defaultdict(set)
        self.texts = {}
        for doc in chunks:
            title, key = doc["title"], doc["id"]
            if (
                type(doc["chunk"]) is not int
                or doc["chunk"] < 0
                or not title.strip()
                or key in self.chunks
            ):
                raise ValueError("Missing title or duplicate chunk")
            identity = json.dumps([title, doc["chunk"], doc["content"]], ensure_ascii=False)
            if hashlib.sha256(identity.encode()).hexdigest() != key:
                raise ValueError("Wrong chunk identity")
            self.chunks[key] = {k: doc[k] for k in ("id", "title", "content", "chunk")}
            self.articles[title].append(key)
            self.texts[key] = _terms(_words(doc["content"]))
        self.starts = defaultdict(list)
        for title, ids in self.articles.items():
            ids.sort(key=lambda i: self.chunks[i]["chunk"])
            if [self.chunks[k]["chunk"] for k in ids] != list(range(len(ids))):
                raise ValueError("Ambiguous or incomplete title")
            for alias in {title, _PARENS.sub("", title)}:
                tokens = _words(alias)
                if not tokens or len(tokens) == 1 and (tokens[0] in _STOP or len(tokens[0]) < 3):
                    continue
                self.aliases[tokens].add(title)
        for alias in self.aliases:
            self.starts[alias[0]].append(alias)

        self.links = defaultdict(list)
        for entity, mentions in groups:
            alias = _words(entity)
            mentions = list(mentions)
            sources = {title for title, _ in mentions}
            if not sources <= self.articles.keys():
                raise ValueError("Annotation outside this corpus")
            targets = self.aliases.get(alias, set())
            if not targets and not 1 < len(sources) <= 4:
                continue
            # Link a mention to its named article. For rare entities without
            # a page, allow co-mentions, with a weaker prior than a direct link.
            for title, fact in mentions:
                terms = _terms(_words(fact))
                for other in (targets or sources) - {title}:
                    self.links[title].append((other, terms, 2 if targets else 0))
                    if targets:
                        self.links[other].append((title, terms, 1))

        # A name may be present verbatim in the article but lost in the public
        # proposition extraction. Keep this signal separate for ablation.
        self.literal = defaultdict(list)
        for title, ids in self.articles.items():
            for key in ids:
                words = _words(self.chunks[key]["content"])
                for i, w in enumerate(words):
                    for alias in self.starts.get(w, ()):
                        if len(alias) == 1 and len(w) < 5 or words[i : i + len(alias)] != alias:
                            continue
                        # Proximity distinguishes an explicit role from another
                        # person or product listed later in the same sentence.
                        near = _terms(words[max(0, i - 3) : i + len(alias) + 1])
                        for target in self.aliases[alias] - {title}:
                            self.literal[title].append((target, near, 2))

    def _anchors(self, question, position):
        words = _words(question)
        names = set(_words(" ".join(t for t in _WORD.findall(question) if t[0].isupper())))
        # Find non-overlapping title mentions, favouring the longest matches.
        spans = []
        for i, w in enumerate(words):
            for alias in self.starts.get(w, ()):
                if words[i : i + len(alias)] == alias:
                    titles = self.aliases[alias]
                    title = min(titles, key=lambda t: (_words(t) != alias, position.get(t, 100), t))
                    if len(alias) == 1 and title not in position:
                        continue
                    spans.append((-len(alias), position.get(title, 100), i, title))
        # A common lower-case query phrase can itself be an article title.
        # Prefer the named subjects when there is a mix of the two.
        named = [
            s
            for s in spans
            if any(w in names and w not in _STOP for w in words[s[2] : s[2] - s[0]])
        ]
        if named:
            spans = named
        selected = []
        used = set()
        for size, _, start, title in sorted(spans):
            span = set(range(start, start - size))
            if not used.intersection(span) and title not in selected:
                used.update(span)
                selected.append(title)
                if len(selected) == 2:
                    break
        return selected, _terms(w for i, w in enumerate(words) if i not in used)

    def _neighbors(self, title, terms, position, links):
        scores = {}
        named = self.links.get(title, []) if links in ("groups", "both") else []
        literal = self.literal.get(title, []) if links in ("literal", "both") else []
        confirmed = {r[0] for r in named} & {r[0] for r in literal}
        for target, relation, prior in named + literal:
            shared = len(terms & relation)
            target_terms = self.texts[self.articles[target][0]]
            score = (
                prior
                + (target in confirmed)
                + 2 * shared
                + 0.35 * len(terms & target_terms)
                + 1 / (position.get(target, 100) + 1)
            )
            scores[target] = max(score, scores.get(target, 0))
        return sorted(scores, key=lambda t: (-scores[t], t))

    def select(self, question, hits, top_k=5, *, links="both"):
        """All result IDs belong to the same source snapshot as the initial hits."""
        if links not in ("none", "literal", "groups", "both"):
            raise ValueError("Unknown link type")
        _check_budget(top_k)
        first = {}
        for hit in hits:
            key = hit["id"]
            if key not in self.chunks:
                raise ValueError("Unrecognised index snapshot")
            source = self.chunks[key]
            if any(hit[k] != v for k, v in source.items()):
                raise ValueError("Different source content")
            first.setdefault(source["title"], key)
        if not first:
            return []
        position = {title: i for i, title in enumerate(first)}
        anchors, terms = self._anchors(question, position)
        if not anchors:
            anchors = [next(iter(first))]
        order = anchors.copy()
        if links != "none":
            neighbors = [self._neighbors(a, terms, position, links) for a in anchors]
            for batch in zip_longest(*neighbors):
                order.extend(t for t in batch if t)
                if len(set(order)) >= top_k:
                    break
        operations = knowledge_requirements(question)
        # Multi-source questions need breadth, but annotated statements can span
        # two chunks. After covering the main subjects, allow one further passage
        # per subject before using the remaining slots for other documents.
        shortlist = list(dict.fromkeys([*order, *first]))
        lead_count = min(len(shortlist), max(3, 2 * len(anchors)))
        leads = [self.articles[t][0] for t in shortlist]
        extras = []
        for title in shortlist[:lead_count]:
            continuation = self.articles[title][1:]
            if continuation:
                key = max(continuation, key=lambda k: len(terms & self.texts[k]))
                extras.append(key)
        order = leads[:lead_count] + extras + leads[lead_count:]
        picked = []
        for key in order:
            item = self.chunks[key]
            if supports_operation(operations, item["title"] + " " + item["content"]):
                picked.append(dict(item))
                if len(picked) == top_k:
                    break
        return picked

    def search(self, library, question, top_k=5):
        """Opt-in adapter for a public KnowledgeBase. Default chat never calls this."""
        _check_budget(top_k)
        if library.fusion != "confidence" or library.doc_count != len(self.chunks):
            raise ValueError("Rebuild for this public index")
        # Count alone cannot distinguish two different collections of equal size.
        if set(library._collection.get(include=[])["ids"]) != self.chunks.keys():
            raise ValueError("Different public collection")
        query = question.strip()
        (pool,) = library.candidate_sets(query, top_k, [query_terms(query)])
        return self.select(query, pool.rank(len(pool.documents)), top_k)
