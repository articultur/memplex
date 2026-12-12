"""Query intent and session coverage for evidence spanning multiple captures."""
from __future__ import annotations

import hashlib
import re
import threading
from collections import OrderedDict
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import replace
from datetime import date, datetime
from itertools import islice, zip_longest
from typing import Any
from weakref import WeakKeyDictionary

from memplex.auth import LOCAL_DEVELOPMENT_SUBJECT_ID
from memplex.models import SearchResult, SourceType
from memplex.retrieval.bm25 import _filter_query_terms, _tokenize_search_text, local_bm25_search

_SPEAKER = re.compile(r"^(user|human|用户|使用者|assistant|agent|助手|助理)[ \t]*[:：]", re.IGNORECASE | re.MULTILINE)
_USER_SPEAKERS = frozenset({"user", "human", "用户", "使用者"})


def has_dialogue_texts(texts: Iterable[str]) -> bool:
    """Recognize both sides of a captured exchange without assigning author identity."""
    speakers: set[bool] = set()
    for text in texts:
        speakers.update(match[1].lower() in _USER_SPEAKERS for match in _SPEAKER.finditer(text))
        if len(speakers) == 2:
            return True
    return False


def starts_with_user_turn(text: str) -> bool:
    speaker = _SPEAKER.match(text)
    return speaker is not None and speaker[1].lower() in _USER_SPEAKERS


_NUMBER = r"(?:\d+(?:[.,–-]\d+)*|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|hundred|thousand)\b|[一二三四五六七八九十百千两]+)"
_TIME_VALUE = re.compile(_NUMBER + r"\s*(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b|" +
                         _NUMBER + r"\s*(?:秒|分钟|小时|天|周|个月|年)", re.IGNORECASE)
_MONEY_VALUE = re.compile(r"[$€£¥￥]\s*\d|" + _NUMBER +
                          r"\s*(?:dollars?|euros?|pounds?|yuan|USD|EUR|GBP)\b|" + _NUMBER + r"\s*(?:元|美元|英镑|欧元)", re.IGNORECASE)
_PERCENT_VALUE = re.compile(_NUMBER + r"\s*(?:%|％|percent(?:age)?\b)|百分之" + _NUMBER, re.IGNORECASE)
_COUNT_VALUE = re.compile(_NUMBER, re.IGNORECASE)
_QUANTITY_QUERY = re.compile(r"\b(?:how (?:many|much|long|often)|what (?:percentage|percent|fraction|amount|number))\b"
                             r"|多少|多久|百分之|总计|几(?:次|天|个|小时|分钟|周|个月|年)", re.IGNORECASE)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])|\n+")
_NUMBERED_ITEM = re.compile(r"^[ \t]*(?:[-*][ \t]*)?\d+[.)][ \t]+", re.MULTILINE)


def requested_quantity(query: str) -> re.Pattern[str] | None:
    """Return the expected form of a quantity explicitly requested by the caller."""
    if not _QUANTITY_QUERY.search(query):
        return None
    if re.search(r"\b(?:percent(?:age)?|fraction)\b|百分之|比例", query, re.IGNORECASE):
        return _PERCENT_VALUE
    if re.search(r"\b(?:money|cost|price|paid|raise[ds]?|fundraiser|budget|dollars?|euros?)\b|金额|价格|多少钱", query, re.IGNORECASE):
        return _MONEY_VALUE
    if re.search(r"\bhow (?:long|many (?:minutes?|hours?|days?|weeks?|months?|years?))\b|多久|(?:多少|几)(?:小时|分钟|天|周|个月|年)", query, re.IGNORECASE):
        return _TIME_VALUE
    return _COUNT_VALUE


def quantity_report_weight(text: str, expected: re.Pattern[str]) -> float:
    """Prefer an observed value to a question, retaining the caller's lexical rank."""
    speaker = _SPEAKER.match(text)
    body = _NUMBERED_ITEM.sub("", text[speaker.end():] if speaker else text)
    statements = [s.strip() for s in _SENTENCE_BREAK.split(body) if s.strip() and not s.rstrip().endswith(("?", "？"))]
    if not statements:
        return 0.55
    if any(expected.search(s) for s in statements):
        return 1.6
    return 1.0


_SNAPSHOT = re.compile(r"\b(?:currently|current|right now|so far|to date|as of|latest|"
                       r"how (?:many|much|long)\b.{0,48}\bhave (?:i|we) (?:spent|tried|invested|worked|logged))\b"
                       r"|目前|现在|截至|至今|累计", re.IGNORECASE)
_DISTINCT_EVENTS = re.compile(r"\b(?:across|combined|each event|all the events|before I|at the time|used to)\b"
                              r"|各次|分别|每场|当时|在此之前", re.IGNORECASE)
_TEMPORAL = re.compile(
    r"\b(?:before|after|first|earlier|ago|since|between|last (?:week|month|year)|when|"
    r"most recent(?:ly)?|how long|how many (?:minutes|hours|days|weeks|months|years)|"
    r"(?:which|what) (?:day|date|month|year)|(?:in what|in which|chronological) order|"
    r"(?:what|which) (?:is|was) the order of|"
    r"chang(?:e|ed)|updat(?:e|ed)|switch(?:ed)?|migrat(?:e|ed)|mov(?:e|ed)\s+to|replac(?:e|ed)|latest\s+state)\b"
    r"|之前|之后|最早|多久|上周|上个月|何时|变更|改成|换成|迁移到|最新状态|最近一次|先后顺序|"
    r"哪[天年月]|(?:多少|几)(?:天|周|个月|年|小时|分钟)",
    re.IGNORECASE,
)
_SOURCE_DATE = re.compile(r"(?:session date|conversation date|会话日期|对话日期)\s*[:：]\s*"
                          r"(\d{4}[-/]\d{2}[-/]\d{2})(?:\s*\(\w{1,9}\))?"
                          r"(?:(?:[ T])(\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?))?", re.IGNORECASE)


def asks_for_snapshot(query: str) -> bool:
    return bool(_SNAPSHOT.search(query) and not _DISTINCT_EVENTS.search(query))


def needs_source_dates(query: str) -> bool:
    return asks_for_snapshot(query) or bool(_TEMPORAL.search(query))


def reading_guidance(query: str) -> str:
    """Fixed reader instruction, kept outside every quoted source."""
    if not asks_for_snapshot(query):
        return ""
    if re.search(r"[\u4e00-\u9fff]", query):
        return "比较同一事项在不同日期的记录。当前状态以最新一次明确报告的数值为准。较早的累计值反映当时的进度，不能重复相加。"
    return ("Compare dated statements about the same item. Use the most recent explicit value for its current state. "
            "Earlier cumulative figures describe earlier states, and must not be added together.")


def canonical_report_date(value: Any) -> str | None:
    """Render a valid supplied date without inventing a time or timezone."""
    if not isinstance(value, str) or len(value) > 40:
        return None
    try:
        return (date.fromisoformat(value) if len(value) == 10 else datetime.fromisoformat(value)).isoformat()
    except ValueError:
        return None


def transcript_header_date(text: str) -> str | None:
    match = _SOURCE_DATE.fullmatch(text.strip()) if len(text) <= 100 else None
    if not match:
        return None
    value = match[1].replace("/", "-") + ("T" + match[2] if match[2] else "")
    return canonical_report_date(value)


def report_date_reference(rows: Iterable[dict]) -> str | None:
    """An unambiguous header is a reference to re-read, never a cached date."""
    headers = {stamp: row["id"] for row in rows if (stamp := transcript_header_date(row["raw_text"]))}
    return next(iter(headers.values())) if len(headers) == 1 else None


def report_source_key(row: Mapping[str, Any]) -> tuple | None:
    """A header can describe another paragraph only within its original source."""
    provenance = row.get("provenance") or {}
    document = provenance.get("source_document_id") or row.get("capture_document_id")
    session = row.get("origin_session")
    scope = (row.get("tenant_id"), row.get("workspace_id"), row.get("owner_subject_id") or row.get("owner_subject"),
             provenance.get("agent_id"), session)
    if isinstance(document, str) and re.fullmatch(r"[0-9a-f]{64}", document):
        return (*scope, document)
    if session and session != LOCAL_DEVELOPMENT_SUBJECT_ID and all(scope[:4]):
        return scope
    return None


def verified_report_date(body: Mapping[str, Any], header: Mapping[str, Any]) -> str | None:
    key = report_source_key(body)
    if key is None or key != report_source_key(header):
        return None
    text = header.get("raw_text")
    return transcript_header_date(text) if isinstance(text, str) else None


_COLLECTION = re.compile(
    r"\b(?:how (?:many|often)|how much (?:have|did|do|in total)|(?:list|name|enumerate) "
    r"(?:all|every)|what (?:are|were) all|(?:total )?count of|number of|total count|in total|"
    r"(?:each|every) time|across (?:my |our |the )?"
    r"(?:sessions|conversations)|between .+? and .+?(?:days|weeks|months))\b",
    re.IGNORECASE,
)
_CJK_COLLECTION = re.compile(
    r"合计|有多少|统计|汇总|盘点|一共|总共|总计"
    r"|(?:有|了)?(?:多少|几)(?:小时|分钟|个月|[次个场件天周月年种本部轮条项])"
    r"|列出(?:全部|所有)|历次|跨会话",
)
_CJK_COLLECTION_FRAMING = frozenset({"请", "请问", "有", "了", "共", "我们", "我"})
_FRAMING_WORDS = frozenset({
    "a", "all", "am", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "every", "for", "from", "had", "has", "have", "how", "i", "in", "is", "it", "list",
    "many", "me", "much", "my", "number", "of", "often", "on", "or", "our", "that", "the",
    "them", "there", "these", "this", "to", "total", "was", "we", "were", "what", "which", "with",
})
_QUESTION_WORDS = _FRAMING_WORDS | frozenset({
    "about", "can", "could", "give", "in", "please", "remember", "tell", "us", "when",
    "where", "who", "whom", "why", "would", "you", "your",
})


def conversation_subject(query: str) -> str:
    """Require a topic so generic question words cannot displace ordinary memory hits."""
    words = re.findall(r"\w+(?:[./:-]\w+)*", query.lower())
    return " ".join(word for word in words if word not in _QUESTION_WORDS)


def asks_about_user(query: str) -> bool:
    """First-person recall gives first-hand accounts a modest preference."""
    if re.search(r"\b(?:did you|you (?:gave|made|said|suggested|recommended|told|wrote))\b|你(?:曾经|之前|当时)?(?:推荐|说|建议|写)", query, re.IGNORECASE):
        return False
    return re.search(r"\b(?:i|me|my|mine|we|our|ours)\b|我", query, re.IGNORECASE) is not None


def collection_subject(query: str) -> str:
    """Return the topical words of a count/list query, or an empty string."""
    text, chinese_matches = _CJK_COLLECTION.subn(" ", query)
    if not chinese_matches and not _COLLECTION.search(query):
        return ""
    terms = re.findall(r"\w+(?:[./:-]\w+)*", text.lower())
    return " ".join(term for term in terms if term not in _FRAMING_WORDS and term not in _CJK_COLLECTION_FRAMING)


def session_coverage(ranked: list[SearchResult], sessions: Mapping[str, Hashable]) -> list[SearchResult]:
    """Diversify trusted session slots, preserving all other ranked positions."""
    seen: set[Hashable] = set()
    first: list[SearchResult] = []
    later: list[SearchResult] = []
    for hit in ranked:
        origin = sessions.get(hit.func_id)
        if origin is None:
            continue
        if origin in seen:
            later.append(hit)
        else:
            seen.add(origin)
            first.append(hit)
    if len(seen) < 2 or not later:
        return ranked
    reordered = iter(first + later)
    return [next(reordered) if hit.func_id in sessions else hit for hit in ranked]


def has_dialogue(rows: Iterable[dict[str, Any]]) -> bool:
    """Recognize captured exchanges without relying on a host or import format."""
    return has_dialogue_texts(row["raw_text"] for row in rows if not row.get("is_trajectory"))


def _source_group(row: dict[str, Any]) -> tuple[Any, ...]:
    provenance = row.get("provenance") or {}
    session = row.get("origin_session")
    if session and session != LOCAL_DEVELOPMENT_SUBJECT_ID:
        unit: tuple[str, Any] = ("session", session)
    elif provenance.get("source_document_id"):
        unit = ("document", provenance["source_document_id"])
    else:
        unit = ("capture", row.get("created_at") or row["id"])
    return (
        row.get("tenant_id"),
        row.get("workspace_id"),
        row.get("owner_subject_id"),
        provenance.get("agent_id"),
        *unit,
    )


_SESSION_VEC_CACHE_LOCK = threading.Lock()
_SESSION_VEC_CACHE: WeakKeyDictionary[Any, OrderedDict[str, list[float]]] = WeakKeyDictionary()
_SESSION_VEC_CACHE_MAX = 1024


def _coerce_float_vec(raw: Any) -> list[float]:
    if raw is None:
        return []
    return [float(x) for x in raw]


def _embed_session_docs_cached(embedder: Any, doc_texts: list[str]) -> list[list[float]]:
    """Embed session/passage texts with a bounded per-embedder LRU cache."""
    digests = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in doc_texts]
    cache: OrderedDict[str, list[float]] | None = None
    with _SESSION_VEC_CACHE_LOCK:
        try:
            cache = _SESSION_VEC_CACHE.get(embedder)
            if cache is None:
                cache = OrderedDict()
                _SESSION_VEC_CACHE[embedder] = cache
            cached: dict[int, list[float]] = {}
            for idx, dig in enumerate(digests):
                vec = cache.get(dig)
                if vec is not None:
                    cache.move_to_end(dig)
                    cached[idx] = vec
        except TypeError:
            cache = None
            cached = {}

    missing_indices = [idx for idx in range(len(doc_texts)) if idx not in cached]
    if missing_indices:
        missing_texts = [doc_texts[idx] for idx in missing_indices]
        embed_docs = getattr(embedder, "embed_documents", None) or getattr(embedder, "embed_batch", None)
        if callable(embed_docs):
            fresh = [_coerce_float_vec(v) for v in embed_docs(missing_texts)]
        else:
            embed_doc = getattr(embedder, "embed_document", None) or embedder.embed
            fresh = [_coerce_float_vec(embed_doc(t)) for t in missing_texts]
        for idx, vec in zip(missing_indices, fresh, strict=False):
            cached[idx] = vec
        if cache is not None:
            with _SESSION_VEC_CACHE_LOCK:
                for idx, vec in zip(missing_indices, fresh, strict=False):
                    dig = digests[idx]
                    cache[dig] = vec
                    cache.move_to_end(dig)
                while len(cache) > _SESSION_VEC_CACHE_MAX:
                    cache.popitem(last=False)
    return [cached.get(idx, []) for idx in range(len(doc_texts))]


def _dense_cosine(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = sum(a * a for a in vec_a) ** 0.5
    norm_b = sum(b * b for b in vec_b) ** 0.5
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _dense_rank_items(
    query: str,
    items: list[tuple[Any, str]],
    embedder: Any,
    *,
    min_cosine: float = 0.20,
    max_items: int = 128,
) -> list[tuple[Any, str, float]]:
    """Compute bounded dense semantic ranking when a neural embedder is active."""
    if embedder is None or not items or not getattr(embedder, "is_dense", False):
        return []
    bounded = items[:max_items]
    try:
        embed_query = getattr(embedder, "embed_query", None)
        qvec = _coerce_float_vec(embed_query(query) if callable(embed_query) else embedder.embed(query))
        if not qvec or not any(qvec):
            return []
        doc_texts = [body[:2000] for _, body in bounded]
        dvecs = _embed_session_docs_cached(embedder, doc_texts)
    except Exception:  # noqa: BLE001 - dense session fusion degrades cleanly to BM25
        return []
    scored: list[tuple[Any, str, float]] = []
    for (item, body), dvec in zip(bounded, dvecs, strict=False):
        sim = _dense_cosine(qvec, dvec)
        if sim >= min_cosine:
            scored.append((item, body, sim))
    scored.sort(key=lambda entry: entry[2], reverse=True)
    return scored


def _group_recency_key(group: dict[str, dict[str, Any]]) -> str:
    return max((str(row.get("created_at") or "") for row in group.values()), default="")


def _fuse_session_legs(
    bm25_ranked: list[tuple[dict[str, dict[str, Any]], str, float]],
    dense_ranked: list[tuple[dict[str, dict[str, Any]], str, float]],
    limit: int,
    *,
    k: int = 60,
) -> list[tuple[dict[str, dict[str, Any]], str, float]]:
    if not dense_ranked:
        return bm25_ranked[:limit]
    if not bm25_ranked:
        return dense_ranked[:limit]
    scores: dict[tuple[Any, ...], float] = {}
    items: dict[tuple[Any, ...], tuple[dict[str, dict[str, Any]], str]] = {}
    for leg in (bm25_ranked, dense_ranked):
        for rank, (group, body, _raw_score) in enumerate(leg):
            key = _source_group(next(iter(group.values())))
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            items.setdefault(key, (group, body))
    ordered = sorted(scores, key=lambda key: -scores[key])
    # Scale RRF into the same positive range expected by ``score / (score + 1)``.
    return [(items[key][0], items[key][1], scores[key] * (k + 1)) for key in ordered[:limit]]


_USER_LINE = re.compile(
    r"^[ \t]*(?:\[[^\]\n]{1,160}\][ \t]*)?(?:user|human|用户|使用者)[ \t]*[:：][ \t]*([^\r\n]*)",
    re.IGNORECASE | re.MULTILINE,
)


_FAMILY_TERMS = {
    "siblings": "brother brothers sister sisters",
    "children": "child son sons daughter daughters kids",
    "parents": "father mother mom dad mum",
    "grandparents": "grandfather grandmother grandma grandpa",
    "孩子": "儿子 女儿",
    "父母": "父亲 母亲 爸爸 妈妈",
    "兄弟姐妹": "哥哥 弟弟 姐姐 妹妹",
}
_SOFTWARE_RELATION = re.compile(
    r"\b(?:tree|nodes?|director(?:y|ies)|process(?:es)?|threads?|classes?|commits?|dom|elements?|folders?)\b"
    r"|进程|节点|目录|线程", re.IGNORECASE,
)
_AGE_QUESTION = re.compile(
    r"\b(?:how old|age|older than|younger than|years? (?:older|younger)|years? (?:will|would) \w+ be)\b"
    r"|几岁|多大|年龄|年纪", re.IGNORECASE,
)
_PERSONAL_AGE = re.compile(
    r"\bi(?:['’]m| am) (?:now |already )?(?:[1-9]\d?|1[01]\d)(?=\s*(?:[,;.!]|$|years? old\b))"
    r"|我(?:今年|已经|刚满)?\d{1,3}岁", re.IGNORECASE,
)


def _personal_terms(query: str) -> list[str]:
    if not asks_about_user(query) or _SOFTWARE_RELATION.search(query):
        return []
    extra = []
    words = set(re.findall(r"[a-z]+", query.lower()))
    for family, roles in _FAMILY_TERMS.items():
        if family in words or (not family.isascii() and family in query):
            extra.extend(roles.split())
    if _AGE_QUESTION.search(query):
        extra.extend(("age", "birthday", "born", "turned", "turning", "old", "生日", "岁"))
    return extra


def _session_topic(topic: str, *, query: str = "") -> str:
    """Expand inflections and personal categories only on the session retrieval leg."""
    terms = topic.split()
    extra: dict[str, None] = {}
    for word in terms:
        if len(word) < 5 or not word.isascii() or not word.isalpha():
            continue
        if word.endswith("ies"):
            extra[word[:-3] + "y"] = None
        elif word.endswith(("ches", "shes", "sses", "xes", "zes")):
            extra[word[:-2]] = None
        elif word.endswith("s") and not word.endswith(("ss", "us", "is", "ous")):
            extra[word[:-1]] = None
        elif word.endswith("ied"):
            extra[word[:-3] + "y"] = None
        elif word.endswith(("ing", "ed")):
            stem = word[:-3] if word.endswith("ing") else word[:-2]
            if len(stem) >= 3:
                extra[stem] = extra[stem + "e"] = None
                if len(stem) > 3 and stem[-1] == stem[-2]:
                    extra[stem[:-1]] = None
    for alias in _personal_terms(query):
        extra[alias] = None
    originals = set(terms)
    return " ".join([*terms, *(term for term in extra if term not in originals)])


def _report_span(body: str, terms: set[str]) -> str:
    """Keep the contiguous original span from the first to last relevant user turn."""
    start = end = None
    for match in _USER_LINE.finditer(body):
        if not terms.intersection(_tokenize_search_text(match[1])) and not (
            "age" in terms and _PERSONAL_AGE.search(match[1])
        ):
            continue
        if start is None:
            start = match.start()
        next_turn = _SPEAKER.search(body, match.end())
        end = next_turn.start() if next_turn else len(body)
    return body[start:end].rstrip() if start is not None else body


_ANSWER_RECALL = re.compile(
    r"\b(?:you (?:previously |originally |had )?(?:mentioned|replied|wrote|suggested|recommended|"
    r"answered|explained|provided|listed|gave|proposed|said|told)|your (?:earlier |previous )?"
    r"(?:answer|response|suggestion|recommendation|reply)|did you (?:recommend|suggest|say|mention|list)|"
    r"our (?:previous|earlier|last|prior) (?:conversation|discussion|chat))\b"
    r"|你(?:上次|刚才|之前|当时|曾经)?(?:说过|建议|提到|列出|推荐|回答|给出)|你(?:上次|之前)?的(?:答复|建议|回复)",
    re.IGNORECASE,
)
_ASSISTANT_LINE = re.compile(r"^(?:assistant|agent|助手|助理)[ \t]*[:：]", re.IGNORECASE | re.MULTILINE)


def _asks_for_reply(query: str) -> bool:
    """Recall the other speaker's response, even after a first-person preface."""
    return bool(_ANSWER_RECALL.search(query)) and not re.search(
        r"\b(?:did I|I (?:mentioned|said|told|reported|chose|bought|decided)|my own)\b|我(?:说过|提到|决定|选择|买了)",
        query, re.IGNORECASE,
    )


def fit_session_reports(
    results: list[SearchResult], session_ids: set[str], query: str, max_tokens: int,
) -> tuple[list[SearchResult], bool]:
    """Trim surrounding dialogue only when entire sources would otherwise be lost."""
    if len(session_ids) < 2 or not asks_about_user(query) or _asks_for_reply(query):
        return results, False
    costs = [max(r.token_estimate, len(r.summary) // 4 + 1) for r in results]
    excess = sum(costs) - max_tokens
    if excess <= 0:
        return results, False
    terms = set(_filter_query_terms(_tokenize_search_text(_session_topic(conversation_subject(query), query=query))))
    options = []
    for i, hit in enumerate(results):
        if hit.func_id not in session_ids or hit.token_estimate > len(hit.summary) // 4 + 1:
            continue
        snippet = _report_span(hit.summary, terms)
        saving = costs[i] - (len(snippet) // 4 + 1)
        if saving > 0:
            options.append((saving, i, snippet))
    fitted = list(results)
    for saving, i, snippet in sorted(options, reverse=True):
        fitted[i] = replace(results[i], summary=snippet, token_estimate=costs[i] - saving)
        excess -= saving
        if excess <= 0:
            break
    return fitted, bool(options)


def _rank_session_field(
    topic: str, bodies: dict[Any, str], *, user_weight: float,
) -> list[tuple[Any, str, float]]:
    """Score full text and first-hand statements, returning only original bodies.

    Speaker labels are relevance hints within the already visible corpus.
    They never supply an identity, trust tier or permission.
    """
    keys = {key: key for key in bodies}
    # A statement like "I'm 35." need not contain the noun "age".
    # Index the hint only for age questions, never emit it as source text.
    projected = bodies
    if user_weight and "age" in topic.split():
        projected = {
            key: body + " age" if any(_PERSONAL_AGE.search(t) for t in _USER_LINE.findall(body)) else body
            for key, body in bodies.items()
        }
    ranked = local_bm25_search(
        text=topic, functions=keys, top_k=len(keys), bm25_only=True, text_factory=projected.__getitem__,
    )
    if projected is not bodies:
        ranked = [(key, bodies[key], score) for key, _, score in ranked]
    if not user_weight or not ranked:
        return ranked
    reports = {key: report for key, body in bodies.items() if (report := "\n".join(_USER_LINE.findall(body)))}
    if not reports:
        return ranked
    evidence = local_bm25_search(
        text=topic, functions={key: key for key in reports},
        top_k=len(reports), bm25_only=True, text_factory=reports.__getitem__,
    )
    bonus = {key: score * user_weight for key, _, score in evidence}
    scored = [(key, body, score + bonus.get(key, 0.0)) for key, body, score in ranked]
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored


def _dense_passage_candidates(
    selected: list[tuple[dict[str, dict[str, Any]], str, float]], limit: int,
) -> list[tuple[dict[str, Any], str]]:
    # Interleave sources before applying the neural budget. A single long
    # transcript must not monopolise every embedding slot.
    waves = zip_longest(*(group.values() for group, _, _ in selected))
    rows = (row for wave in waves for row in wave if row is not None)
    return [(row, row["raw_text"]) for row in islice(rows, limit)]


def _select_best_passage_per_group(
    text: str,
    topic: str,
    selected: list[tuple[dict[str, dict[str, Any]], str, float]],
    *,
    embedder: Any | None = None,
    supporting: list[tuple[dict[str, Any], str]] | None = None,
) -> dict[tuple[Any, ...], tuple[dict[str, Any], str]]:
    candidates = {pid: row for group, _, _ in selected for pid, row in group.items()}
    reply = _asks_for_reply(text)
    user_question = asks_about_user(text) and not reply
    lexical = _rank_session_field(
        topic, {pid: row["raw_text"] for pid, row in candidates.items()},
        user_weight=2.0 if user_question else 0.0,
    )
    ranked = [(candidates[pid], body, score) for pid, body, score in lexical]
    dense_passages = _dense_rank_items(
        text,
        _dense_passage_candidates(selected, 256),
        embedder,
        min_cosine=0.15,
        max_items=256,
    )
    if dense_passages:
        dense_by_id = {row["id"]: score for row, _body, score in dense_passages}
        seen_ids = {row["id"] for row, _body, _score in ranked}
        combined: list[tuple[dict[str, Any], str, float]] = [
            (row, body, score + 2.0 * dense_by_id.get(row["id"], 0.0))
            for row, body, score in ranked
        ]
        for row, body, dscore in dense_passages:
            if row["id"] not in seen_ids:
                combined.append((row, body, 2.0 * dscore))
        ranked = combined
    quantity = requested_quantity(text)
    if reply or user_question or quantity is not None:

        def passage_score(item: tuple[dict[str, Any], str, float]) -> float:
            _, body, score = item
            if reply and _USER_LINE.search(body) and not _ASSISTANT_LINE.search(body):
                score *= 0.2
            if user_question and starts_with_user_turn(body):
                score *= 1.4
            if quantity is None:
                return score
            report = "\n".join(_USER_LINE.findall(body)) if user_question else ""
            weight = quantity_report_weight(report or body, quantity)
            # A user question can repeat every query term without reporting
            # anything. Do not compound the first-person bonus in that case.
            if report and weight < 1.0:
                weight *= 0.5
            return score * weight

        ranked.sort(key=passage_score, reverse=True)
    elif dense_passages:
        ranked.sort(key=lambda item: item[2], reverse=True)
    best: dict[tuple[Any, ...], tuple[dict[str, Any], str]] = {}
    lead = _source_group(next(iter(selected[0][0].values()))) if selected else None
    for row, body, _ in ranked:
        key = _source_group(row)
        if key not in best:
            best[key] = row, body
        elif (
            supporting is not None and key == lead and reply and len(supporting) < 2
            and body != best[key][1] and all(body != prior for _, prior in supporting)
            and (_ASSISTANT_LINE.search(body) or not _USER_LINE.search(body))
        ):
            supporting.append((row, body))
    return best


def rank_session_passages(
    text: str,
    rows: Iterable[dict[str, Any]],
    limit: int,
    *,
    conversations_only: bool,
    embedder: Any | None = None,
) -> list[SearchResult]:
    """Rank committed source documents, then select evidence using corpus-wide passage weights.

    Identity, visibility and validity are established by the caller. A passage
    retains its own ID and full verbatim body even when its source ranked first.
    When a dense *embedder* (``is_dense=True``) is supplied, semantic similarity
    is RRF-fused with BM25 so low-lexical-overlap cross-session paraphrases are
    still recalled.
    """
    groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(_source_group(row), {})[row["id"]] = row
    if len(groups) < 2 and not conversations_only:
        return []
    topic = _session_topic(collection_subject(text) or conversation_subject(text), query=text)
    bodies = {key: "\n".join(row["raw_text"] for row in group.values()) for key, group in groups.items()}
    personal = asks_about_user(text) and not _asks_for_reply(text)
    lexical = _rank_session_field(topic, bodies, user_weight=1.0 if personal else 0.0)
    bm25_selected = [(groups[key], body, score) for key, body, score in lexical[:limit]]
    dense_selected = []
    if getattr(embedder, "is_dense", False):
        recent = sorted(groups, key=lambda key: _group_recency_key(groups[key]), reverse=True)
        dense_selected = _dense_rank_items(text, [(groups[key], bodies[key]) for key in recent[:128]], embedder)
    selected = _fuse_session_legs(bm25_selected, dense_selected, limit)
    if conversations_only and not any(has_dialogue(group.values()) for group, _, _ in selected):
        return []
    supporting: list[tuple[dict[str, Any], str]] = []
    best = _select_best_passage_per_group(text, topic, selected, embedder=embedder, supporting=supporting)
    hits: list[SearchResult] = []
    dated_query = needs_source_dates(text)
    for group, _, score in selected:
        key = _source_group(next(iter(group.values())))
        if key not in best:
            continue
        row, body = best[key]
        hits.append(
            SearchResult(
                func_id=row["id"],
                name=body[:50],
                domain="",
                relevance_score=score / (score + 1.0),
                summary=body,
                origin=row.get("origin_session") or "",
                source_type=SourceType.WIKI,
                trust_tier=row.get("trust_tier", 3),
                created_at=row.get("created_at"),
                updated_at=row.get("created_at"),
                report_date_reference=report_date_reference(group.values()) if dated_query else None,
            )
        )
    # A long answer can span several independently authorized paragraphs.
    # Keep at least two sources ahead of continuations and never join IDs.
    if hits and supporting and has_dialogue(selected[0][0].values()):
        for pos, (row, body) in enumerate(supporting, 2):
            hits.insert(pos, replace(
                hits[0], func_id=row["id"], name=body[:50], summary=body,
                trust_tier=row.get("trust_tier", 3), created_at=row.get("created_at"),
                updated_at=row.get("created_at"),
            ))
    return hits[:limit]
