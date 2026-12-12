"""Query intent and session coverage for evidence spanning multiple captures."""
from __future__ import annotations

import re
from collections.abc import Hashable, Iterable, Mapping
from datetime import date, datetime
from typing import Any

from memplex.auth import LOCAL_DEVELOPMENT_SUBJECT_ID
from memplex.models import SearchResult, SourceType
from memplex.retrieval.bm25 import local_bm25_search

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
    r"chang(?:e|ed)|updat(?:e|ed)|switch(?:ed)?|migrat(?:e|ed)|mov(?:e|ed)\s+to|replac(?:e|ed)|latest\s+state)\b"
    r"|之前|之后|最早|多久|上周|上个月|何时|变更|改成|换成|迁移到|最新状态",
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
    return has_dialogue_texts(row["raw_text"] for row in rows)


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


def rank_session_passages(
    text: str,
    rows: Iterable[dict[str, Any]],
    limit: int,
    *,
    conversations_only: bool,
) -> list[SearchResult]:
    """Rank committed source documents, then select evidence using corpus-wide passage weights.

    Identity, visibility and validity are established by the caller. A passage
    retains its own ID and full verbatim body even when its source ranked first.
    """
    groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(_source_group(row), {})[row["id"]] = row
    if len(groups) < 2 and not conversations_only:
        return []
    topic = collection_subject(text) or conversation_subject(text)
    selected = local_bm25_search(
        text=topic,
        functions=groups,
        top_k=limit,
        bm25_only=True,
        text_factory=lambda group: "\n".join(row["raw_text"] for row in group.values()),
    )
    if conversations_only and not any(has_dialogue(group.values()) for group, _, _ in selected):
        return []
    candidates = {pid: row for group, _, _ in selected for pid, row in group.items()}
    ranked = local_bm25_search(
        text=topic,
        functions=candidates,
        top_k=len(candidates),
        bm25_only=True,
        text_factory=lambda row: row["raw_text"],
    )
    user_question = asks_about_user(text)
    quantity = requested_quantity(text)
    if user_question or quantity is not None:

        def passage_score(item: tuple[dict[str, Any], str, float]) -> float:
            _, body, score = item
            if user_question and starts_with_user_turn(body):
                score *= 1.4
            return score * quantity_report_weight(body, quantity) if quantity is not None else score

        ranked.sort(key=passage_score, reverse=True)
    best: dict[tuple[Any, ...], tuple[dict[str, Any], str]] = {}
    for row, body, _ in ranked:
        best.setdefault(_source_group(row), (row, body))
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
    return hits
