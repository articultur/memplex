"""Intent classification -- memory type and query scope heuristics.

Pure, dependency-free heuristics used by :class:`MemplexService`:

- :func:`detect_memory_type` classifies raw text into one of the four
  memory types (``function`` | ``fact`` | ``preference`` | ``observation``).
- :func:`classify_observation` classifies observation text into a structured
  category (``bugfix`` | ``decision`` | ``change`` | ``discovery`` |
  ``note``), with tool-name priority over text keywords.
- :func:`detect_scope_by_keywords` maps a query string to a
  :class:`QueryScope` via multi-label keyword scoring (the keyword
  fallback half of ``MemplexService._detect_scope``; the LLM half stays
  on the service because it needs the LLM enhancer and event-loop
  juggling).

Both functions are extracted as module-level pure functions so they can
be unit-tested directly without instantiating a service.

Usage::

    from memplex.intent import detect_memory_type, detect_scope_by_keywords
    from memplex.models import QueryScope

    mt = detect_memory_type("用户偏好暗色主题")        # -> "preference"
    scope = detect_scope_by_keywords("整体架构设计")   # -> QueryScope.SYNTHESIS
"""

from __future__ import annotations

import logging
import re

from memplex.models import QueryScope
from memplex.models.memory import DEFAULT_OBSERVATION_CATEGORY

logger = logging.getLogger(__name__)


# ── Memory type classification ────────────────────────────────────────


_OBS_KEYWORDS_EN_RE = re.compile(
    r"\b(?:observe[ds]?|observing|notice[ds]?|noticing|happened|occurred)\b",
    re.IGNORECASE,
)
_OBS_KEYWORDS_ZH = ("事件", "观察", "发生", "记录")

_PREF_KEYWORDS_EN_RE = re.compile(
    r"\b(?:prefer(?:s|red)?|like[sd]?|dislike[sd]?|want(?:s|ed)?|always|never)\b",
    re.IGNORECASE,
)
_PREF_KEYWORDS_ZH = ("喜欢", "偏好", "讨厌", "倾向", "总是", "从不")

_FACT_KEYWORDS_EN_RE = re.compile(
    r"\b(?:is|are|means|defined\s+as|refers\s+to)\b",
    re.IGNORECASE,
)
_FACT_KEYWORDS_ZH = ("是", "意味着", "定义为", "指的是", "事实")

# Large structured UI/trajectory/log dumps contain incidental words like
# "Preferences", "like", or "is" inside accessibility trees or traces; they
# represent episodic/procedural records rather than personal preferences.
_STRUCTURED_DUMP_RE = re.compile(
    r"\[trajectory\s|\bobs=|\baction=|\bthought=|https?://",
    re.IGNORECASE,
)


def detect_memory_type(text: str) -> str:
    """Heuristic: classify text into a memory type.

    Returns one of ``"function"`` | ``"fact"`` | ``"preference"`` |
    ``"observation"``.
    """
    text_lower = text.lower()

    if len(text) > 500 and _STRUCTURED_DUMP_RE.search(text):
        return "function"

    # Observation patterns (word-boundary EN, substring ZH).
    if _OBS_KEYWORDS_EN_RE.search(text_lower) or any(k in text_lower for k in _OBS_KEYWORDS_ZH):
        return "observation"

    # Preference patterns (word-boundary EN, substring ZH).
    if _PREF_KEYWORDS_EN_RE.search(text_lower) or any(k in text_lower for k in _PREF_KEYWORDS_ZH):
        return "preference"

    # Fact patterns (word-boundary EN, substring ZH).
    if _FACT_KEYWORDS_EN_RE.search(text_lower) or any(k in text_lower for k in _FACT_KEYWORDS_ZH):
        return "fact"

    # Default: function (procedural / action-oriented)
    return "function"


# ── Observation category classification ──────────────────────────────

# Rule-based classifier for the structured Observation.category field
# (see ``OBSERVATION_CATEGORIES`` in memplex.models.memory).  Pure
# keyword heuristics, mirroring detect_memory_type's style: English
# keywords match on word boundaries, CJK keywords match as substrings.

# Tool names that imply a category regardless of text.  Checked first.
_CHANGE_TOOLS = {"write", "edit", "multiedit", "notebookedit"}

_OBS_CATEGORY_KEYWORDS_EN = {
    "bugfix": [
        "error",
        "fix",
        "fixed",
        "fixes",
        "bug",
        "bugfix",
        "crash",
        "exception",
        "failed",
        "failure",
        "traceback",
    ],
    "decision": ["decide", "decided", "decision", "chose", "chosen", "adopt", "adopted"],
    "change": ["create", "created", "delete", "deleted", "modify", "modified", "add", "added"],
    "discovery": ["found", "discover", "discovered", "located", "identify", "identified"],
}

_OBS_CATEGORY_KEYWORDS_ZH = {
    "bugfix": ["修复", "报错", "异常", "错误", "崩溃"],
    "decision": ["决定", "采用", "选型"],
    "change": ["修改", "新增", "删除", "创建", "添加"],
    "discovery": ["发现", "定位到", "找到"],
}


def classify_observation(text: str, tool_name: str = "") -> str:
    """Classify observation text into a structured category.

    Returns one of ``"bugfix"`` | ``"decision"`` | ``"change"`` |
    ``"discovery"`` | ``"note"`` (the fallback).

    *tool_name* (the tool that produced the observation) takes priority:
    file-mutation tools (Write/Edit/MultiEdit/NotebookEdit) map to
    ``"change"`` directly; a Bash observation whose text mentions errors
    maps to ``"bugfix"``.  Otherwise the text is keyword-scored in the
    fixed order bugfix > decision > discovery > change, first match wins.
    """
    text_lower = text.lower()
    tool_lower = tool_name.lower()

    # Tool-name priority.
    if tool_lower in _CHANGE_TOOLS:
        return "change"
    if tool_lower == "bash" and _matches_category(text_lower, "bugfix"):
        return "bugfix"

    # Text keywords, in precedence order.
    for category in ("bugfix", "decision", "discovery", "change"):
        if _matches_category(text_lower, category):
            return category
    return DEFAULT_OBSERVATION_CATEGORY


def _matches_category(text_lower: str, category: str) -> bool:
    """True if *text_lower* hits any keyword for *category* (EN boundary, ZH substring)."""
    if any(re.search(rf"\b{re.escape(k)}\b", text_lower) for k in _OBS_CATEGORY_KEYWORDS_EN[category]):
        return True
    return any(k in text_lower for k in _OBS_CATEGORY_KEYWORDS_ZH[category])


# ── Query scope classification (keyword fallback) ─────────────────────


# Negation / stop prefixes stripped before keyword scoring so that
# "不要搜索" does not falsely trigger the "search" immediate keyword.
NEGATION_PREFIXES = [
    "不",
    "没有",
    "没",
    "非",
    "不是",
    "un",
    "not",
    "no ",
    "non-",
]

# Multi-label keyword table. Highest score wins; ties resolve to ALL
# (multi-path merge). Exposed as a module constant for testability.
SCOPE_KEYWORDS: dict[QueryScope, list[str]] = {
    QueryScope.RELATION: [
        "影响",
        "依赖",
        "调用",
        "关系",
        "哪些",
        "affect",
        "depend",
        "call",
        "relation",
        "impact",
    ],
    QueryScope.SYNTHESIS: [
        "设计",
        "架构",
        "概述",
        "整体",
        "概念",
        "原理",
        "design",
        "architecture",
        "overview",
        "concept",
        "how does",
    ],
    QueryScope.IMMEDIATE: [
        "在哪",
        "定义",
        "是什么",
        "查找",
        "搜索",
        "where",
        "define",
        "what is",
        "find",
        "search",
    ],
}


def _scope_keyword_matches(keyword: str, text: str) -> bool:
    """Match CJK keywords by substring and ASCII keywords at word starts.

    Bare substring matching caused English suffixes like ``-cally`` in
    ``typically`` / ``automatically`` / ``specifically`` to match ``"call"``
    and misroute unrelated queries into :attr:`QueryScope.RELATION`.
    """
    if not keyword.isascii():
        return keyword in text
    return re.search(rf"\b{re.escape(keyword)}", text) is not None


def detect_scope_by_keywords(text: str) -> QueryScope:
    """Map a query string to a :class:`QueryScope` via keyword scoring.

    Multi-label scoring: each scope accumulates one point per matched
    keyword. The highest-scoring scope wins. Ties resolve to
    :attr:`QueryScope.ALL` (multi-path merge). When no keyword matches,
    falls back to :attr:`QueryScope.IMMEDIATE`.

    This is the keyword fallback half of
    :meth:`MemplexService._detect_scope`; the LLM-driven half remains on
    the service.
    """
    text_lower = text.lower()
    cleaned = text_lower
    for neg in NEGATION_PREFIXES:
        cleaned = cleaned.replace(neg, " ")

    scores = {
        scope: sum(1 for k in kw if _scope_keyword_matches(k, cleaned))
        for scope, kw in SCOPE_KEYWORDS.items()
    }
    max_score = max(scores.values())
    if max_score == 0:
        return QueryScope.IMMEDIATE
    top_scopes = [s for s, v in scores.items() if v == max_score]
    return QueryScope.ALL if len(top_scopes) > 1 else top_scopes[0]


# ── Counting / enumeration intent detection ───────────────────────────

_COUNTING_EN_RE = re.compile(
    r"\bhow\s+(?:many|often)\b"
    r"|\bhow\s+much\s+(?:have|has|had|did|do|does|in\s+total|money|time|was|were)\b"
    r"|\b(?:total\s+(?:number|count)|number\s+of|count\s+of|in\s+total)\b"
    r"|\b(?:count|tally|sum\s+up|enumerate|list\s+all|list\s+every|name\s+all|name\s+every|what\s+(?:are|were)\s+all)\b"
    r"|\b(?:each|every)\s+time\b",
    re.IGNORECASE,
)

_COUNTING_ZH_RE = re.compile(
    r"多少(?:次|个|场|件|天|周|个月|月|年|种|本|部|项|家|位|名|小时|分钟|钱)"
    r"|几(?:次|个|场|件|天|周|个月|月|年|种|本|部|项|家|位|名|小时|分钟)"
    r"|一共|总共|总计|合计|有多少|统计|汇总|盘点|列出(?:全部|所有)|历次|跨会话"
)


def is_counting_query(text: str) -> bool:
    """Return True when *text* asks to count, total, or enumerate instances."""
    if not text or not text.strip():
        return False
    return bool(_COUNTING_EN_RE.search(text) or _COUNTING_ZH_RE.search(text))


# ── Procedural / troubleshooting intent detection ─────────────────────

_PROCEDURAL_EN_RE = re.compile(
    r"\bhow\s+(?:to|do\s+(?:i|we|you)|can\s+(?:i|we))\b"
    r"|\b(?:steps?\s+to|procedure|runbook|playbook|workflow|troubleshoot(?:ing)?|"
    r"debug(?:ging)?|workaround|fix(?:ing)?|resolve|resolution|error|exception|"
    r"traceback|gotcha|pitfall)\b",
    re.IGNORECASE,
)

_PROCEDURAL_ZH_RE = re.compile(
    r"怎么(?:办|做|解决|排查|修复|部署|配置|回滚)"
    r"|如何(?:解决|排查|修复|部署|配置|回滚|处理)"
    r"|步骤|流程|排查|报错|异常|故障|绕过|规避|踩坑|指南"
)


def is_procedural_query(text: str) -> bool:
    """Return True when *text* asks how to perform, debug, or resolve something."""
    if not text or not text.strip():
        return False
    return bool(_PROCEDURAL_EN_RE.search(text) or _PROCEDURAL_ZH_RE.search(text))


# ── Preference / recommendation intent detection ─────────────────────

_PREFERENCE_QUERY_EN_RE = re.compile(
    r"\b(?:suggest(?:ions?)?|recommend(?:ation)?s?|prefer(?:ence|red|s)?|"
    r"favou?rite|complement\s+my|suitable\s+for\s+me|might\s+(?:i\s+)?find\s+interesting|"
    r"good\s+(?:fit|match)\s+for\s+me|tailored\s+to\s+me)\b",
    re.IGNORECASE,
)

_PREFERENCE_QUERY_ZH_RE = re.compile(
    r"推荐|建议|偏好|喜欢|最爱|适合我|符合我"
)


def is_preference_query(text: str) -> bool:
    """Return True when *text* asks for personalized recommendations or preferences."""
    if not text or not text.strip():
        return False
    return bool(_PREFERENCE_QUERY_EN_RE.search(text) or _PREFERENCE_QUERY_ZH_RE.search(text))


# ── Multi-session / cross-time intent & adaptive orchestration gate ───

_MULTI_SESSION_EN_RE = re.compile(
    r"\b(?:compare|comparison|between\s+\w+\s+and|both\s+of|across\s+(?:my|the|all|our)|"
    r"over\s+(?:time|the\s+(?:past|last))|changed\s+(?:from|since)|timeline|history\s+of|"
    r"previously\s+and|earlier\s+and|which\s+(?:one|of)\s+(?:did|was|had|came)\s+"
    r"(?:first|earlier|later|before|after)|what\s+all|"
    r"all\s+the\s+(?:things|places|books|movies|trips|projects|events|times|restaurants|cities))\b",
    re.IGNORECASE,
)

_MULTI_SESSION_ZH_RE = re.compile(
    r"对比|比较|跨会话|历次|变化|时间线|之前和现在|分别|先后|所有(?:的)?(?:项目|计划|活动|记录|书|地方)"
)


def is_multi_session_query(text: str) -> bool:
    """Return True when *text* requires synthesizing or comparing across sessions."""
    if not text or not text.strip():
        return False
    return bool(_MULTI_SESSION_EN_RE.search(text) or _MULTI_SESSION_ZH_RE.search(text))


def classify_orchestration_trigger(text: str) -> str | None:
    """Return the upfront adaptive-orchestration trigger reason, or ``None``.

    Simple single-hop queries return ``None`` so they skip LLM decomposition
    and PAR unless post-first-pass local retrieval returns low confidence.
    """
    if is_counting_query(text):
        return "counting"
    if is_preference_query(text):
        return "preference"
    if is_multi_session_query(text):
        return "multi_session"
    return None
