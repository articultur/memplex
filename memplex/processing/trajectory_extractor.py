"""Enterprise long-trajectory slicer and tri-modal extractor (P1).

Agent trajectories (WebArena / ServiceNow accessibility trees, CLI/SQL/API
execution traces, multi-step runbooks) lose critical operational details when
fed through generic prose paragraph splitting:

- UI control paths and preconditions get buried inside boilerplate DOM nodes.
- Error signatures, failed attempts, and explicit ``do not / workaround``
  gotchas vanish under length truncation.
- Dynamic environment mutations (version bumps, schema/column renames, flag
  toggles, endpoint migrations) are never normalized into single-valued state
  slots that bi-temporal / premise resolution can supersede.

This module provides a pure, zero-dependency extractor that:

1. Detects structured agent trajectories (:func:`is_trajectory_text`).
2. Slices them into state/step granularity (:func:`slice_trajectory_states`)
   while distilling high-signal accessibility/CLI lines from DOM chrome.
3. Emits structured tri-modal memories (:func:`extract_trajectory_memories`):
   - **Procedure** (``Function``, ``domain="procedure"``)
   - **Error / Gotcha** (``Function``, ``domain="error-gotcha"``)
   - **Env State** (``Fact``, ``domain="env-state"`` with canonical ``env_slot``)
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from memplex.models import Fact, FieldValue, Function, SourceDocument
from memplex.models.paragraph import Paragraph, persisted_paragraph_id
from memplex.processing.function_builder import normalize_name

# ── Detection & slicing patterns ──────────────────────────────────────

_TRAJ_HEADER_RE = re.compile(
    r"\[trajectory\s+(?P<tid>[^\s\]]+)(?:\s+env=(?P<env>[^\]]*))?\]",
    re.IGNORECASE,
)
_STATE_LINE_RE = re.compile(
    r"\[(?P<tid>[^\s\]]+)\s*@\s*(?P<url>[^\]]+)\]\s*(?P<body>.*)",
    re.IGNORECASE | re.DOTALL,
)
_STATE_SPLIT_RE = re.compile(
    r"(?m)(?=^\[[^\s\]]+\s*@\s*[^\]]+\])",
    re.IGNORECASE,
)
_STEP_SPLIT_RE = re.compile(
    r"(?m)(?=^\[[^\s\]]+\s*@\s*[^\]]+\]|^(?:step|turn)\s+\d+\s*[:\-])",
    re.IGNORECASE,
)
_STRUCTURED_FIELD_RE = re.compile(
    r"\b(?:action|thought|obs|observation|tool|command|stdout|stderr|status)\s*[:=]",
    re.IGNORECASE,
)
_GOAL_RE = re.compile(
    r"\bGoal:\s*(.+?)(?=\s+\bOutcome:|\n\[|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_OUTCOME_RE = re.compile(r"\bOutcome:\s*(.+?)(?=\n|$)", re.IGNORECASE)
_FIELD_ACTION_RE = re.compile(
    r"\baction[ \t]*[:=][ \t]*(?:(?=\b(?:thought|obs|observation|url)[ \t]*[:=])|"
    r"(.*?)(?=[ \t]+\b(?:thought|obs|observation|url)[ \t]*[:=]|\n|$))",
    re.IGNORECASE,
)
_FIELD_THOUGHT_RE = re.compile(
    r"\bthought[ \t]*[:=][ \t]*(?:(?=\b(?:obs|observation|action|url)[ \t]*[:=])|"
    r"(.*?)(?=[ \t]+\b(?:obs|observation|action|url)[ \t]*[:=]|\n|$))",
    re.IGNORECASE,
)
_FIELD_OBS_EQ_RE = re.compile(
    r"(?:^|(?<=\s))\b(?:obs|observation)[ \t]*=[ \t]*(.*)",
    re.IGNORECASE | re.DOTALL,
)
_FIELD_OBS_RE = re.compile(
    r"(?:^|(?<=\s))\b(?:obs|observation)[ \t]*[:=][ \t]*(.*)",
    re.IGNORECASE | re.DOTALL,
)
_FIELD_ACTION_KEY_RE = re.compile(r"(?:^|(?<=\s))action[ \t]*[:=]", re.IGNORECASE)
_FIELD_THOUGHT_KEY_RE = re.compile(r"(?:^|(?<=\s))thought[ \t]*[:=]", re.IGNORECASE)
_SCREENSHOT_FIELD_RE = re.compile(
    r"(?:^|(?<=[\s\[|]))(?:screenshot|screen_path|image)\s*[:=]\s*([^\s\]|,;\"']{2,260})",
    re.IGNORECASE,
)
_VISUAL_CUE_FIELD_RE = re.compile(
    r"(?:^|(?<=\s))(?:visual_cue|visual|ocr|screen_caption|screen_summary)\s*[:=]\s*([^\n|]{3,400})",
    re.IGNORECASE,
)
_BID_DEF_RE = re.compile(
    r"^\s*\[(?P<bid>[A-Za-z0-9_-]{1,24})\]\s+(?P<rest>.+)$"
)
_ACTION_BID_CALL_RE = re.compile(
    r"\b(?P<verb>click|dblclick|hover|focus|fill|type|press|select_option|check|uncheck|clear|scroll)"
    r"\(\s*['\"](?P<bid>[A-Za-z0-9_-]{1,24})['\"]",
    re.IGNORECASE,
)
_FAILURE_OUTCOME_RE = re.compile(
    r"\b(?:fail(?:ed|ure)?|error|crash(?:ed)?|timeout|timed\s+out|abort(?:ed)?|incomplete|unsuccessful)\b",
    re.IGNORECASE,
)
_RETRY_BACKTRACK_ACTION_RE = re.compile(
    r"\b(?:go_back|back|reload|refresh)\s*\(",
    re.IGNORECASE,
)
_INFEASIBLE_ACTION_RE = re.compile(
    r"\breport_infeasible\s*\(",
    re.IGNORECASE,
)
_RETRY_THOUGHT_RE = re.compile(
    r"\b(?:failed\s+earlier|did\s+not\s+work|didn't\s+work|try(?:ing)?\s+(?:again|another|instead)|"
    r"wrong\s+(?:page|button|field|menu|option)|went\s+back|backtrack|instead\s+of)\b",
    re.IGNORECASE,
)

# ── A11y / DOM distillation patterns ──────────────────────────────────

_PUA_GLYPH_RE = re.compile(r"(?:[\ue000-\uf8ff]|\\u[eEfF][0-9a-fA-F]{3})+")
_NBSP_RE = re.compile(r"(?:\u00a0|\\xa0)+")
_A11Y_ROLES_PATTERN = (
    r"RootWebArea|Iframe|banner|navigation|main|Section|region|search|status|"
    r"heading|button|link|textbox|searchbox|combobox|listbox|option|checkbox|"
    r"radio|switch|tab|tablist|tabpanel|menu|menuitem|menuitemcheckbox|"
    r"menuitemradio|menubar|dialog|alert|alertdialog|tooltip|group|"
    r"table|grid|rowgroup|row|column|columnheader|rowheader|gridcell|cell|"
    r"list|listitem|DescriptionList(?:Term|Detail)?|definition|term|caption|"
    r"Legend|mark|spinbutton|slider|scrollbar|progressbar|meter|DisclosureTriangle|"
    r"contentinfo|complementary|blockquote|code|Details|Summary|Canvas|SvgRoot|"
    r"feed|document|log|LabelText|StaticText|ListMarker|LayoutTable(?:Row|Cell)?|"
    r"LineBreak|note|time|image|img|figure|article|paragraph|strong|generic|"
    r"none|presentation|form|toolbar|tree|treeitem|separator"
)
_BID_PREFIX_RE = re.compile(
    rf"^\[\w+\]\s+(?=(?:{_A11Y_ROLES_PATTERN})\b)",
    re.IGNORECASE,
)
_A11Y_ATTR_NOISE_RE = re.compile(
    r",\s*(?:clickable|visible|focused|atomic|multiselectable=(?:True|False)|"
    r"expanded=False|selected=False|disabled=False|readonly=False|required=False|"
    r"pressed='false'|checked='false'|live='[^']*'|relevant='[^']*'|hasPopup='[^']*'|"
    r"autocomplete='[^']*'|describedby='[^']*'|controls='[^']*'|labelledby='[^']*'|"
    r"orientation='[^']*'|valuetext='[^']*'|valuemin=[^\s,]+|valuemax=[^\s,]+|"
    r"valuenow=[^\s,]+|posinset=[^\s,]+|setsize=[^\s,]+|level=[^\s,]+)",
    re.IGNORECASE,
)
_NOISE_A11Y_RE = re.compile(
    r"^(?:RootWebArea|generic|none|presentation|LineBreak|"
    r"ListMarker(?:\s+['\"][^'\"]*['\"])?|"
    r"(?:LayoutTable(?:Row|Cell)?|StaticText|banner|navigation|main|Section|"
    r"region|search|status|list|listitem|table|grid|rowgroup|row|gridcell|cell|"
    r"group|tablist|DescriptionList(?:Term|Detail)?|definition|term|contentinfo|"
    r"complementary|SvgRoot|LabelText|article|paragraph|strong|image|img|menubar|"
    r"toolbar|alert|separator)\s*(?:['\"]\s*['\"])?)\s*$",
    re.IGNORECASE,
)
_SHELL_CHROME_LINE_RE = re.compile(
    r"^(?:"
    r"navigation\s+'(?:Global skip links|Primary|More menus|Unpinned [^']+menu)'|"
    r"link\s+'(?:Skip to main content|Skip to page content|Skip to Content|Open accessibility preferences)'|"
    r"region\s+'There are 0 announcements displayed'|"
    r"list\s+'Expanded alert list with 0 alerts\.'|"
    r"StaticText\s+'No exact match\. Press Enter for full results\.'|"
    r"button\s+'(?:My ServiceNow landing page|Scope selectors|Sidebar discussions|"
    r"Show help|Show notifications|Overflow Menus|More menus|Pin All menu|"
    r"Create favorite for [^']+|Edit (?:Module|Application) [^']+|Add [^']+ to favorites)'|"
    r"image\s+'ServiceNow Service Management'|"
    r"combobox\s+'Choose search context'(?!.*value=)(?!.*expanded=True)|"
    r"Iframe\s+'Main Content'"
    r")\s*$",
    re.IGNORECASE,
)
_PRE_MAIN_SHELL_RE = re.compile(
    r"^(?:"
    r"button\s+'(?:All|Favorites|History|Workspaces|Admin)'|"
    r"combobox\s+'Search'(?!.*value=)|"
    r"button\s+'[^']+:\s*available'|"
    r"image\s+'[^']+\s+is\s+Available'"
    r")\s*$",
    re.IGNORECASE,
)
_MAIN_LANDMARK_RE = re.compile(
    r"^(?:\[\w+\]\s+)?(?:main(?:\s*['\"]|\s*,|\s*$)|Iframe\s+'Main Content')",
    re.IGNORECASE,
)
_SHORT_DATA_CELL_RE = re.compile(
    r"^(?:gridcell|cell|option|radio|checkbox)\b",
    re.IGNORECASE,
)
_HAS_WORD_CHAR_RE = re.compile(r"[\w\u4e00-\u9fff]")
_ROOT_WEB_AREA_RE = re.compile(r"^RootWebArea\s+['\"](?P<title>.+?)['\"]", re.IGNORECASE)
_GENERIC_SHELL_ROOT_TITLE = "classic | unified navigation app | servicenow"
_STATIC_TEXT_RE = re.compile(r"^StaticText\s+(['\"])(?P<text>.*)\1\s*$", re.IGNORECASE)
_FIRST_QUOTED_LABEL_RE = re.compile(r"^[A-Za-z]+\s+(['\"])(?P<label>[^'\"]+)\1")
_TABLE_BODY_LINE_RE = re.compile(
    r"^(?:gridcell\b|row\b|cell\b|button\s+['\"](?:Preview|Open)\s+record:|"
    r"link\s+['\"]Open\s+record:|checkbox\s+['\"]Select\s+record\b)",
    re.IGNORECASE,
)
_INTERACTIVE_OVERLAY_RE = re.compile(
    r"^(?:menu\b|menuitem(?:checkbox|radio)?\b|dialog\b|alertdialog\b|listbox\b|"
    r"option\b|alert\b|status\b|note\b|"
    r"(?:checkbox|radio|switch)\s+['\"][^'\"]+['\"].*checked=|"
    r"combobox\s+['\"][^'\"]+['\"].*(?:value=|expanded=True))",
    re.IGNORECASE,
)
_A11Y_CONTINUATION_LINE_RE = re.compile(
    rf"^(?:\[\w+\]\s+)?(?:{_A11Y_ROLES_PATTERN})(?:\s+['\"]|\s*,|\s*$)",
    re.IGNORECASE,
)
_A11Y_BID_LINE_RE = re.compile(
    rf"^\s*\[\w+\]\s+(?:{_A11Y_ROLES_PATTERN})\b",
    re.IGNORECASE,
)
_DISTILLED_A11Y_PIPE_RE = re.compile(
    r"(?:^|\|\s*)(?:button|link|gridcell|combobox|menuitem|checkbox|heading|textbox|searchbox|option|dialog)\s+['\"]",
    re.IGNORECASE,
)

# ── Error / Gotcha patterns ───────────────────────────────────────────

_ERROR_CUE_RE = re.compile(
    r"\b(?:error|exception|traceback|failed|failure|denied|forbidden|unauthorized|"
    r"timeout|timed\s+out|crash(?:ed)?|invalid|mismatch|conflict|rejected|"
    r"broken|bug|pitfall|gotcha|caveat|warning|alert|"
    r"http\s*[45]\d\d|status\s*(?:code\s*)?[45]\d\d|sqlstate|ora-\d+|"
    r"errno|econnrefused|enoent|permission\s+denied|"
    r"do\s+not|don't|must\s+not|never\s+(?:click|use|run|call|modify|delete|submit)|"
    r"avoid\s+(?:clicking|using|running|calling)|does\s+not\s+work|won't\s+work|"
    r"workaround|instead\s+(?:use|click|run|navigate|select))\b"
    r"|报错|异常|失败|禁止|不要|切勿|不能|不可用|绕过|踩坑|注意事项",
    re.IGNORECASE,
)
_FORBIDDEN_CUE_RE = re.compile(
    r"\b(?:do\s+not|don't|must\s+not|never|avoid|cannot|can't|broken|does\s+not\s+work|"
    r"fails\s+(?:when|if|with)|workaround|instead)\b|禁止|不要|切勿|绕过|失败",
    re.IGNORECASE,
)
_NOISE_ERROR_LINE_RE = re.compile(
    r"^(?:option\s+['\"](?:Rejected|Invalid|Failed|Error|Denied|Timeout|Cancelled)['\"]|"
    r"(?:Expanded\s+)?alert\s+list\s+with\s+0\s+alerts\.?|"
    r"Outcome:\s*(?:failure|failed)|"
    r"failure|failed)\s*$",
    re.IGNORECASE,
)

# ── Dynamic environment state patterns ────────────────────────────────

_MULTI_SPACE_RE = re.compile(r"\s+")
_SEG_SPLIT_RE = re.compile(r"[|\n]+")
_SEG_ROLE_PREFIX_RE = re.compile(
    r'^(?:\[\d+\]\s*)?(?:StaticText|alert|status|heading|text)\s*["\']?(.*?)["\']?$',
    re.IGNORECASE,
)
_TRAILING_SENTENCE_RE = re.compile(r"\.\s+.*$")
_OUTCOME_TAIL_RE = re.compile(r"\bOutcome:\s*\S+\s*$", re.IGNORECASE)
_ENV_TRANSITION_HINT_RE = re.compile(
    r"\b(?:migrated|changed|updated|switched|renamed|moved|replaced|upgraded|set|now|has)\b",
    re.IGNORECASE,
)
_ENV_ZH_TRANSITION_HINT_RE = re.compile(
    r"迁移到|改为|换成|更新为|升级到|重命名为|现为|已废弃|已禁用|已启用"
)

_ENV_TRANSITION_RE = re.compile(
    r"(?P<subject>[A-Za-z0-9_./:-]+(?:[ \t]+[A-Za-z0-9_./:-]+){0,2})[ \t]+"
    r"(?P<verb>migrated[ \t]+(?:from[ \t]+[^,;|\n\"']+?[ \t]+)?to|"
    r"changed[ \t]+(?:from[ \t]+[^,;|\n\"']+?[ \t]+)?to|"
    r"updated[ \t]+(?:from[ \t]+[^,;|\n\"']+?[ \t]+)?to|"
    r"switched[ \t]+(?:from[ \t]+[^,;|\n\"']+?[ \t]+)?to|"
    r"renamed[ \t]+(?:from[ \t]+[^,;|\n\"']+?[ \t]+)?to|"
    r"moved[ \t]+(?:from[ \t]+[^,;|\n\"']+?[ \t]+)?to|"
    r"replaced[ \t]+by|upgraded[ \t]+to|set[ \t]+to|"
    r"now[ \t]+(?:uses|runs|requires|located[ \t]+at|points[ \t]+to)|"
    r"is[ \t]+now|has[ \t]+been[ \t]+(?:deprecated|removed|disabled|enabled|renamed[ \t]+to|moved[ \t]+to))[ \t]*"
    r"(?P<object>[^;|\n\"']{0,160})",
    re.IGNORECASE,
)
_ENV_KEY_STEMS = (
    r"env|environment|version|schema|table|column|endpoint|url|port|host|"
    r"region|cluster|branch|model|provider|auth_mode|flag|role|permission|"
    r"tenant|workspace|mode|timeout|retries|queue|topic|bucket|index|timezone|tz"
)
_ENV_KV_RE = re.compile(
    r"(?:^|(?<=[\s(\[{,]))(?:"
    rf"(?P<qkey>(?:[A-Za-z0-9]+[._-])+(?:{_ENV_KEY_STEMS})(?:[._-][A-Za-z0-9]+)*|"
    rf"(?:{_ENV_KEY_STEMS})(?:[._-][A-Za-z0-9]+)+)[ \t]*(?:=|:(?!//))[ \t]*|"
    r"(?P<bkey>env|environment|version|schema|endpoint|port|host|region|cluster|"
    r"branch|provider|tenant|workspace|timeout|retries|queue|topic|bucket|timezone|tz)="
    r")(?P<val>[^\s,;\]|\"'<>]{1,120})",
    re.IGNORECASE,
)
_ENV_ZH_TRANSITION_RE = re.compile(
    r"(?P<subject>[\u4e00-\u9fffA-Za-z0-9_./-]{2,24})[ \t]*"
    r"(?P<verb>已?迁移到|已?改为|已?换成|已?更新为|已?升级到|已?重命名为|现为|已废弃|已禁用|已启用)[ \t]*"
    r"(?P<object>[^\n。；;，,|\"']{0,100})"
)

_DOM_A11Y_ATTRS = frozenset(
    {
        "multiselectable",
        "editable",
        "clickable",
        "visible",
        "expanded",
        "selected",
        "checked",
        "disabled",
        "readonly",
        "required",
        "live",
        "atomic",
        "relevant",
        "haspopup",
        "autocomplete",
        "controls",
        "describedby",
        "labelledby",
        "pressed",
        "focused",
        "multiline",
        "orientation",
        "modal",
        "busy",
        "hidden",
        "invalid",
        "errormessage",
        "keyshortcuts",
        "roledescription",
        "valuemin",
        "valuemax",
        "valuenow",
        "valuetext",
        "level",
        "posinset",
        "setsize",
        "colindex",
        "rowindex",
        "colcount",
        "rowcount",
    }
)
_NON_SLOT_SUBJECTS = frozenset(
    {
        "i",
        "we",
        "you",
        "they",
        "it",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "then",
        "if",
        "when",
        "while",
        "user",
        "assistant",
        "agent",
        "thought",
        "action",
        "obs",
        "url",
        "http",
        "https",
    }
)
_TRANSITION_NOISE_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "with",
        "and",
        "or",
        "but",
        "in",
        "on",
        "at",
        "for",
        "to",
        "of",
        "by",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "has",
        "have",
        "had",
        "already",
        "currently",
        "still",
        "also",
        "now",
        "then",
        "when",
        "if",
        "while",
        "should",
        "would",
        "could",
        "will",
        "can",
        "may",
        "might",
        "not",
        "no",
        "this",
        "that",
        "these",
        "those",
        "it",
        "they",
        "i",
        "we",
        "you",
        "there",
        "here",
        "into",
        "so",
        "as",
        "which",
    }
)
_ENV_SUBJECT_HINT_RE = re.compile(
    r"(?:^|[._/\-\s])(?:env|environment|version|schema|endpoint|url|port|host|"
    r"region|cluster|branch|model|provider|auth|flag|role|permission|tenant|"
    r"workspace|mode|timeout|retries|queue|topic|bucket|index|timezone|tz|"
    r"api|db|database|service|server|webhook|route|cache|proxy|sdk|cli|"
    r"table|column|config|setting|token|policy)(?:$|[._/\-\s])",
    re.IGNORECASE,
)
_TRANSIENT_UI_OBJ_RE = re.compile(
    r"^(?:visible|hidden|expanded|collapsed|open|closed|loading|empty|blank|"
    r"selected|checked|unchecked|ready|loaded|displayed|shown|focused|still|"
    r"set\s+to|showing|returning|filtered|correctly|properly|active\s+and)\b",
    re.IGNORECASE,
)
_BARE_UI_KV_KEYS = frozenset({"model", "table", "column", "role", "index", "url"})
_BARE_UI_KV_VALS = frozenset({"empty", "none", "null", "n/a", "true", "false", "visible", "hidden"})
_WIDGET_LABEL_RE = re.compile(
    r"^(?:button|link|searchbox|textbox|combobox|listbox|option|checkbox|radio|"
    r"gridcell|columnheader|rowheader|menuitem|tab)\s+['\"]",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class TrajectorySlice:
    """One state/step slice parsed from an agent trajectory."""

    trajectory_id: str
    environment: str
    goal: str
    outcome: str
    step_index: int
    location: str
    action: str
    thought: str
    observation: str
    raw_text: str
    screenshot: str = ""
    visual_cues: tuple[str, ...] = ()


@dataclass
class TrajectoryExtraction:
    """Tri-modal extraction output (Procedure + Error/Gotcha + Env State)."""

    functions: list[Function] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    slices: list[TrajectorySlice] = field(default_factory=list)


_STATE_DETECT_RE = re.compile(
    r"(?m)^\[(?P<tid>[^\s\]]+)\s*@\s*(?P<url>[^\]]+)\]\s*(?P<body>.*)"
)


def is_trajectory_text(text: str) -> bool:
    """Return True when *text* looks like an agent trajectory or operational trace."""
    if not text or len(text) < 24:
        return False
    if _TRAJ_HEADER_RE.search(text):
        return True
    for match in _STATE_DETECT_RE.finditer(text):
        url = match.group("url").strip()
        body = match.group("body")
        if "://" in url or url.startswith("/") or _STRUCTURED_FIELD_RE.search(body):
            return True
    marker_hits = len(_STRUCTURED_FIELD_RE.findall(text))
    return bool(
        marker_hits >= 2
        and (
            re.search(r"(?m)^(?:step|turn)\s+\d+\s*[:\-]", text, re.IGNORECASE)
            or "action=" in text.lower()
            or "obs=" in text.lower()
            or "observation:" in text.lower()
        )
    )


def _clean_a11y_line(raw_line: str) -> str:
    """Remove icon font glyphs, NBSP escapes, bid tags, and a11y attribute bloat."""
    line = raw_line
    is_ascii = line.isascii()
    if not is_ascii or "\\" in line:
        line = _PUA_GLYPH_RE.sub(" ", line)
        line = _NBSP_RE.sub(" ", line)
        is_ascii = line.isascii()
    line = line.strip()
    if line.startswith("["):
        line = _BID_PREFIX_RE.sub("", line)
    if "," in line:
        line = _A11Y_ATTR_NOISE_RE.sub("", line)
    if not is_ascii or "  " in line or "\t" in line or "\n" in line or "\r" in line:
        line = _MULTI_SPACE_RE.sub(" ", line)
    return line.strip()


def _is_a11y_chrome(cleaned: str, *, has_inner_root: bool, before_main: bool) -> bool:
    """Return True for empty structural wrappers and repetitive navigation chrome."""
    if not cleaned or _NOISE_A11Y_RE.match(cleaned) or _SHELL_CHROME_LINE_RE.match(cleaned):
        return True
    root_m = _ROOT_WEB_AREA_RE.match(cleaned)
    if root_m and has_inner_root and root_m.group("title").strip().lower() == _GENERIC_SHELL_ROOT_TITLE:
        return True
    return bool(before_main and _PRE_MAIN_SHELL_RE.match(cleaned))


def _format_a11y_display(cleaned: str) -> tuple[str, str, bool]:
    """Format one cleaned a11y line as ``(display, label, is_static_text)``."""
    root_m = _ROOT_WEB_AREA_RE.match(cleaned)
    if root_m:
        title = root_m.group("title").strip()
        return (f"Page: {title}"[:240], title, False)
    static_m = _STATIC_TEXT_RE.match(cleaned)
    if static_m:
        body = static_m.group("text").strip()
        return (body[:900], body, True)
    label_m = _FIRST_QUOTED_LABEL_RE.match(cleaned)
    label = label_m.group("label").strip() if label_m else ""
    return (cleaned[:900], label, False)


def is_trajectory_continuation_chunk(text: str) -> bool:
    """Return True when *text* is a ``\\n\\n``-split a11y/DOM/trace continuation chunk.

    Multi-paragraph trajectory captures lose their ``[trajectory ...]`` /
    ``action=`` preamble on paragraphs 2..N; recognizing a11y tree fragments
    prevents raw browser chrome chunks from polluting conversational session
    evidence recall.
    """
    if not text or len(text) < 20:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2:
        bid_hits = sum(1 for ln in lines[:24] if _A11Y_BID_LINE_RE.match(ln))
        if bid_hits >= 2:
            return True
    if len(lines) >= 3:
        role_hits = sum(1 for ln in lines[:24] if _A11Y_CONTINUATION_LINE_RE.match(ln))
        if role_hits >= 3 and (role_hits / min(len(lines), 24)) >= 0.45:
            return True
    return bool(
        " | " in text
        and len(_DISTILLED_A11Y_PIPE_RE.findall(text[:2400])) >= 2
    )


def _extract_bid_map(raw_obs: str) -> dict[str, str]:
    """Build ``{bid: compact_widget_label}`` from raw accessibility tree lines."""
    if not raw_obs or "[" not in raw_obs:
        return {}
    mapping: dict[str, str] = {}
    for raw_line in raw_obs.splitlines():
        match = _BID_DEF_RE.match(raw_line)
        if not match:
            continue
        bid = match.group("bid")
        if bid in mapping:
            continue
        rest = _clean_a11y_line(match.group("rest"))
        if not rest or _NOISE_A11Y_RE.match(rest):
            continue
        mapping[bid] = rest[:120]
    return mapping


def _lookup_bids(raw_obs: str, wanted_bids: set[str]) -> dict[str, str]:
    """Resolve only the requested *wanted_bids* from *raw_obs* without cleaning every line."""
    if not raw_obs or not wanted_bids or "[" not in raw_obs:
        return {}
    mapping: dict[str, str] = {}
    remaining = len(wanted_bids)
    for raw_line in raw_obs.splitlines():
        if "[" not in raw_line:
            continue
        match = _BID_DEF_RE.match(raw_line)
        if not match:
            continue
        bid = match.group("bid")
        if bid not in wanted_bids or bid in mapping:
            continue
        rest = _clean_a11y_line(match.group("rest"))
        if not rest or _NOISE_A11Y_RE.match(rest):
            continue
        mapping[bid] = rest[:120]
        remaining -= 1
        if remaining == 0:
            break
    return mapping


def enrich_action_with_bids(
    action: str,
    raw_obs: str,
    *,
    fallback_obs: str = "",
) -> str:
    """Resolve opaque browser bid targets like ``click('a108')`` using *raw_obs*.

    *raw_obs* should be the pre-action accessibility tree (where the action was
    issued); *fallback_obs* (e.g. post-action tree) is consulted only for BIDs
    absent from *raw_obs*.
    """
    cleaned_action = (action or "").strip()
    if not cleaned_action or "[target:" in cleaned_action or not (raw_obs or fallback_obs):
        return cleaned_action
    ordered_bids: list[str] = []
    seen_bids: set[str] = set()
    for match in _ACTION_BID_CALL_RE.finditer(cleaned_action):
        bid = match.group("bid")
        if bid not in seen_bids:
            seen_bids.add(bid)
            ordered_bids.append(bid)
    if not ordered_bids:
        return cleaned_action
    bid_map = _lookup_bids(raw_obs, seen_bids) if raw_obs else {}
    missing_bids = seen_bids - bid_map.keys()
    fallback_map = _lookup_bids(fallback_obs, missing_bids) if (missing_bids and fallback_obs) else {}
    resolved = [
        target
        for bid in ordered_bids
        if (target := bid_map.get(bid) or fallback_map.get(bid)) is not None
    ]
    if not resolved:
        return cleaned_action
    return f"{cleaned_action} [target: {'; '.join(resolved[:2])}]"


def _join_with_error_preservation(
    lines: list[str],
    max_chars: int,
    *,
    priority_tail: list[str] | None = None,
) -> str:
    """Join lines up to *max_chars*, hoisting clipped errors and active UI overlays."""
    if not lines:
        return ""
    joined = " | ".join(lines)
    if len(joined) <= max_chars:
        return joined

    head_joined = joined[:max_chars]
    hoisted: list[str] = []
    hoisted_seen: set[str] = set()
    for line in lines:
        if (
            line not in head_joined
            and line not in hoisted_seen
            and not _NOISE_ERROR_LINE_RE.match(line)
            and (_ERROR_CUE_RE.search(line) or _ENV_KV_RE.search(line))
        ):
            hoisted.append(line[:260])
            hoisted_seen.add(line)
            if len(hoisted) >= 3:
                break

    overlay_budget = max(0, max_chars // 3)
    overlay_hoisted: list[str] = []
    overlay_chars = 0
    for line in priority_tail or ():
        if line in head_joined or line in hoisted_seen:
            continue
        snippet = line[:200]
        if overlay_chars + len(snippet) + 3 > overlay_budget:
            break
        overlay_hoisted.append(snippet)
        hoisted_seen.add(line)
        overlay_chars += len(snippet) + 3

    pinned = hoisted + overlay_hoisted
    if not pinned:
        return head_joined
    prefix = " | ".join(pinned)
    if len(prefix) + 3 >= max_chars:
        return prefix[:max_chars]
    remaining = max_chars - len(prefix) - 3
    return f"{prefix} | {joined[:remaining]}"


def _should_skip_distilled_line(
    display: str,
    *,
    is_static: bool,
    prev_label: str,
    prev_display: str,
    seen: set[str],
) -> bool:
    """Skip empty/punctuation noise, immediate repeats, and repeated long/nav lines.

    Short data cells (e.g. repeated ``Low`` / ``Active`` / ``gridcell 'Low'``
    across table columns or rows) are preserved unless immediately consecutive.
    """
    if not display:
        return True
    if is_static and not _HAS_WORD_CHAR_RE.search(display):
        return True
    if display == prev_display:
        return True
    if is_static and prev_label and display.lower() == prev_label.lower():
        return True
    is_short_cell = len(display) < 24 and (is_static or bool(_SHORT_DATA_CELL_RE.match(display)))
    if not is_short_cell and display in seen:
        return True
    seen.add(display)
    return False


def _compact_table_rows(
    body_lines: list[str],
    *,
    max_chars: int,
) -> tuple[list[str], list[str]]:
    """Keep early table rows while preserving post-table controls, menus, and dialogs.

    Large data grids otherwise exhaust *max_chars* before interactive overlays
    (dropdown ``menuitem`` portals, ``dialog`` modals, trailing checkboxes/options)
    rendered at the bottom of the DOM.
    """
    overlays = [ln for ln in body_lines if _INTERACTIVE_OVERLAY_RE.match(ln)]
    if not body_lines:
        return body_lines, overlays
    last_non_table_idx = max(
        (i for i, ln in enumerate(body_lines) if not _TABLE_BODY_LINE_RE.match(ln)),
        default=-1,
    )
    table_budget = max(800, max_chars // 2)
    compacted: list[str] = []
    table_chars = 0
    for idx, line in enumerate(body_lines):
        if _TABLE_BODY_LINE_RE.match(line):
            if table_chars >= table_budget and idx < last_non_table_idx:
                continue
            table_chars += len(line) + 3
        compacted.append(line)
    return compacted, overlays


def _collect_distilled_sections(
    lines: list[str],
) -> tuple[list[str], list[str], list[str], int | None, bool]:
    """Strip chrome/duplication from raw a11y lines without truncating substantive content."""
    main_idx = next((idx for idx, ln in enumerate(lines) if _MAIN_LANDMARK_RE.match(ln)), None)
    root_count = sum(1 for ln in lines if _ROOT_WEB_AREA_RE.match(_BID_PREFIX_RE.sub("", ln)))
    has_inner_root = root_count > 1 or main_idx is not None
    pre_main_expanded = bool(
        main_idx is not None
        and any("expanded=True" in ln for ln in lines[:main_idx])
    )

    titles: list[str] = []
    pre_main: list[str] = []
    main_body: list[str] = []
    seen: set[str] = set()
    prev_label = ""
    prev_display = ""
    for idx, raw_line in enumerate(lines):
        before_main = main_idx is not None and idx < main_idx
        cleaned = _clean_a11y_line(raw_line)
        if _is_a11y_chrome(cleaned, has_inner_root=has_inner_root, before_main=before_main):
            continue
        display, label, is_static = _format_a11y_display(cleaned)
        if _should_skip_distilled_line(
            display,
            is_static=is_static,
            prev_label=prev_label,
            prev_display=prev_display,
            seen=seen,
        ):
            continue
        prev_display = display
        if label:
            prev_label = label
        if display.startswith("Page: "):
            titles.append(display)
        elif before_main:
            pre_main.append(display)
        else:
            main_body.append(display)
    return titles, pre_main, main_body, main_idx, pre_main_expanded


def distill_observation(observation: str, *, max_chars: int = 5600) -> str:
    """Keep substantive main-content text, controls, overlays, and errors; strip DOM chrome."""
    text = (observation or "").strip()
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 1:
        cleaned_single = _clean_a11y_line(text)
        return (cleaned_single or text)[:max_chars]

    titles, pre_main, main_body, main_idx, pre_main_expanded = _collect_distilled_sections(lines)
    compacted_main, overlays = _compact_table_rows(main_body, max_chars=max_chars)
    if main_idx is None:
        ordered = titles + compacted_main
    elif pre_main_expanded:
        ordered = titles + pre_main + compacted_main
    else:
        ordered = titles + compacted_main + pre_main
    result = _join_with_error_preservation(ordered, max_chars, priority_tail=overlays)
    return result if result else text[:max_chars]


def _pack_distilled_segments(
    segments: list[str],
    *,
    header: str,
    chunk_chars: int,
    max_chunks: int,
) -> list[str]:
    chunks: list[str] = []
    prefix_budget = len(header) + 18 if header else 16
    body_budget = max(64, chunk_chars - prefix_budget)
    current: list[str] = []
    current_len = 0

    for seg in segments:
        piece = seg[:body_budget]
        add_len = len(piece) + (3 if current else 0)
        if current and current_len + add_len > body_budget:
            chunks.append(" | ".join(current))
            if len(chunks) >= max_chunks:
                break
            current = [piece]
            current_len = len(piece)
        else:
            current.append(piece)
            current_len += add_len
    if current and len(chunks) < max_chunks:
        chunks.append(" | ".join(current))

    if len(chunks) <= 1:
        return chunks
    total = len(chunks)
    formatted: list[str] = []
    for idx, body in enumerate(chunks, 1):
        tag = f"[part {idx}/{total}]"
        if idx == 1:
            combined = f"{tag} {body}"
        elif header:
            combined = f"{tag} {header} | {body}"
        else:
            combined = f"{tag} {body}"
        formatted.append(combined[:chunk_chars])
    return formatted


def distill_observation_chunks(
    observation: str,
    *,
    chunk_chars: int = 5600,
    max_chunks: int = 6,
) -> list[str]:
    """Distill a full accessibility tree into lossless sequential chunks.

    For short/medium observations whose distilled form fits within
    *chunk_chars*, returns a single-element list identical to
    :func:`distill_observation`. For oversized 25KB+ ServiceNow/WebArena pages,
    preserves substantive sections across up to *max_chunks* self-contained
    chunks (repeating page title / hoisted errors on continuation chunks) so
    no form fields, table rows, modals, or tail alerts are silently dropped.
    """
    text = (observation or "").strip()
    if not text:
        return [""]
    cap = max(256, int(chunk_chars))
    limit = max(1, int(max_chunks))
    if limit == 1:
        return [distill_observation(text, max_chars=cap)]

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 1:
        cleaned_single = _clean_a11y_line(text) or text
        if len(cleaned_single) <= cap:
            return [cleaned_single]
        return [
            cleaned_single[start : start + cap]
            for start in range(0, min(len(cleaned_single), cap * limit), cap)
        ]

    titles, pre_main, main_body, main_idx, pre_main_expanded = _collect_distilled_sections(lines)
    if main_idx is None:
        ordered = titles + main_body
    elif pre_main_expanded:
        ordered = titles + pre_main + main_body
    else:
        ordered = titles + main_body + pre_main
    if not ordered:
        return [text[:cap]]

    full_joined = " | ".join(ordered)
    if len(full_joined) <= cap:
        return [full_joined]

    # Hoist critical errors/env-kv and active interactive overlays so they stay
    # visible even if an extreme DOM exceeds cap * max_chunks.
    overlays = [ln for ln in main_body if _INTERACTIVE_OVERLAY_RE.match(ln)]
    hoisted_errors = [
        ln[:240]
        for ln in ordered
        if not _NOISE_ERROR_LINE_RE.match(ln)
        and (_ERROR_CUE_RE.search(ln) or _ENV_KV_RE.search(ln))
    ][:3]
    header_parts = list(dict.fromkeys([*titles[:1], *hoisted_errors]))
    header = " | ".join(header_parts)[: min(400, cap // 4)]

    # Ensure overlays appear even if they sit beyond the chunk ceiling.
    max_total_chars = cap * limit
    if len(full_joined) > max_total_chars and overlays:
        promoted_set = set(header_parts)
        tail_overlays = [ov for ov in overlays if ov not in promoted_set][:6]
        promoted_set.update(tail_overlays)
        ordered = [
            *header_parts,
            *tail_overlays,
            *[ln for ln in ordered if ln not in promoted_set and ln[:240] not in promoted_set],
        ]
    chunks = _pack_distilled_segments(
        ordered,
        header=header,
        chunk_chars=cap,
        max_chunks=limit,
    )
    return chunks if chunks else [distill_observation(text, max_chars=cap)]


def _parse_step_fields(body: str) -> tuple[str, str, str]:
    """Split a trajectory step body into ``(action, thought, raw_obs)`` safely."""
    obs_m = _FIELD_OBS_EQ_RE.search(body) or _FIELD_OBS_RE.search(body)
    if obs_m:
        head = body[: obs_m.start()].strip()
        raw_obs = obs_m.group(1).strip()
    else:
        head = body
        raw_obs = ""

    act_m = _FIELD_ACTION_KEY_RE.search(head)
    tho_m = _FIELD_THOUGHT_KEY_RE.search(head)
    if tho_m and act_m and tho_m.start() < act_m.start():
        # Ignore prose occurrences like "Next action:" inside a thought block
        # unless the action key uses "=" or starts a new line.
        key_text = head[act_m.start() : act_m.end()]
        line_start = act_m.start() == 0 or head[act_m.start() - 1] == "\n"
        if "=" not in key_text and not line_start:
            act_m = None

    action = ""
    thought = ""
    if act_m and tho_m:
        if act_m.start() < tho_m.start():
            action = head[act_m.end() : tho_m.start()].strip()
            thought = head[tho_m.end() :].strip()
        else:
            thought = head[tho_m.end() : act_m.start()].strip()
            action = head[act_m.end() :].strip()
    elif act_m:
        action = head[act_m.end() :].strip()
    elif tho_m:
        thought = head[tho_m.end() :].strip()
    elif not obs_m:
        raw_obs = body

    return action, thought, raw_obs


def _extract_visual_annotations(text: str) -> tuple[str, tuple[str, ...]]:
    """Extract screenshot path and visual/OCR cue strings from a trajectory slice."""
    shot_match = _SCREENSHOT_FIELD_RE.search(text)
    screenshot = shot_match.group(1).strip() if shot_match else ""
    cues: list[str] = []
    for match in _VISUAL_CUE_FIELD_RE.finditer(text):
        cue = match.group(1).strip()
        if cue and cue not in cues:
            cues.append(cue[:300])
    return screenshot, tuple(cues[:4])


def _parse_single_slice(
    chunk: str,
    *,
    default_tid: str,
    default_env: str,
    default_goal: str,
    default_outcome: str,
    step_index: int,
    prev_raw_obs: str = "",
) -> tuple[TrajectorySlice, str]:
    tid = default_tid
    location = ""
    body = chunk.strip()
    state_match = _STATE_LINE_RE.match(body)
    if state_match:
        tid = state_match.group("tid").strip() or default_tid
        location = state_match.group("url").strip()
        body = state_match.group("body").strip()

    action, thought, raw_obs = _parse_step_fields(body)
    enriched_action = enrich_action_with_bids(
        action,
        prev_raw_obs or raw_obs,
        fallback_obs=raw_obs if prev_raw_obs else "",
    )
    screenshot, visual_cues = _extract_visual_annotations(body)
    return (
        TrajectorySlice(
            trajectory_id=tid or "traj",
            environment=default_env,
            goal=default_goal,
            outcome=default_outcome,
            step_index=step_index,
            location=location,
            action=enriched_action,
            thought=thought,
            observation=distill_observation(raw_obs),
            raw_text=chunk.strip(),
            screenshot=screenshot,
            visual_cues=visual_cues,
        ),
        raw_obs,
    )


def slice_trajectory_states(text: str) -> list[TrajectorySlice]:
    """Slice a single-state or multi-step trajectory into :class:`TrajectorySlice` records."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    has_state_headers = bool(_STATE_DETECT_RE.search(cleaned))
    split_re = _STATE_SPLIT_RE if has_state_headers else _STEP_SPLIT_RE
    raw_chunks = [part.strip() for part in split_re.split(cleaned) if part.strip()]

    # Only read trajectory-level Goal/Outcome from the preamble before the first
    # step/state marker so in-page text containing "Goal:" never hijacks labels.
    first_step_m = split_re.search(cleaned)
    preamble = cleaned[: first_step_m.start()].strip() if first_step_m else cleaned
    header_m = _TRAJ_HEADER_RE.search(preamble or cleaned)
    default_tid = header_m.group("tid").strip() if header_m else "traj"
    default_env = (header_m.group("env") or "").strip() if header_m else ""
    goal_m = _GOAL_RE.search(preamble) if preamble else None
    outcome_m = _OUTCOME_RE.search(preamble) if preamble else None
    default_goal = re.sub(r"\s+", " ", goal_m.group(1)).strip() if goal_m else ""
    default_outcome = outcome_m.group(1).strip() if outcome_m else ""

    slices: list[TrajectorySlice] = []
    prev_raw_obs = ""
    for chunk in raw_chunks:
        if (
            len(raw_chunks) > 1
            and _TRAJ_HEADER_RE.match(chunk)
            and not _STATE_LINE_RE.search(chunk)
            and not _STRUCTURED_FIELD_RE.search(chunk)
        ):
            continue
        parsed_slice, raw_obs = _parse_single_slice(
            chunk,
            default_tid=default_tid,
            default_env=default_env,
            default_goal=default_goal,
            default_outcome=default_outcome,
            step_index=len(slices),
            prev_raw_obs=prev_raw_obs,
        )
        slices.append(parsed_slice)
        prev_raw_obs = raw_obs
    return slices


def _source_para_ids(paragraphs: list[Paragraph], source: SourceDocument) -> list[str]:
    ids: list[str] = []
    for para in paragraphs:
        raw = (para.raw_text or "").strip()
        if raw:
            ids.append(persisted_paragraph_id(source.type, para.id, raw))
    return ids


def _compact_url(url: str, *, max_len: int = 120) -> str:
    """Strip bloated query parameters from URLs while preserving host and path."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    if "://" not in cleaned:
        return cleaned[:max_len]
    parsed = urlsplit(cleaned)
    base = f"{parsed.netloc}{parsed.path}" if parsed.netloc else parsed.path
    if not base:
        return cleaned[:max_len]
    return base[:max_len]


def _extract_page_hint(observation: str) -> str:
    """Return a concise page title or first heading hint from a distilled observation."""
    if not observation:
        return ""
    first_seg = observation.split(" | ", 1)[0].strip()
    if first_seg.startswith("Page: "):
        return first_seg[6:].strip()[:80]
    heading_m = re.match(r"^heading\s+['\"]([^'\"]+)['\"]", first_seg, re.IGNORECASE)
    if heading_m:
        return heading_m.group(1).strip()[:80]
    return ""


class TrajectoryActionDocument(SourceDocument):
    """A source for a secondary, action-centric index of an immutable trace.

    Identical single-step controls within a trajectory share one search
    result and a representative screenshot. Retain the original source
    for page-level lookup. Use ordinary SourceDocument instances for
    independent observations in a live store.
    """


def _build_procedure_function(
    slices: list[TrajectorySlice],
    source: SourceDocument,
    para_ids: list[str],
    now: str,
) -> Function | None:
    first = slices[0]
    steps: list[str] = []
    locations: list[str] = []
    is_header_only = (
        len(slices) == 1
        and not first.location
        and not first.action
        and not first.thought
        and bool(first.goal)
    )
    if is_header_only:
        steps = [f"Goal: {first.goal[:3600]}"]
    else:
        for sl in slices:
            compact_loc = _compact_url(sl.location)
            if compact_loc and compact_loc not in locations:
                locations.append(compact_loc)
            parts: list[str] = []
            if compact_loc and len(slices) > 1:
                parts.append(f"@ {compact_loc}")
            if sl.action:
                parts.append(f"action={sl.action[:200]}")
            if sl.thought:
                parts.append(f"thought={sl.thought[:600]}")
            if sl.visual_cues:
                parts.append(f"visual={'; '.join(sl.visual_cues)[:400]}")
            if sl.observation:
                parts.append(f"obs={sl.observation[:5200]}")
            if parts:
                steps.append(" ".join(parts))
            # Preserve continuation chunks for oversized inline observations (>5600 chars)
            # so directly written 25KB+ accessibility trees do not lose tail content.
            if len(sl.raw_text) > 6400:
                _act, _tho, raw_obs = _parse_step_fields(sl.raw_text)
                obs_chunks = distill_observation_chunks(raw_obs, chunk_chars=5200, max_chunks=4)
                for cont in obs_chunks[1:]:
                    prefix = f"@ {compact_loc} " if compact_loc else ""
                    steps.append(f"{prefix}obs={cont[:5200]}")

    if not steps and not first.goal:
        return None

    screenshot_refs = list(dict.fromkeys(sl.screenshot for sl in slices if sl.screenshot))[:8]
    visual_cues = list(dict.fromkeys(cue for sl in slices for cue in sl.visual_cues))[:8]
    page_hint = _extract_page_hint(first.observation)
    label_hint = (
        first.goal[:80]
        or page_hint
        or first.action[:80]
        or _compact_url(first.location, max_len=80)
        or first.trajectory_id
    )
    seed = f"proc|{first.trajectory_id}|{first.step_index}|{'|'.join(steps[:6])}"
    # Independently ingested states can all have step_index=0 and identical
    # controls. Their page and screenshot still identify distinct observations.
    # Preserve legacy IDs for text-only entries without location or images.
    action_view = isinstance(source, TrajectoryActionDocument) and len(slices) == 1
    if not action_view and any(sl.location or sl.screenshot for sl in slices):
        seed = json.dumps(
            [seed, [(sl.location, sl.screenshot) for sl in slices], steps[6:]],
            ensure_ascii=False, separators=(",", ":"),
        )
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    name = f"Procedure [{first.trajectory_id}#{digest[:6]}]: {label_hint}"[:120]
    trigger_parts = [
        p
        for p in (
            "" if is_header_only else first.goal[:300],
            f"env={first.environment}" if first.environment else "",
            f"url={locations[0]}" if locations else "",
        )
        if p
    ]
    triggers = (
        [FieldValue(desc=" | ".join(trigger_parts)[:400], source_method="trajectory_extractor")]
        if trigger_parts
        else []
    )
    actions = [FieldValue(desc=step[:5600], source_method="trajectory_extractor") for step in steps[:12]]
    benefits = (
        [FieldValue(desc=f"Outcome: {first.outcome}"[:400], source_method="trajectory_extractor")]
        if first.outcome
        else []
    )
    return Function(
        id=f"proc_{digest}",
        name=name,
        name_normalized=normalize_name(name),
        domain="procedure",
        trigger=triggers,
        action=actions,
        benefit=benefits,
        source_type=source.source_type,
        source_paragraphs=list(para_ids),
        content_hash=digest,
        namespace={
            "trajectory_kind": "procedure",
            "trajectory_id": first.trajectory_id,
            **({"environment": first.environment} if first.environment else {}),
            **({"screenshot_refs": "; ".join(screenshot_refs)} if screenshot_refs else {}),
            **({"visual_cues": " | ".join(visual_cues)} if visual_cues else {}),
        },
        created_at=now,
        updated_at=now,
    )


def _extract_error_snippet(sl: TrajectorySlice) -> str | None:
    """Find the most informative error/gotcha sentence(s) inside a trajectory slice."""
    if not sl.location and not sl.action and not sl.thought and sl.goal:
        # Goal-only trajectory headers are procedures/instructions, not runtime errors.
        return None
    segments: list[str] = []
    for candidate in (sl.thought, sl.observation, sl.action):
        if not candidate:
            continue
        for piece in _SEG_SPLIT_RE.split(candidate):
            stripped = _OUTCOME_TAIL_RE.sub("", piece).strip()
            if not stripped or _NOISE_ERROR_LINE_RE.match(stripped):
                continue
            if _ERROR_CUE_RE.search(stripped):
                segments.append(stripped[:360])
    if not segments:
        return None
    unique = list(dict.fromkeys(segments))
    return " ; ".join(unique[:4])[:900]


def _make_gotcha_function(
    *,
    sl: TrajectorySlice,
    snippet: str,
    recovery: str,
    cue_kind: str,
    source: SourceDocument,
    para_ids: list[str],
    now: str,
    seen_hashes: set[str],
) -> Function | None:
    seed = f"gotcha|{sl.trajectory_id}|{sl.location}|{sl.action}|{snippet}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    if digest in seen_hashes:
        return None
    seen_hashes.add(digest)
    name = f"{cue_kind} [{sl.trajectory_id}#{digest[:6]}]: {snippet[:64]}"[:120]
    trigger_desc = " | ".join(
        p
        for p in (
            f"url={_compact_url(sl.location)}" if sl.location else "",
            f"action={sl.action[:160]}" if sl.action else "",
            f"goal={sl.goal[:160]}" if sl.goal else "",
        )
        if p
    )
    action_desc = f"{cue_kind}: {snippet}{recovery}"[:1000]
    return Function(
        id=f"gotcha_{digest}",
        name=name,
        name_normalized=normalize_name(name),
        domain="error-gotcha",
        trigger=(
            [FieldValue(desc=trigger_desc[:500], source_method="trajectory_extractor")]
            if trigger_desc
            else []
        ),
        action=[FieldValue(desc=action_desc, source_method="trajectory_extractor")],
        source_type=source.source_type,
        source_paragraphs=list(para_ids),
        content_hash=digest,
        namespace={
            "trajectory_kind": "error_gotcha",
            "trajectory_id": sl.trajectory_id,
            "error_signature": snippet[:160],
            **({"environment": sl.environment} if sl.environment else {}),
            **({"screenshot_refs": sl.screenshot} if sl.screenshot else {}),
        },
        created_at=now,
        updated_at=now,
    )


def _synthesize_backtrack_gotchas(
    slices: list[TrajectorySlice],
    source: SourceDocument,
    para_ids: list[str],
    now: str,
    seen_hashes: set[str],
) -> list[Function]:
    synthesized: list[Function] = []
    if len(slices) == 1:
        sl = slices[0]
        if sl.action and _RETRY_THOUGHT_RE.search(sl.thought or ""):
            node = _make_gotcha_function(
                sl=sl,
                snippet=sl.thought[:240],
                recovery=f" Recovery/Workaround: {sl.action[:240]}",
                cue_kind="Runbook / Workaround",
                source=source,
                para_ids=para_ids,
                now=now,
                seen_hashes=seen_hashes,
            )
            if node is not None:
                synthesized.append(node)
        return synthesized

    for idx, sl in enumerate(slices[:-1]):
        is_backtrack = bool(
            _RETRY_BACKTRACK_ACTION_RE.search(sl.action or "")
            or _RETRY_THOUGHT_RE.search(sl.thought or "")
        )
        if not is_backtrack:
            continue
        nxt = slices[idx + 1]
        if not nxt.action or nxt.action == sl.action:
            continue
        pitfall = (
            sl.thought[:240]
            if sl.thought
            else f"Backtracked via {sl.action[:120]}"
        )
        recovery = f" Recovery/Workaround: {nxt.action[:240]}"
        if nxt.location:
            recovery += f" (@ {_compact_url(nxt.location)})"
        node = _make_gotcha_function(
            sl=sl,
            snippet=pitfall,
            recovery=recovery,
            cue_kind="Runbook / Workaround",
            source=source,
            para_ids=para_ids,
            now=now,
            seen_hashes=seen_hashes,
        )
        if node is not None:
            synthesized.append(node)
    return synthesized


def _synthesize_runbook_gotchas(
    slices: list[TrajectorySlice],
    source: SourceDocument,
    para_ids: list[str],
    now: str,
    seen_hashes: set[str],
) -> list[Function]:
    """AgentRunbook-style failure autopsy, infeasibility, & backtrack-recovery synthesis."""
    synthesized = _synthesize_backtrack_gotchas(slices, source, para_ids, now, seen_hashes)

    # 2. Explicit report_infeasible actions capture environment-level blockers.
    for sl in slices:
        if not _INFEASIBLE_ACTION_RE.search(sl.action or ""):
            continue
        snippet = " ; ".join(
            p
            for p in (
                f"Infeasible action={sl.action[:240]}",
                f"context={sl.thought[:240]}" if sl.thought else "",
            )
            if p
        )[:700]
        node = _make_gotcha_function(
            sl=sl,
            snippet=snippet,
            recovery="",
            cue_kind="Failure Autopsy / Gotcha",
            source=source,
            para_ids=para_ids,
            now=now,
            seen_hashes=seen_hashes,
        )
        if node is not None:
            synthesized.append(node)

    # 3. Terminal failure autopsy for trajectories whose outcome is failure/crash/timeout.
    last = slices[-1]
    if _FAILURE_OUTCOME_RE.search(last.outcome or "") and (last.action or last.location):
        prev_thought = (
            last.thought
            or (slices[-2].thought if len(slices) >= 2 else "")
        )
        autopsy_parts = [
            f"Trajectory ended with outcome={last.outcome.strip()}",
            f"terminal action={last.action[:200]}" if last.action else "",
            f"context={prev_thought[:240]}" if prev_thought else "",
        ]
        snippet = " ; ".join(p for p in autopsy_parts if p)[:700]
        node = _make_gotcha_function(
            sl=last,
            snippet=snippet,
            recovery="",
            cue_kind="Failure Autopsy / Gotcha",
            source=source,
            para_ids=para_ids,
            now=now,
            seen_hashes=seen_hashes,
        )
        if node is not None:
            synthesized.append(node)
    return synthesized


def _build_gotcha_functions(
    slices: list[TrajectorySlice],
    source: SourceDocument,
    para_ids: list[str],
    now: str,
) -> list[Function]:
    gotchas: list[Function] = []
    seen_hashes: set[str] = set()
    for idx, sl in enumerate(slices):
        snippet = _extract_error_snippet(sl)
        if not snippet:
            continue
        recovery = ""
        if idx + 1 < len(slices):
            nxt = slices[idx + 1]
            if nxt.action and not _extract_error_snippet(nxt):
                recovery = f" Recovery/Next step: {nxt.action[:240]}"
                if nxt.location:
                    recovery += f" (@ {_compact_url(nxt.location)})"
        cue_kind = "DO NOT / Gotcha" if _FORBIDDEN_CUE_RE.search(snippet) else "Error / Pitfall"
        node = _make_gotcha_function(
            sl=sl,
            snippet=snippet,
            recovery=recovery,
            cue_kind=cue_kind,
            source=source,
            para_ids=para_ids,
            now=now,
            seen_hashes=seen_hashes,
        )
        if node is not None:
            gotchas.append(node)
    gotchas.extend(
        _synthesize_runbook_gotchas(slices, source, para_ids, now, seen_hashes)
    )
    return gotchas[:8]


def _canonical_env_slot(subject: str, environment: str) -> str:
    clean_subj = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", subject.strip().lower()).strip("_")
    clean_env = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", environment.strip().lower()).strip("_")
    return f"{clean_env}:{clean_subj}" if clean_env else clean_subj


def _is_dom_or_query_key(key: str) -> bool:
    low = key.strip().lower()
    return (
        not low
        or low in _DOM_A11Y_ATTRS
        or low in _NON_SLOT_SUBJECTS
        or low.startswith(("aria-", "aria_", "sysparm_", "sys_"))
    )


def _is_valid_transition_subject(subject: str, *, verb: str, obj: str) -> bool:
    """Filter out natural-language prose fragments and transient UI state descriptions."""
    cleaned = subject.strip(" \t\r\n,:;\"'()[]{}")
    if not cleaned or _is_dom_or_query_key(cleaned):
        return False
    words = cleaned.lower().split()
    if not words or len(words) > 3:
        return False
    if any(word in _TRANSITION_NOISE_WORDS or word in _DOM_A11Y_ATTRS for word in words):
        return False
    has_tech_sep = any(ch in cleaned for ch in ("_", ".", "/", "-"))
    if not has_tech_sep and not _ENV_SUBJECT_HINT_RE.search(cleaned):
        return False
    return not (verb in {"set to", "is now"} and _TRANSIENT_UI_OBJ_RE.match(obj.strip()))


def _make_env_fact(
    *,
    subject: str,
    predicate: str,
    obj: str,
    sl: TrajectorySlice,
    source: SourceDocument,
    para_ids: list[str],
    now: str,
) -> Fact | None:
    clean_subj = subject.strip(" \t\r\n,:;\"'()[]{}")
    clean_obj = obj.strip(" \t\r\n,:;\"'()[]{}")
    if len(clean_subj) < 2 or _is_dom_or_query_key(clean_subj):
        return None
    if not clean_obj and predicate not in {
        "deprecated",
        "removed",
        "disabled",
        "enabled",
        "已废弃",
        "已禁用",
        "已启用",
    }:
        return None
    slot = _canonical_env_slot(clean_subj, sl.environment)
    if not slot:
        return None
    seed = f"env|{slot}|{predicate}|{clean_obj}|{sl.trajectory_id}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return Fact(
        id=f"envfact_{digest}",
        name=f"EnvState {slot}"[:100],
        domain="env-state",
        subject=clean_subj[:120],
        predicate=predicate.strip().lower()[:60],
        object_=(clean_obj or predicate.strip())[:300],
        source_type=source.source_type,
        source_paragraphs=list(para_ids),
        content_hash=digest,
        namespace={
            "trajectory_kind": "env_state",
            "env_slot": slot,
            "trajectory_id": sl.trajectory_id,
            **({"environment": sl.environment} if sl.environment else {}),
        },
        valid_from=now,
        created_at=now,
        updated_at=now,
    )


def _extract_env_facts_from_segment(
    segment: str,
    sl: TrajectorySlice,
    source: SourceDocument,
    para_ids: list[str],
    now: str,
) -> list[Fact]:
    found: list[Fact] = []
    cleaned_seg = _SEG_ROLE_PREFIX_RE.sub(r"\1", segment).strip()
    if _ENV_TRANSITION_HINT_RE.search(cleaned_seg):
        for match in _ENV_TRANSITION_RE.finditer(cleaned_seg):
            verb = _MULTI_SPACE_RE.sub(" ", match.group("verb")).strip().lower()
            obj = _TRAILING_SENTENCE_RE.sub("", match.group("object")).rstrip("., ")
            subj = match.group("subject")
            if not _is_valid_transition_subject(subj, verb=verb, obj=obj):
                continue
            pred = (
                "state"
                if any(k in verb for k in ("to", "by", "now", "uses", "runs", "requires"))
                else verb
            )
            fact = _make_env_fact(
                subject=subj,
                predicate=pred,
                obj=obj,
                sl=sl,
                source=source,
                para_ids=para_ids,
                now=now,
            )
            if fact is not None:
                found.append(fact)

    if not cleaned_seg.isascii() and _ENV_ZH_TRANSITION_HINT_RE.search(cleaned_seg):
        for match in _ENV_ZH_TRANSITION_RE.finditer(cleaned_seg):
            verb = match.group("verb").strip()
            pred = "state" if match.group("object").strip() else verb
            fact = _make_env_fact(
                subject=match.group("subject"),
                predicate=pred,
                obj=match.group("object"),
                sl=sl,
                source=source,
                para_ids=para_ids,
                now=now,
            )
            if fact is not None:
                found.append(fact)

    if ("=" in cleaned_seg or ":" in cleaned_seg) and not _WIDGET_LABEL_RE.match(segment):
        for match in _ENV_KV_RE.finditer(cleaned_seg):
            raw_key = match.group("qkey") or match.group("bkey") or ""
            key = raw_key.strip()
            val = match.group("val").strip().rstrip(".,")
            low_key = key.lower()
            if _is_dom_or_query_key(low_key):
                continue
            if low_key in {"env", "environment"} and val == sl.environment:
                continue
            if low_key in _BARE_UI_KV_KEYS and val.lower() in _BARE_UI_KV_VALS:
                continue
            fact = _make_env_fact(
                subject=key,
                predicate="state",
                obj=val,
                sl=sl,
                source=source,
                para_ids=para_ids,
                now=now,
            )
            if fact is not None:
                found.append(fact)
    return found


def _extract_env_facts_from_slice(
    sl: TrajectorySlice,
    source: SourceDocument,
    para_ids: list[str],
    now: str,
) -> list[Fact]:
    facts: list[Fact] = []
    seen_slots: set[tuple[str, str]] = set()
    raw_fields = [p for p in (sl.thought, sl.observation, sl.outcome, sl.action) if p]
    segments = [
        seg.strip()
        for field_text in raw_fields
        for seg in _SEG_SPLIT_RE.split(field_text)
        if seg.strip()
    ]
    for segment in segments:
        for fact in _extract_env_facts_from_segment(segment, sl, source, para_ids, now):
            dedup_key = (fact.namespace.get("env_slot", ""), fact.object_.lower())
            if dedup_key in seen_slots:
                continue
            seen_slots.add(dedup_key)
            facts.append(fact)
    return facts


def _vision_cues_from_payload(vision: dict[str, Any] | None) -> tuple[str, ...]:
    if not isinstance(vision, dict):
        return ()
    cues: list[str] = []
    if vision.get("page_type"):
        cues.append(f"page_type={vision['page_type']}")
    if vision.get("layout"):
        cues.append(f"layout={vision['layout']}")
    for comp in vision.get("components") or ():
        if not isinstance(comp, dict):
            continue
        label = str(comp.get("label") or comp.get("function") or "").strip()
        ctype = str(comp.get("type") or "").strip()
        data = comp.get("data")
        if label:
            entry = f"{ctype}:{label}" if ctype else label
            if data:
                entry = f"{entry} ({data})"
            cues.append(entry[:160])
    return tuple(dict.fromkeys(cues))[:8]


def _enrich_slices_with_visual_cues(
    slices: list[TrajectorySlice],
    *,
    vision: dict[str, Any] | None = None,
    image_extractor: Any | None = None,
    screenshot_root: str | None = None,
) -> list[TrajectorySlice]:
    """Attach caller vision cues and natively indexed local screenshot cues to trajectory slices."""
    from memplex.processing.multimodal import extract_screenshot_visual_cues

    extra_visual = _vision_cues_from_payload(vision)
    enriched: list[TrajectorySlice] = []
    for idx, sl in enumerate(slices):
        native_cues: tuple[str, ...] = ()
        if sl.screenshot:
            native_cues = extract_screenshot_visual_cues(
                sl.screenshot,
                image_extractor=image_extractor,
                screenshot_root=screenshot_root,
                location=sl.location,
            )
        caller_cues = extra_visual if idx == 0 else ()
        if not native_cues and not caller_cues:
            enriched.append(sl)
            continue
        merged_cues = tuple(dict.fromkeys((*sl.visual_cues, *caller_cues, *native_cues)))[:8]
        enriched.append(
            TrajectorySlice(
                trajectory_id=sl.trajectory_id,
                environment=sl.environment,
                goal=sl.goal,
                outcome=sl.outcome,
                step_index=sl.step_index,
                location=sl.location,
                action=sl.action,
                thought=sl.thought,
                observation=sl.observation,
                raw_text=sl.raw_text,
                screenshot=sl.screenshot,
                visual_cues=merged_cues,
            )
        )
    return enriched


def extract_trajectory_memories(
    text: str,
    source: SourceDocument,
    paragraphs: list[Paragraph] | None = None,
    *,
    vision: dict[str, Any] | None = None,
    image_extractor: Any | None = None,
    screenshot_root: str | None = None,
) -> TrajectoryExtraction:
    """Extract Procedure, Error/Gotcha, and Env State nodes from an agent trajectory."""
    slices = slice_trajectory_states(text)
    if not slices:
        return TrajectoryExtraction()

    slices = _enrich_slices_with_visual_cues(
        slices,
        vision=vision,
        image_extractor=image_extractor,
        screenshot_root=screenshot_root,
    )

    now = datetime.now(UTC).isoformat()
    para_ids = _source_para_ids(paragraphs or [], source)
    functions: list[Function] = []
    facts: list[Fact] = []

    proc = _build_procedure_function(slices, source, para_ids, now)
    if proc is not None:
        functions.append(proc)
    functions.extend(_build_gotcha_functions(slices, source, para_ids, now))

    seen_fact_ids: set[str] = set()
    latest_by_slot: dict[str, Fact] = {}
    for sl in slices:
        for fact in _extract_env_facts_from_slice(sl, source, para_ids, now):
            if fact.id not in seen_fact_ids:
                seen_fact_ids.add(fact.id)
                slot = fact.namespace.get("env_slot")
                if isinstance(slot, str) and slot:
                    prev = latest_by_slot.get(slot)
                    if prev is not None and prev.object_.lower() != fact.object_.lower():
                        prev.invalid_at = now
                        prev.namespace["superseded_by"] = fact.id
                    latest_by_slot[slot] = fact
                facts.append(fact)

    return TrajectoryExtraction(
        functions=functions,
        facts=facts[:16],
        slices=slices,
    )
