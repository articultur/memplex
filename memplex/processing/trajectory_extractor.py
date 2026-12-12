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
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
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
    line = _PUA_GLYPH_RE.sub(" ", raw_line)
    line = _NBSP_RE.sub(" ", line).strip()
    line = _BID_PREFIX_RE.sub("", line)
    line = _A11Y_ATTR_NOISE_RE.sub("", line)
    return re.sub(r"\s+", " ", line).strip()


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


def _join_with_error_preservation(lines: list[str], max_chars: int) -> str:
    """Join lines in reading order up to *max_chars*, hoisting clipped genuine errors."""
    if not lines:
        return ""
    joined = " | ".join(lines)
    if len(joined) <= max_chars:
        return joined

    head_joined = joined[:max_chars]
    hoisted: list[str] = []
    for line in lines:
        if (
            line not in head_joined
            and not _NOISE_ERROR_LINE_RE.match(line)
            and (_ERROR_CUE_RE.search(line) or _ENV_KV_RE.search(line))
        ):
            hoisted.append(line[:260])
            if len(hoisted) >= 3:
                break
    if not hoisted:
        return head_joined
    prefix = " | ".join(hoisted)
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


def distill_observation(observation: str, *, max_chars: int = 5600) -> str:
    """Keep substantive main-content text, controls, and errors; strip DOM/nav chrome."""
    text = (observation or "").strip()
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 1:
        cleaned_single = _clean_a11y_line(text)
        return (cleaned_single or text)[:max_chars]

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

    if main_idx is None:
        ordered = titles + main_body
    elif pre_main_expanded:
        ordered = titles + pre_main + main_body
    else:
        ordered = titles + main_body + pre_main
    result = _join_with_error_preservation(ordered, max_chars)
    return result if result else text[:max_chars]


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


def _parse_single_slice(
    chunk: str,
    *,
    default_tid: str,
    default_env: str,
    default_goal: str,
    default_outcome: str,
    step_index: int,
) -> TrajectorySlice:
    tid = default_tid
    location = ""
    body = chunk.strip()
    state_match = _STATE_LINE_RE.match(body)
    if state_match:
        tid = state_match.group("tid").strip() or default_tid
        location = state_match.group("url").strip()
        body = state_match.group("body").strip()

    action, thought, raw_obs = _parse_step_fields(body)
    return TrajectorySlice(
        trajectory_id=tid or "traj",
        environment=default_env,
        goal=default_goal,
        outcome=default_outcome,
        step_index=step_index,
        location=location,
        action=action,
        thought=thought,
        observation=distill_observation(raw_obs),
        raw_text=chunk.strip(),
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
    for chunk in raw_chunks:
        if (
            len(raw_chunks) > 1
            and _TRAJ_HEADER_RE.match(chunk)
            and not _STATE_LINE_RE.search(chunk)
            and not _STRUCTURED_FIELD_RE.search(chunk)
        ):
            continue
        slices.append(
            _parse_single_slice(
                chunk,
                default_tid=default_tid,
                default_env=default_env,
                default_goal=default_goal,
                default_outcome=default_outcome,
                step_index=len(slices),
            )
        )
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
            if sl.observation:
                parts.append(f"obs={sl.observation[:5200]}")
            if parts:
                steps.append(" ".join(parts))

    if not steps and not first.goal:
        return None

    page_hint = _extract_page_hint(first.observation)
    label_hint = (
        first.goal[:80]
        or page_hint
        or first.action[:80]
        or _compact_url(first.location, max_len=80)
        or first.trajectory_id
    )
    seed = f"proc|{first.trajectory_id}|{first.step_index}|{'|'.join(steps[:6])}"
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
    actions = [FieldValue(desc=step[:5600], source_method="trajectory_extractor") for step in steps[:8]]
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
        for piece in re.split(r"[|\n]+", candidate):
            stripped = re.sub(r"\bOutcome:\s*\S+\s*$", "", piece, flags=re.IGNORECASE).strip()
            if not stripped or _NOISE_ERROR_LINE_RE.match(stripped):
                continue
            if _ERROR_CUE_RE.search(stripped):
                segments.append(stripped[:360])
    if not segments:
        return None
    unique = list(dict.fromkeys(segments))
    return " ; ".join(unique[:4])[:900]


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
        seed = f"gotcha|{sl.trajectory_id}|{sl.location}|{sl.action}|{snippet}"
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        cue_kind = "DO NOT / Gotcha" if _FORBIDDEN_CUE_RE.search(snippet) else "Error / Pitfall"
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
        gotchas.append(
            Function(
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
                },
                created_at=now,
                updated_at=now,
            )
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
        for seg in re.split(r"[|\n]+", field_text)
        if seg.strip()
    ]

    def _add(fact: Fact | None) -> None:
        if fact is None:
            return
        dedup_key = (fact.namespace.get("env_slot", ""), fact.object_.lower())
        if dedup_key in seen_slots:
            return
        seen_slots.add(dedup_key)
        facts.append(fact)

    for segment in segments:
        cleaned_seg = re.sub(
            r'^(?:\[\d+\]\s*)?(?:StaticText|alert|status|heading|text)\s*["\']?(.*?)["\']?$',
            r"\1",
            segment,
            flags=re.IGNORECASE,
        ).strip()
        for match in _ENV_TRANSITION_RE.finditer(cleaned_seg):
            verb = re.sub(r"\s+", " ", match.group("verb")).strip().lower()
            obj = re.sub(r"\.\s+.*$", "", match.group("object")).rstrip("., ")
            subj = match.group("subject")
            if not _is_valid_transition_subject(subj, verb=verb, obj=obj):
                continue
            pred = (
                "state"
                if any(k in verb for k in ("to", "by", "now", "uses", "runs", "requires"))
                else verb
            )
            _add(
                _make_env_fact(
                    subject=subj,
                    predicate=pred,
                    obj=obj,
                    sl=sl,
                    source=source,
                    para_ids=para_ids,
                    now=now,
                )
            )

        for match in _ENV_ZH_TRANSITION_RE.finditer(cleaned_seg):
            verb = match.group("verb").strip()
            pred = "state" if match.group("object").strip() else verb
            _add(
                _make_env_fact(
                    subject=match.group("subject"),
                    predicate=pred,
                    obj=match.group("object"),
                    sl=sl,
                    source=source,
                    para_ids=para_ids,
                    now=now,
                )
            )

        if _WIDGET_LABEL_RE.match(segment):
            continue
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
            _add(
                _make_env_fact(
                    subject=key,
                    predicate="state",
                    obj=val,
                    sl=sl,
                    source=source,
                    para_ids=para_ids,
                    now=now,
                )
            )
    return facts


def extract_trajectory_memories(
    text: str,
    source: SourceDocument,
    paragraphs: list[Paragraph] | None = None,
) -> TrajectoryExtraction:
    """Extract Procedure, Error/Gotcha, and Env State nodes from an agent trajectory."""
    slices = slice_trajectory_states(text)
    if not slices:
        return TrajectoryExtraction()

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
