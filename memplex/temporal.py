"""Bi-temporal fact validity (Zep/Graphiti-style supersede semantics).

Business time vs system time:
- ``valid_from`` / ``invalid_at`` on :class:`~memplex.models.Fact` describe
  the interval a fact was TRUE in the world (business time).
- ``created_at`` / ``updated_at`` (inherited) record when the system learned
  it (system time). Keeping both axes means a query can ask both "what did we
  believe on date X" and "what was true on date X".

Semantics:
- A stored fact with ``invalid_at is None`` is currently valid.
- When a new fact arrives with the same (subject, predicate) and a different
  object, the stored one is **superseded, not deleted**: ``invalid_at`` is
  stamped with the new fact's ``valid_from``. Supersession is blocked across
  tenant boundaries — the caller passes the facts its store scope returned.
- ``as_of`` filtering selects facts valid at an arbitrary point in time,
  which is what makes "agent 改口" (changed its mind) history auditable.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import UTC, datetime, timezone
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from memplex.models import Fact


class _StateSlotSpec(NamedTuple):
    slot: str
    primary_terms: frozenset[str]
    secondary_terms: frozenset[str]
    query_terms: frozenset[str]
    require_first_person: bool = False


_FIRST_PERSON_TOKENS: frozenset[str] = frozenset({"i", "my", "me", "mine", "we", "our", "ours", "im", "ive", "m"})
_RESIDENCE_PHRASE_RE = re.compile(r"\b(?:i|we)\s+(?:live|lived|am\s+living|are\s+living)\s+in\b", re.IGNORECASE)
_EMPLOYER_PHRASE_RE = re.compile(r"\b(?:i|we)\s+(?:work|worked|am\s+working|are\s+working)\s+(?:at|for)\b", re.IGNORECASE)
_FITNESS_PHRASE_RE = re.compile(r"\b(?:i|we)\s+(?:train|trained|work\s+out)\s+at\b", re.IGNORECASE)
_VEHICLE_PHRASE_RE = re.compile(r"\b(?:i|we)\s+(?:drive|drove|am\s+driving)\s+(?:a|an|my|our)\b", re.IGNORECASE)

# General, domain-agnostic single-valued personal state slots.
# Never contains benchmark brand names or entity literals; primary terms carry
# weight 2.0 and broader contextual terms carry weight 1.0 to resolve polysemy
# (e.g. "eat vegetarian at home" -> personal:diet rather than personal:residence)
# while avoiding false positives on technical/engineering prose (e.g. "server is
# running", "chart shows latency", "RLS policy", "database migration").
_STATE_SLOT_SPECS: tuple[_StateSlotSpec, ...] = (
    _StateSlotSpec(
        "personal:residence",
        frozenset({"relocate", "relocated", "relocating", "residence", "apartment", "flat", "lease", "renting"}),
        frozenset({"live", "living", "lives", "lived", "move", "moved", "moving", "house", "home", "city", "town", "rent", "boxes"}),
        frozenset({"live", "living", "residence", "address", "city", "apartment", "flat"}),
    ),
    _StateSlotSpec(
        "personal:employer",
        frozenset({"employer", "onboarding", "hired"}),
        frozenset({"work", "working", "worked", "works", "company", "firm", "corp", "startup", "job", "role", "position", "joined"}),
        frozenset({"company", "employer", "work", "job"}),
    ),
    _StateSlotSpec(
        "personal:manager",
        frozenset({"manager", "boss", "supervisor", "reorg"}),
        frozenset({"reporting", "reports", "lead", "director"}),
        frozenset({"manager", "boss", "supervisor"}),
    ),
    _StateSlotSpec(
        "personal:phone",
        frozenset({"smartphone", "handset"}),
        frozenset({"phone", "mobile", "cell", "device", "primary", "daily"}),
        frozenset({"phone", "smartphone", "mobile", "handset"}),
    ),
    _StateSlotSpec(
        "personal:language",
        frozenset({"fluent", "japanese", "portuguese", "spanish", "french", "german", "mandarin", "korean", "italian"}),
        frozenset({"language", "languages", "lessons", "learning", "learn", "learned", "study", "studying", "studied", "class", "classes", "course", "speak", "speaking", "chinese"}),
        frozenset({"language", "languages", "learning"}),
    ),
    _StateSlotSpec(
        "personal:home_office",
        frozenset({"attic", "workstation"}),
        frozenset({"office", "home", "studio", "desk", "workspace", "room", "wired", "basement", "spare"}),
        frozenset({"office", "desk", "workspace", "workstation"}),
    ),
    _StateSlotSpec(
        "personal:fitness",
        frozenset({"gym", "fitness", "workout", "workouts", "pilates", "yoga", "crossfit"}),
        frozenset({"train", "training", "trained", "session", "exercise", "club", "membership", "weights"}),
        frozenset({"gym", "fitness", "workout"}),
    ),
    _StateSlotSpec(
        "personal:vehicle",
        frozenset({"automobile", "dealership", "sedan", "suv", "hatchback"}),
        frozenset({"car", "vehicle", "dealer", "wagon", "drive", "driving", "drove", "auto"}),
        frozenset({"car", "vehicle", "drive"}),
    ),
    _StateSlotSpec(
        "personal:project",
        frozenset(),
        frozenset({"project", "main", "focus", "quarter", "initiative", "sprint", "roadmap", "rollout", "migration"}),
        frozenset({"project", "initiative"}),
        require_first_person=True,
    ),
    _StateSlotSpec(
        "personal:banking",
        frozenset({"banking", "checking", "brokerage"}),
        frozenset({"bank", "savings", "account", "accounts", "credit", "moved"}),
        frozenset({"bank", "banking"}),
    ),
    _StateSlotSpec(
        "personal:coffee_machine",
        frozenset({"espresso", "brewer", "grinder"}),
        frozenset({"coffee", "machine", "appliance", "latte", "kettle"}),
        frozenset({"espresso", "machine", "brewer"}),
    ),
    _StateSlotSpec(
        "personal:coffee_beans",
        frozenset({"roastery", "roaster"}),
        frozenset({"coffee", "roast", "beans", "shipping", "subscription", "ordering"}),
        frozenset({"beans", "roastery", "roaster"}),
    ),
    _StateSlotSpec(
        "personal:volunteer",
        frozenset({"volunteer", "volunteering", "volunteered", "charity", "shelter", "coaching", "mentoring"}),
        frozenset({"coach", "mentor", "community", "youth", "saturdays"}),
        frozenset({"volunteer", "volunteering", "charity"}),
    ),
    _StateSlotSpec(
        "personal:commute",
        frozenset({"commute", "commuting", "commuted", "subway", "bicycle", "cycling", "ferry"}),
        frozenset({"metro", "bike", "transit", "station", "bus", "rail", "line", "transport"}),
        frozenset({"commute", "commuting", "transit"}),
    ),
    _StateSlotSpec(
        "personal:editor",
        frozenset({"neovim", "nvim", "emacs", "vscode", "sublime"}),
        frozenset({"editor", "editors", "ide", "vim", "code", "coding"}),
        frozenset({"editor", "editors", "ide"}),
    ),
    _StateSlotSpec(
        "personal:notes",
        frozenset({"vaults", "pkm"}),
        frozenset({"notes", "note", "vault", "knowledge", "workspace", "wiki", "markdown", "keep"}),
        frozenset({"notes", "note", "vault", "pkm"}),
        require_first_person=True,
    ),
    _StateSlotSpec(
        "personal:os",
        frozenset({"linux", "distro", "macos"}),
        frozenset({"os", "laptop", "runs", "desktop", "distribution", "windows", "reformatted"}),
        frozenset({"linux", "distro", "distribution", "os"}),
    ),
    _StateSlotSpec(
        "personal:insurance",
        frozenset({"insurance", "insurer", "insured"}),
        frozenset({"health", "coverage", "policy", "plan", "provider", "portal"}),
        frozenset({"insurance", "insurer", "coverage"}),
    ),
    _StateSlotSpec(
        "personal:diet",
        frozenset({"diet", "vegetarian", "vegan", "pescatarian", "nutrition", "nutritionist"}),
        frozenset({"eat", "eating", "ate", "food", "meal", "meals", "fish", "meat"}),
        frozenset({"diet", "nutrition", "vegetarian", "vegan"}),
    ),
    _StateSlotSpec(
        "personal:music",
        frozenset({"band", "bands", "concert", "concerts", "album"}),
        frozenset({"music", "shows", "artist", "song", "follow", "booked", "lately", "live"}),
        frozenset({"band", "bands", "music", "artist"}),
    ),
    _StateSlotSpec(
        "personal:podcast",
        frozenset({"podcast", "podcasts", "binged"}),
        frozenset({"episode", "episodes", "listen", "listening", "staple", "daily"}),
        frozenset({"podcast", "podcasts"}),
    ),
    _StateSlotSpec(
        "personal:haircut",
        frozenset({"haircut", "salon", "barber", "stylist"}),
        frozenset({"hair", "cut", "trim"}),
        frozenset({"hair", "haircut", "salon", "barber"}),
    ),
    _StateSlotSpec(
        "personal:timezone",
        frozenset({"timezone", "tz", "utc", "gmt"}),
        frozenset({"european", "pacific", "eastern", "central", "shifted", "schedule", "hours", "time"}),
        frozenset({"timezone", "tz"}),
    ),
    _StateSlotSpec(
        "personal:running_goal",
        frozenset({"marathon", "10k", "5k", "jogging"}),
        frozenset({"running", "runner", "mileage", "run", "ran", "race", "races", "half", "goal", "training"}),
        frozenset({"running", "marathon", "10k", "5k", "race"}),
    ),
    _StateSlotSpec(
        "personal:dentist",
        frozenset({"dentist", "dental"}),
        frozenset({"dr", "doctor", "clinic", "practice", "registered", "checkup"}),
        frozenset({"dentist", "dental"}),
    ),
)
_SLOT_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_SLOT_CAMEL_1_RE = re.compile(r"([a-z0-9])([A-Z])")
_SLOT_CAMEL_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")


def _slot_tokens(text: str) -> set[str]:
    expanded = _SLOT_CAMEL_2_RE.sub(r"\1 \2", _SLOT_CAMEL_1_RE.sub(r"\1 \2", text))
    return {tok.lower() for tok in _SLOT_TOKEN_RE.findall(expanded) if tok}


_CODE_LANGUAGE = re.compile(
    r"\b(?:i|we)\s+(?:write|code|program|develop)(?:\s+in)?\s+"
    r"(?:python|java(?:script)?|typescript|rust|go(?:lang)?|ruby|php|kotlin|swift|scala|dart|"
    r"c\+\+|c#|elixir|haskell|lua|sql)(?!\w)|\b(?:my|our) programming languages?\b"
    r"|(?:我|我们)(?:使用|用).{1,28}(?:编程|写代码|开发)", re.IGNORECASE,
)


# Share narrowly scoped transition phrases between slot assignment and
# read-time selection. A keyword can suggest a slot without proving a change.
_SPEAKER = r"(?:i|we)(?:['’]ve|\s+have)?\s+"
_ZH_MOVE = r"^我们?(?:已经?|刚刚?|现在|目前|最近){0,2}(?:从[^，。！？\n]{1,24})?(?:搬[到进至去]|迁居)"
PERSONAL_UPDATES: dict[str, re.Pattern[str]] = {
    "personal:residence": re.compile(
        rf"^{_SPEAKER}(?:just |recently |finally )?(?:relocated (?:to|into)|"
        r"moved (?:to|into) (?:a |an |the |my |our )?(?:new )?(?:apartment|flat|home|house)|"
        r"(?:(?:now|currently) live|(?:am|are) (?:now|currently) living) in)\b"
        r"|\b(?:our|my) new (?:apartment|flat|home|house) in\b.{0,80}\b(?:unpacked|settled)\b"
        r"|\b(?:unpacked|moving boxes|settled)\b.{0,80}\b(?:our|my) new (?:apartment|flat|home|house)\b"
        rf"|{_ZH_MOVE}|^我们?(?:现在|目前)住在", re.IGNORECASE,
    ),
    "personal:employer": re.compile(
        rf"^{_SPEAKER}(?:(?:switched employers and )?(?:now|currently) work (?:for|at)|"
        r"started (?:my |our )?new job at|(?:just )?joined .{1,80} as (?:an? )?(?:full[- ]time )?employee)\b"
        r"|^my (?:new|current) employer is\b|^(?:my )?first (?:day|week) at\b.{1,100}\bonboarding\b"
        r"|^我(?:已经?|刚刚?|现在|目前){0,2}(?:入职|跳槽到|就职于)|^我的?新雇主是", re.IGNORECASE,
    ),
    "personal:manager": re.compile(
        rf"^{_SPEAKER}(?:now report|started reporting) to (?!an? |the )"
        r"|^reporting to .{1,80}\bnow\b|^my new (?:manager|boss|supervisor) is\b"
        r"|^我(?:现在|已经?|目前|改为){0,2}(?:汇报给|向[^，。\n]{1,20}汇报|的?新(?:主管|上司|直属领导)是)",
        re.IGNORECASE,
    ),
    "personal:editor": re.compile(
        rf"^{_SPEAKER}(?:(?:switched|changed|migrated) (?:my )?(?:main |primary )?(?:editor|ide) to\b"
        r"|now use .{1,40} as my (?:primary|main) (?:editor|ide)\b)"
        r"|^my (?:main|primary) (?:editor|ide) is now\b"
        r"|^我(?:已经?|现在|刚刚?)?(?:把|将|的)?(?:主力|常用|主要)?编辑器"
        r"(?:(?:已经?|现在)?(?:换成|改用|切换到|改成)|(?:现在|目前)是)"
        r"|^我(?:现在|刚刚?|已经?)?改用.{1,36}(?:当|作为)编辑器",
        re.IGNORECASE,
    ),
}

# Recording an observation today says little about when or where it applies.
# Use this same veto before hiding an older hit or asking a model to retire it.
_LIMITED_SCOPE = re.compile(
    r"\b(?:ago|back then|at the time|(?:in|during) (?:19|20)\d{2}|while|"
    r"for (?:a|an|one|two|three|four|a few|several|\d+) (?:hours?|days?|weeks?|months?|short|brief)|"
    r"short[- ]term|side job|part[- ]time|volunteer|on weekends?|for .{1,30} only|"
    r"trial|demo|fictional|dream|(?:test|example|sample) data|mock|simulation)\b"
    r"|(?:年|个月|周|天|小时)前|当时|那时|(?:19|20)\d{2}年|住过|只(?:待|住|用)|回来[了过]|"
    r"尚未|未曾|还没|并未|没有|没(?:把|将)|仅限|虚构|短期|后来|之后|并非|只是|"
    r"假设|假如|是假的|不属实|不对|传闻|谣言|梦里|梦见|兼职|临时|暂时|演示|试用|试试|测试数据|样例",
    re.IGNORECASE,
)
_NON_RESIDENTIAL_MOVE = re.compile(
    r"\b(?:relocated|moved) (?:to|into) .{0,64}\b(?:branch|office|repository|workspace|server|platform)\b"
    r"|(?:搬[到至进去]|迁居).{0,32}(?:办公室|仓库|分支|工作区|服务器|平台)", re.IGNORECASE,
)
_NAME_WORD = r"[\w'’+#&-]+(?:\.[\w'’+#&-]+)*"
_SIMPLE_NAME = re.compile(rf"{_NAME_WORD}(?:[ \t]+{_NAME_WORD}){{0,5}}")
_CLAUSE = re.compile(
    r"\b(?:and|but|or|on|in|as|for|from|when|while|during|through|unless|until|then|if|because|"
    r"after|before|except|since|according|under|where|which|who|with|without|instead)\b"
    r"|时|后|那年|只|为了|但是|却|又|的话|曾|半年|那会|然后|不过|之前|因为|说法|原来",
    re.IGNORECASE,
)
_ORG_CHANGE = re.compile(
    r"\s+(?:after|following) (?:our|my|the|a) (?:reorg(?:ani[sz]ation)?|restructuring|merger|promotion)$",
    re.IGNORECASE,
)


def _qualified_target(text: str) -> bool:
    """Detect a secondary clause after an otherwise explicit change.

    Accept short values such as a city, manager name or tool. Additional
    prose requires interpretation, so keep both sources available.
    """
    match = next((m for p in PERSONAL_UPDATES.values() if (m := p.match(text))), None)
    if match is None or not re.match(r"(?:i\b|we\b|my\b|我)", text, re.IGNORECASE):
        return False
    value = text[match.end():].strip().rstrip(".。")
    if not value:
        return not match[0].lower().endswith(("employee", "editor", "ide", "汇报", "编辑器"))
    value = re.sub(r"^in\s+", "", value, flags=re.IGNORECASE)
    if match.re is PERSONAL_UPDATES["personal:manager"]:
        value = _ORG_CHANGE.sub("", value)
    if _CLAUSE.search(value) or not _SIMPLE_NAME.fullmatch(value):
        return True
    if text.startswith("我"):
        value = value.removeprefix("了")
        return len(value) > 12 or bool(re.search(r"是|不|还|过|用来|用于|就|待了|离开|已经|来到", value))
    return False


def has_limited_scope(text: str) -> bool:
    """Return true for reports tied to another time, role or illustrative setting."""
    return bool(_LIMITED_SCOPE.search(text) or _NON_RESIDENTIAL_MOVE.search(text) or _qualified_target(text))


def _phrase_slot_boosts(text: str) -> dict[str, int]:
    boosts = {slot: 1 for slot, rule in PERSONAL_UPDATES.items() if rule.search(text)}
    if _RESIDENCE_PHRASE_RE.search(text):
        boosts["personal:residence"] = 1
    if _EMPLOYER_PHRASE_RE.search(text):
        boosts["personal:employer"] = 1
    if _FITNESS_PHRASE_RE.search(text):
        boosts["personal:fitness"] = 1
    if _VEHICLE_PHRASE_RE.search(text):
        boosts["personal:vehicle"] = 1
    if re.search(r"\boperating systems?\b", text, re.IGNORECASE):
        boosts["personal:os"] = 1
    return boosts


_PERSONAL_ZH = {
    "personal:residence": re.compile(rf"居住|住在|住哪|住的城市|搬家|新公寓|新住址|{_ZH_MOVE}"),
    "personal:employer": re.compile(r"雇主|任职|入职|在哪家?公司|换工作|跳槽|就职"),
    "personal:manager": re.compile(r"上司|直属领导|主管|汇报给|向[^，。\n]{1,20}汇报"),
    "personal:editor": re.compile(r"编辑器|开发环境"),
    "personal:phone": re.compile(r"主力机|手机"),
    "personal:timezone": re.compile(r"时区"),
    "personal:os": re.compile(r"操作系统|发行版"),
    "personal:commute": re.compile(r"通勤"),
}


def _personal_zh_slots(text: str) -> tuple[str, ...]:
    if "我" not in text:
        return ()
    return tuple(slot for slot, pattern in _PERSONAL_ZH.items() if pattern.search(text))


def extract_canonical_state_slot(
    text: str,
    *,
    subject: str = "",
    predicate: str = "",
    aspect: str = "",
) -> str | None:
    """Normalize a declarative/state-update statement to a canonical state slot key."""
    combined = " ".join(p for p in (text, subject, aspect) if p).strip()
    if not combined or len(combined) > 600:
        return None
    if _CODE_LANGUAGE.search(combined):
        return "personal:programming_language"
    chinese = _personal_zh_slots(combined)
    if chinese:
        return chinese[0] if len(chinese) == 1 else None
    tokens = _slot_tokens(combined)
    if not tokens:
        return None
    has_first_person = bool(tokens & _FIRST_PERSON_TOKENS)
    phrase_boosts = _phrase_slot_boosts(combined)
    scored: list[tuple[float, int, str]] = []
    for spec in _STATE_SLOT_SPECS:
        if spec.require_first_person and not has_first_person:
            continue
        prim = len(tokens & spec.primary_terms) + phrase_boosts.get(spec.slot, 0)
        sec = len(tokens & spec.secondary_terms)
        # Require either a primary concept hit or >=2 corroborating secondary hits.
        if prim == 0 and sec < 2:
            continue
        score = prim * 2.0 + sec * 1.0
        scored.append((score, prim, spec.slot))
    if not scored:
        if aspect and aspect.strip().lower() not in {"general", "other", "misc", "default"}:
            return f"pref:{aspect.strip().lower()}"
        if subject and predicate and not is_generic_fact_slot(subject, predicate):
            return f"fact:{subject.strip().lower()}:{predicate.strip().lower()}"
        return None
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    best_score, best_prim, best_slot = scored[0]
    if len(scored) >= 2 and scored[1][0] == best_score and scored[1][1] == best_prim:
        return None
    return best_slot


def query_state_slots(query: str) -> tuple[str, ...]:
    """Return canonical state slot(s) targeted by a short state lookup question."""
    cleaned = (query or "").strip()
    if not cleaned or len(cleaned) > 220:
        return ()
    if re.search(r"\b(?:programming|coding) languages?\b|编程语言", cleaned, re.IGNORECASE):
        return ("personal:programming_language",)
    if re.search(r"\boperating systems?\b", cleaned, re.IGNORECASE):
        return ("personal:os",)
    if re.search(r"\blanguages? (?:do|did) (?:i|we) use\b", cleaned, re.IGNORECASE):
        return ("personal:language", "personal:programming_language")
    chinese = _personal_zh_slots(cleaned)
    if chinese:
        return chinese
    tokens = _slot_tokens(cleaned)
    if not tokens:
        return ()
    # Phrase disambiguation for multi-word slots before token scoring.
    low = cleaned.lower()
    if "coffee machine" in low or "espresso machine" in low:
        return ("personal:coffee_machine",)
    if "coffee beans" in low:
        return ("personal:coffee_beans",)
    if "home office" in low:
        return ("personal:home_office",)
    if "hair cut" in low or "haircut" in low:
        return ("personal:haircut",)
    if "running goal" in low:
        return ("personal:running_goal",)
    if "time zone" in low or "timezone" in low:
        return ("personal:timezone",)
    matched: list[tuple[int, str]] = []
    for spec in _STATE_SLOT_SPECS:
        hits = len(tokens & spec.query_terms)
        if hits > 0:
            matched.append((hits, spec.slot))
    if not matched:
        return ()
    matched.sort(key=lambda item: (-item[0], item[1]))
    top_hits = matched[0][0]
    return tuple(slot for hits, slot in matched if hits == top_hits)[:2]

_SPEAKER_PREFIX_RE = re.compile(
    r"^(?:[\s*#>`\-]+|(?:user|assistant|system|human|ai)\s*:\s*)+",
    re.IGNORECASE,
)
_DISCOURSE_PREFIX_RE = re.compile(
    r"^(?:sure|yes|no|well|ok|okay|actually|also|remember|note|please|keep\s+in\s+mind\s+that|"
    r"based\s+on\s+[^,]{1,40})[\s,:\-]*",
    re.IGNORECASE,
)
_NON_REFERENTIAL_SUBJECTS: frozenset[str] = frozenset(
    {
        "here", "there", "this", "that", "these", "those", "it", "they",
        "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
        "one", "some", "many", "all", "both", "each", "another", "other", "others",
        "something", "anything", "everything", "nothing", "someone", "anyone",
        "everyone", "below", "above", "following", "the following",
        "这", "那", "这里", "那里", "这些", "那些", "什么", "哪些", "谁",
        "怎么", "如何", "以下", "如下",
    }
)
_DEICTIC_TAIL_WORDS: frozenset[str] = frozenset(
    {"here", "there", "this", "that", "these", "those", "what", "which", "who"}
)


def is_generic_fact_slot(subject: str, predicate: str) -> bool:
    """Return True when *(subject, predicate)* is too generic for auto-supersession.

    Prose paragraphs extracted via copula splitting frequently produce deictic,
    interrogative, or discourse-marker subjects (e.g. ``"here"``/``"are"``,
    ``"these"``/``"are"``, ``"User: What"``/``"is"``, ``"Assistant: It"``/``"is"``)
    or the generic fallback predicate ``"states"``. Treating such slots as
    single-valued contradictions silently invalidates unrelated history.
    """
    pred = (predicate or "").strip().lower()
    if pred == "states":
        return True
    cleaned = _SPEAKER_PREFIX_RE.sub("", (subject or "").strip()).strip()
    for _ in range(2):
        next_cleaned = _DISCOURSE_PREFIX_RE.sub("", cleaned).strip()
        if next_cleaned == cleaned:
            break
        cleaned = next_cleaned
    cleaned = cleaned.strip(" \t\n\r*#>`\"'.,:;!?()[]{}").lower()
    if not cleaned or cleaned in _NON_REFERENTIAL_SUBJECTS:
        return True
    words = cleaned.split()
    return bool(len(words) <= 4 and words[-1] in _DEICTIC_TAIL_WORDS)


def now_iso() -> str:
    """UTC now in the canonical ISO form used across memplex timestamps."""
    return datetime.now(UTC).isoformat()


def _key(fact: Fact) -> tuple[str, str]:
    """Stable contradiction key: same subject+predicate (or scoped env_slot) ⇒ same claim slot."""
    pred = (getattr(fact, "predicate", "") or "").strip().lower()
    namespace = getattr(fact, "namespace", None)
    if isinstance(namespace, dict):
        env_slot = namespace.get("env_slot")
        if isinstance(env_slot, str) and env_slot.strip():
            return (f"env_slot:{env_slot.strip().lower()}", pred)
    return (
        (getattr(fact, "subject", "") or "").strip().lower(),
        pred,
    )


def is_valid_at(fact: Fact, as_of: datetime | None = None) -> bool:
    """Whether *fact*'s business-time interval covers *as_of* (default now).

    Invalid dates on the fields are treated as absent rather than raising:
    a malformed stamp must never hide a fact from a security-relevant read.
    """
    when = as_of or datetime.now(UTC)
    # Date-only queries and naive timestamps follow the same UTC convention
    # as the stored interval endpoints, independent of the host timezone.
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)

    def parse(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed

    start = parse(getattr(fact, "valid_from", None))
    end = parse(getattr(fact, "invalid_at", None))
    shelf = parse(getattr(fact, "valid_until", None))  # pre-existing expiry field
    if start is not None and when < start:
        return False
    if end is not None and when >= end:
        return False
    return not (shelf is not None and when >= shelf)


def supersede_contradicted(
    new_fact: Fact, existing: Iterable[Fact], *, now: str | None = None
) -> list[Fact]:
    """Return the stored facts *new_fact* supersedes, stamped ``invalid_at``.

    Mutation contract: only facts sharing the (subject, predicate) slot that
    are still valid AND carry a different id are superseded; the caller
    persists the returned facts (upsert by id). ``valid_until`` expiry is a
    separate concern — a fact past its own shelf life is not "contradicted".
    """
    stamp = now or now_iso()
    slot = _key(new_fact)
    if is_generic_fact_slot(slot[0], slot[1]):
        return []
    new_id = getattr(new_fact, "id", None)
    new_obj = (getattr(new_fact, "object_", "") or "").strip().lower()
    superseded: list[Fact] = []
    for fact in existing:
        if getattr(fact, "id", None) == new_id:
            continue
        if _key(fact) != slot:
            continue
        if getattr(fact, "invalid_at", None) is not None:
            continue  # already superseded
        if not is_valid_at(fact):
            continue  # expired by its own valid_until
        if (getattr(fact, "object_", "") or "").strip().lower() == new_obj:
            continue  # identical-value re-observation is corroboration, not contradiction
        fact.invalid_at = stamp
        if slot[0].startswith("env_slot:") and isinstance(new_id, str) and new_id:
            ns = getattr(fact, "namespace", None)
            if isinstance(ns, dict):
                ns["superseded_by"] = new_id
        superseded.append(fact)
    return superseded


def facts_valid_at(facts: Iterable[Fact], as_of: datetime | None = None) -> list[Fact]:
    """Filter an iterable of facts down to those valid at *as_of*."""
    return [fact for fact in facts if is_valid_at(fact, as_of)]
