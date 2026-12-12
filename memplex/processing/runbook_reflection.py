"""AgentRunbook-style offline cross-trajectory reflection & experience synthesis (Gap 2).

Single-trajectory regex extraction captures immediate local errors, but enterprise
benchmarks (LongMemEval-V2 ``errors-gotchas`` & ``dynamic-environment``) require
**cross-trajectory synthesis**:

1. **Failure-vs-Success Playbook Synthesis (``errors-gotchas``)**:
   Groups trajectories sharing an environment and workflow/route family, pairs
   failed/infeasible/error trajectories against succeeded trajectories (or
   recurring error patterns across runs), and synthesizes durable
   ``domain="error-gotcha"`` runbook playbooks (pitfall + verified recovery
   workaround). Runs with an LLM reflector when available and includes a
   high-signal deterministic cross-trajectory action-diff fallback offline.
2. **Dynamic-Environment State Reconciliation (``dynamic-environment``)**:
   Groups ``domain="env-state"`` Facts across trajectories by canonical
   ``env_slot``, chronologically orders observed values, supersedes stale
   earlier state facts (``invalid_at`` + ``premise_superseded`` +
   ``superseded_by``), and synthesizes a concise ``Env Transition Runbook``
   summarizing the current authoritative state and observed transitions.

All synthesized artifacts carry deterministic content-addressed IDs so repeated
``SleepTimeAgent`` passes stay strictly idempotent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import unquote, urlsplit

from memplex.models import Fact, FieldValue, Function, GraphData
from memplex.premise_resolution import is_premise_superseded
from memplex.processing.function_builder import normalize_name

logger = logging.getLogger(__name__)

_NEGATED_ERROR_RE = re.compile(
    r"\b(?:no|zero|without|resolved|fixed|cleared)\s+(?:any\s+)?(?:errors?|failures?|crashes?|timeouts?)\b",
    re.IGNORECASE,
)
_FAILURE_RE = re.compile(
    r"\b(?:fail(?:ed|ure)?|error|crash(?:ed)?|timeout|timed\s+out|abort(?:ed)?|"
    r"infeasible|denied|forbidden|403|404|500|502|503|incomplete|unsuccessful)\b",
    re.IGNORECASE,
)
_SUCCESS_RE = re.compile(
    r"\b(?:success(?:ful|fully)?|succeeded|done|completed|passed|resolved|ok)\b",
    re.IGNORECASE,
)
_ACTION_EXTRACT_RE = re.compile(
    r"(?:^|\s)action=(?!(?:thought|obs|visual)=)(\S[^\n]*?)"
    r"(?=\s+(?:thought|obs|visual)=|\s*\|\s*action=|\n|$)",
    re.IGNORECASE,
)
_STRUCTURED_STEP_RE = re.compile(
    r"(?:^|\s)(?:action|thought|obs|visual)=",
    re.IGNORECASE,
)
_URL_EXTRACT_RE = re.compile(r"\burl=([^\s|]{2,500})", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]{3,}", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_NODE_PREFIX_RE = re.compile(
    r"^(?:Procedure|DO\s+NOT\s*/\s*Gotcha|Error\s*/\s*Pitfall|"
    r"Failure\s+Autopsy\s*/\s*Gotcha|Runbook\s*/\s*Workaround|"
    r"Runbook|Gotcha)\s*(?:\[[^\]]{1,80}\]\s*:?|:)\s*",
    re.IGNORECASE,
)
_NODE_KIND_COLON_RE = re.compile(r"^Goal\s*:\s*", re.IGNORECASE)
_BRACKET_TID_HASH_RE = re.compile(r"\[[^\s\]]+#[0-9a-f]{4,16}\]\s*:?", re.IGNORECASE)
_TRAJ_TAG_RE = re.compile(r"\[trajectory\s+[^\]]+\]", re.IGNORECASE)
_TRIGGER_META_RE = re.compile(r"\b(?:env|outcome)=[^\s|]+", re.IGNORECASE)
_TRIGGER_KV_PREFIX_RE = re.compile(
    r"^(?:env|url|action|outcome|workflow|screenshot)=", re.IGNORECASE
)
_SAAS_INSTANCE_APEX_DOMAINS = frozenset(
    {
        "service-now.com",
        "servicenow.com",
        "servicenowservices.com",
        "atlassian.net",
        "zendesk.com",
        "salesforce.com",
        "force.com",
        "myshopify.com",
        "okta.com",
        "workday.com",
    }
)
_NUMBERED_SUBDOMAIN_RE = re.compile(r"^([a-z]{2,}[a-z0-9_-]*?)[-_]?\d+$")
_SCHEMELESS_ENCODED_SPLIT_RE = re.compile(r"(?:%253f|%3f|\?|#)", re.IGNORECASE)
_PATH_INLINE_ID_PARAM_RE = re.compile(
    r"(?:^|[/;&])(?:sys_id|sysparm_[a-z0-9_]+|record_id|task_id)=[^/;&?]*",
    re.IGNORECASE,
)
_PATH_DYNAMIC_SEG_RE = re.compile(
    r"/(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|"
    r"[0-9a-f]{16,}|"
    r"(?=[0-9a-f-]*\d)[0-9a-f-]{6,}|"
    r"\d+)(?=/|$)",
    re.IGNORECASE,
)
_TRAILING_PCT_RE = re.compile(r"%[0-9a-f]{0,2}$", re.IGNORECASE)
_MULTI_SLASH_RE = re.compile(r"/{2,}")
_STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "page",
        "step",
        "goal",
        "env",
        "url",
        "outcome",
        "procedure",
        "action",
        "thought",
        "obs",
    }
)

_RUNBOOK_LLM_PROMPT = (
    "You are synthesizing an operational AgentRunbook from multiple agent trajectories "
    "in the same software environment.\n"
    "Compare the FAILED / ERROR attempts against the SUCCEEDED attempts (or recurring "
    "error signatures) and emit concise, actionable runbook playbooks.\n\n"
    "Environment: {env}\nWorkflow group: {group}\n\n"
    "FAILED / ERROR TRAJECTORIES:\n{failed_block}\n\n"
    "SUCCEEDED TRAJECTORIES:\n{succeeded_block}\n\n"
    "Return ONLY a JSON array of 1 to 3 objects with keys: "
    "title, trigger, pitfall, workaround, confidence.\n"
    "Return [] if no reliable cross-trajectory gotcha or workaround is present.\nJSON:"
)

_ENV_REFLECTION_PROMPT = (
    "You are summarizing dynamic environment state drift observed across multiple agent runs.\n"
    "Slot: {slot}\nChronological observations (oldest -> newest):\n{timeline}\n\n"
    "Return ONE concise sentence stating the CURRENT authoritative value and what changed."
)


@dataclass
class ReflectionReport:
    """Structured summary of one cross-trajectory AgentRunbook reflection pass."""

    enabled: bool = True
    trajectories_scanned: int = 0
    groups_analyzed: int = 0
    runbooks_created: int = 0
    env_reconciliations: int = 0
    env_superseded: int = 0
    llm_used: bool = False
    created_ids: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "trajectories_scanned": self.trajectories_scanned,
            "groups_analyzed": self.groups_analyzed,
            "runbooks_created": self.runbooks_created,
            "env_reconciliations": self.env_reconciliations,
            "env_superseded": self.env_superseded,
            "llm_used": self.llm_used,
            "created_ids": list(self.created_ids),
            "note": self.note,
        }


def _identity_scope_key(node: Any) -> tuple[str, str, str, str, str]:
    """Return strict multi-tenant / workspace / owner / visibility isolation tuple."""
    return (
        str(getattr(node, "tenant_id", "") or "").strip(),
        str(getattr(node, "workspace_id", "") or "").strip(),
        str(getattr(node, "owner_subject_id", "") or "").strip(),
        str(getattr(node, "owner", "") or "").strip(),
        str(getattr(node, "visibility", "") or "").strip().lower(),
    )


def _classify_trajectory_outcome(
    outcome: str, errors: list[str], actions: list[str]
) -> tuple[bool, bool]:
    cleaned_outcome = _NEGATED_ERROR_RE.sub("", outcome or "")
    has_failure_outcome = bool(_FAILURE_RE.search(cleaned_outcome))
    has_success_outcome = (not has_failure_outcome) and bool(_SUCCESS_RE.search(cleaned_outcome))
    is_failed = has_failure_outcome or (bool(errors) and not has_success_outcome)
    is_succeeded = (not is_failed) and (has_success_outcome or (bool(actions) and not errors))
    return is_failed, is_succeeded


@dataclass(slots=True)
class _TrajectoryBundle:
    scope: tuple[str, str, str, str, str]
    trajectory_id: str
    environment: str
    route_key: str
    goal: str
    outcome: str
    is_failed: bool
    is_succeeded: bool
    actions: list[str]
    errors: list[str]
    source_paragraphs: list[str]
    template_node: Function


def _normalize_route_host(netloc: str) -> str:
    """Normalize SaaS instance subdomains & numeric replica suffixes while preserving services."""
    cleaned = (netloc or "").strip().lower()
    if not cleaned:
        return ""
    if "@" in cleaned:
        cleaned = cleaned.rsplit("@", 1)[1]
    host = cleaned
    port = ""
    if ":" in cleaned and not cleaned.endswith("]"):
        host_part, _, port_part = cleaned.rpartition(":")
        if port_part.isdigit():
            host = host_part
            port = f":{port_part}"
    if host.startswith("[") and host.endswith("]"):
        return f"{host}{port}"
    labels = [part for part in host.split(".") if part]
    if len(labels) >= 3 and labels[0] == "www":
        labels = labels[1:]
    if len(labels) >= 3:
        apex = ".".join(labels[-2:])
        if apex in _SAAS_INSTANCE_APEX_DOMAINS:
            labels = labels[-2:]
        else:
            num_m = _NUMBERED_SUBDOMAIN_RE.match(labels[0])
            if num_m:
                labels[0] = num_m.group(1)
    norm_host = ".".join(labels) if labels else host
    return f"{norm_host}{port}"


def _unquote_twice(value: str) -> str:
    decoded = value
    for _ in range(2):
        next_decoded = unquote(decoded)
        if next_decoded == decoded:
            break
        decoded = next_decoded
    return _TRAILING_PCT_RE.sub("", decoded)


def _normalize_route_url(raw_url: str) -> str:
    """Safely parse URLs, decode embedded path params, normalize hosts, and strip record IDs."""
    cleaned = _TRAILING_PCT_RE.sub("", (raw_url or "").strip().rstrip(".,;)"))
    if not cleaned:
        return ""
    has_scheme = "://" in cleaned
    is_abs_path = cleaned.startswith("/")
    if not has_scheme and not is_abs_path:
        first_slash = cleaned.find("/")
        split_m = _SCHEMELESS_ENCODED_SPLIT_RE.search(cleaned)
        if split_m and (first_slash < 0 or split_m.start() < first_slash):
            cleaned = cleaned[: split_m.start()]
        if not cleaned:
            return ""
    try:
        parsed = urlsplit(cleaned if (has_scheme or is_abs_path) else f"https://{cleaned}")
    except ValueError:
        return ""
    norm_host = _normalize_route_host(parsed.netloc)
    raw_path = _unquote_twice(parsed.path or "").strip().lower()
    raw_path = raw_path.split("?", 1)[0]
    path = _PATH_INLINE_ID_PARAM_RE.sub("", raw_path)
    path = _MULTI_SLASH_RE.sub("/", path)
    path = _PATH_DYNAMIC_SEG_RE.sub("/:id", path)
    path = path.rstrip("/")
    if not path and not norm_host:
        path = "/"
    norm_url = f"{norm_host}{path}" if norm_host else path
    return norm_url[:120]


def _clean_route_text(text: str, trajectory_id: str = "") -> str:
    """Strip trajectory scaffolding (``Procedure [tid#hash]:``, ``DO NOT / Gotcha [...]``, tid)."""
    cleaned = _TRAJ_TAG_RE.sub(" ", text or "").strip()
    for _ in range(2):
        next_cleaned = _NODE_PREFIX_RE.sub("", cleaned).strip()
        next_cleaned = _NODE_KIND_COLON_RE.sub("", next_cleaned).strip()
        if next_cleaned == cleaned:
            break
        cleaned = next_cleaned
    cleaned = _BRACKET_TID_HASH_RE.sub(" ", cleaned)
    cleaned = _TRIGGER_META_RE.sub(" ", cleaned)
    tid = (trajectory_id or "").strip()
    if tid:
        cleaned = re.sub(
            rf"(?<![a-z0-9]){re.escape(tid)}(?![a-z0-9])",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
    return " ".join(cleaned.split())


def _extract_route_key(func: Function) -> str:
    trigger_text = " ".join(fv.desc for fv in (func.trigger or ()) if fv.desc)
    url_m = _URL_EXTRACT_RE.search(trigger_text)
    if url_m:
        norm_url = _normalize_route_url(url_m.group(1))
        if norm_url:
            return norm_url
    ns = func.namespace if isinstance(func.namespace, dict) else {}
    tid = str(ns.get("trajectory_id") or "").strip()
    cleaned_name = _clean_route_text(func.name or "", trajectory_id=tid)
    cleaned_trigger = _clean_route_text(trigger_text, trajectory_id=tid)
    tokens = [
        tok.lower()
        for tok in _WORD_RE.findall(f"{cleaned_name} {cleaned_trigger}")
        if tok.lower() not in _STOP_WORDS
    ]
    return "_".join(tokens[:4]) if tokens else "general"


def _is_header_procedure_node(fn: Function) -> bool:
    """Return True for a trajectory-header procedure Function carrying ``Goal: ...`` without URL."""
    ns = fn.namespace if isinstance(fn.namespace, dict) else {}
    if fn.domain == "error-gotcha" or ns.get("trajectory_kind") == "error_gotcha":
        return False
    trigger_text = " ".join(fv.desc for fv in (fn.trigger or ()) if fv.desc)
    if _URL_EXTRACT_RE.search(trigger_text):
        return False
    return any(fv.desc and fv.desc.lstrip().lower().startswith("goal:") for fv in (fn.action or ()))


def _node_order_key(fn: Function) -> tuple[int, int, str, str]:
    """Deterministic ordering: header node -> procedure steps -> error-gotchas."""
    ns = fn.namespace if isinstance(fn.namespace, dict) else {}
    is_gotcha = fn.domain == "error-gotcha" or ns.get("trajectory_kind") == "error_gotcha"
    is_header = _is_header_procedure_node(fn)
    return (
        0 if is_header else (2 if is_gotcha else 1),
        0 if fn.created_at else 1,
        str(fn.created_at or ""),
        str(fn.id or ""),
    )


def _extract_goal_from_node(fn: Function) -> str:
    for fv in fn.action or ():
        desc = (fv.desc or "").strip()
        if desc.lower().startswith("goal:"):
            goal_body = " ".join(desc[5:].split())
            if goal_body:
                return goal_body[:200]
    for fv in fn.trigger or ():
        if not fv.desc:
            continue
        for raw_seg in fv.desc.split("|"):
            seg = raw_seg.strip()
            if not seg:
                continue
            if seg.lower().startswith("goal="):
                val = seg[5:].strip()
                if val:
                    return val[:200]
            elif not _TRIGGER_KV_PREFIX_RE.match(seg):
                return seg[:200]
    return ""


def _extract_error_entries(fn: Function) -> list[str]:
    """Extract concise, non-duplicated error descriptions from an error-gotcha Function."""
    ns = fn.namespace if isinstance(fn.namespace, dict) else {}
    entries: list[str] = []
    for fv in fn.action or ():
        raw = (fv.desc or "").strip()
        if not raw:
            continue
        cleaned = _NODE_PREFIX_RE.sub("", raw).strip() or raw
        entries.append(cleaned[:260])
    sig = str(ns.get("error_signature") or "").strip()
    if sig:
        sig_low = sig.lower()
        if not any(sig_low in e.lower() or e.lower() in sig_low for e in entries):
            entries.append(sig[:240])
    return entries


def _dedupe_errors(errors: list[str], *, limit: int) -> list[str]:
    """Deduplicate error snippets while collapsing truncated prefixes into richer entries."""
    deduped: list[str] = []
    for raw in errors:
        cleaned = " ".join((raw or "").split())
        if not cleaned:
            continue
        low = cleaned.lower()
        replaced = False
        skip = False
        for idx, existing in enumerate(deduped):
            ex_low = existing.lower()
            if low == ex_low or low in ex_low:
                skip = True
                break
            if ex_low in low:
                deduped[idx] = cleaned
                replaced = True
                break
        if not skip and not replaced:
            deduped.append(cleaned)
    return deduped[:limit]


def _extract_step_actions(desc: str) -> list[str]:
    """Extract genuine UI/tool actions from a procedure step, skipping thought/obs-only text."""
    text = (desc or "").strip()
    if not text or text.lower().startswith("goal:"):
        return []
    found_acts = _ACTION_EXTRACT_RE.findall(text)
    if found_acts:
        return [a.strip()[:160] for a in found_acts if a.strip()]
    if _STRUCTURED_STEP_RE.search(text):
        return []
    return [text[:160]]


def _extract_outcome_desc(fn: Function) -> str:
    found = ""
    for fv in fn.benefit or ():
        if fv.desc and "outcome:" in fv.desc.lower():
            found = fv.desc.strip()
    return found


def _build_trajectory_bundle(
    scope: tuple[str, str, str, str, str],
    tid: str,
    nodes: list[Function],
) -> _TrajectoryBundle:
    ordered_nodes = sorted(nodes, key=_node_order_key)
    env = ""
    goal = ""
    header_outcome = ""
    step_outcome = ""
    gotcha_outcome = ""
    route_key = _extract_route_key(ordered_nodes[0])
    actions: list[str] = []
    errors: list[str] = []
    para_ids: list[str] = []
    template: Function | None = None
    for fn in ordered_nodes:
        ns = fn.namespace if isinstance(fn.namespace, dict) else {}
        is_gotcha = fn.domain == "error-gotcha" or ns.get("trajectory_kind") == "error_gotcha"
        is_header = _is_header_procedure_node(fn)
        if not env and ns.get("environment"):
            env = str(ns["environment"]).strip()
        if not goal:
            goal = _extract_goal_from_node(fn)
        node_outcome = _extract_outcome_desc(fn)
        if node_outcome:
            if is_header and not header_outcome:
                header_outcome = node_outcome
            elif not is_gotcha:
                step_outcome = node_outcome
            elif not gotcha_outcome:
                gotcha_outcome = node_outcome
        if is_gotcha:
            errors.extend(_extract_error_entries(fn))
        else:
            if template is None:
                template = fn
            for fv in fn.action or ():
                if fv.desc:
                    actions.extend(_extract_step_actions(fv.desc))
        para_ids.extend(fn.source_paragraphs or ())

    outcome = header_outcome or step_outcome or gotcha_outcome
    anchor = template or ordered_nodes[0]
    if not goal:
        goal = _clean_route_text(anchor.name or "", trajectory_id=tid)[:200]
    deduped_errors = _dedupe_errors(errors, limit=6)
    is_failed, is_succeeded = _classify_trajectory_outcome(outcome, deduped_errors, actions)
    return _TrajectoryBundle(
        scope=scope,
        trajectory_id=tid,
        environment=env or "default",
        route_key=route_key or "general",
        goal=goal,
        outcome=outcome,
        is_failed=is_failed,
        is_succeeded=is_succeeded,
        actions=list(dict.fromkeys(actions))[:12],
        errors=deduped_errors,
        source_paragraphs=list(dict.fromkeys(para_ids))[:16],
        template_node=anchor,
    )


def _collect_trajectory_bundles(functions: list[Function]) -> list[_TrajectoryBundle]:
    """Assemble per-trajectory summaries from persisted procedure and error-gotcha Functions."""
    by_key: dict[tuple[tuple[str, str, str, str, str], str], list[Function]] = {}
    for fn in functions:
        if is_premise_superseded(fn):
            continue
        ns = fn.namespace if isinstance(fn.namespace, dict) else {}
        if ns.get("trajectory_kind") in {"runbook_reflection", "env_reflection"}:
            continue
        tid = str(ns.get("trajectory_id") or "").strip()
        if not tid and fn.domain not in {"procedure", "error-gotcha"}:
            continue
        scope = _identity_scope_key(fn)
        key = (scope, tid or fn.id)
        by_key.setdefault(key, []).append(fn)

    return [
        _build_trajectory_bundle(scope, tid, nodes)
        for (scope, tid), nodes in sorted(by_key.items())
    ]


def _parse_runbook_json(raw: str) -> list[dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return []
    fenced = _CODE_FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        parsed = json.loads(text[start : end + 1])
    except ValueError:
        return []
    return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []


def _copy_identity(target: Function, template: Function) -> None:
    target.owner = template.owner
    target.tenant_id = template.tenant_id
    target.owner_subject_id = template.owner_subject_id
    target.workspace_id = template.workspace_id
    target.visibility = template.visibility
    target.origin_session = template.origin_session
    target.trust_tier = template.trust_tier


def _make_runbook_function(
    *,
    env: str,
    group_key: str,
    title: str,
    trigger: str,
    pitfall: str,
    workaround: str,
    confidence: float,
    bundles: list[_TrajectoryBundle],
    now: str,
    llm_used: bool,
) -> Function:
    tids = sorted({b.trajectory_id for b in bundles})
    scope_sig = "|".join(bundles[0].scope)
    seed = f"runbook|{scope_sig}|{env}|{group_key}|{pitfall[:160]}|{workaround[:160]}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    name = f"Runbook [{env}#{digest[:6]}]: {title[:72]}"[:120]
    action_parts = [f"DO NOT / Pitfall: {pitfall[:450]}"]
    if workaround:
        action_parts.append(f"Verified Workaround: {workaround[:450]}")
    para_ids = list(dict.fromkeys(pid for b in bundles for pid in b.source_paragraphs))[:16]
    func = Function(
        id=f"runbook_{digest}",
        name=name,
        name_normalized=normalize_name(name),
        domain="error-gotcha",
        trigger=[
            FieldValue(
                desc=(trigger or f"env={env} | workflow={group_key}")[:400],
                source_method="runbook_reflection",
            )
        ],
        action=[
            FieldValue(
                desc=" | ".join(action_parts)[:1000],
                source_method="runbook_reflection",
            )
        ],
        benefit=[
            FieldValue(
                desc=(
                    f"Synthesized from {len(tids)} trajectories ({', '.join(tids[:6])}) "
                    f"via {'llm' if llm_used else 'deterministic'} reflection"
                )[:300],
                source_method="runbook_reflection",
            )
        ],
        confidence=max(0.6, min(1.0, float(confidence))),
        source_paragraphs=para_ids,
        content_hash=digest,
        namespace={
            "trajectory_kind": "runbook_reflection",
            "environment": env,
            "workflow_group": group_key,
            "source_trajectories": ",".join(tids[:8]),
        },
        created_at=now,
        updated_at=now,
    )
    _copy_identity(func, bundles[0].template_node)
    return func


def _reflect_group_llm(
    env: str,
    group_key: str,
    failed: list[_TrajectoryBundle],
    succeeded: list[_TrajectoryBundle],
    complete_fn: Callable[[str], str],
    now: str,
) -> list[Function]:
    failed_lines = [
        f"- [{b.trajectory_id}] goal={b.goal[:120]} outcome={b.outcome[:80]} "
        f"errors={'; '.join(b.errors[:3])[:220]} actions={'; '.join(b.actions[:4])[:220]}"
        for b in failed[:4]
    ]
    succ_lines = [
        f"- [{b.trajectory_id}] goal={b.goal[:120]} outcome={b.outcome[:80]} "
        f"actions={'; '.join(b.actions[:5])[:260]}"
        for b in succeeded[:4]
    ]
    prompt = _RUNBOOK_LLM_PROMPT.format(
        env=env,
        group=group_key,
        failed_block="\n".join(failed_lines) or "(none)",
        succeeded_block="\n".join(succ_lines) or "(none)",
    )
    try:
        raw = complete_fn(prompt)
    except Exception as exc:  # noqa: BLE001 - fail-soft fallback to deterministic reflection
        logger.debug("runbook reflection LLM failed for %s/%s: %s", env, group_key, exc)
        return []
    out: list[Function] = []
    for item in _parse_runbook_json(str(raw or ""))[:3]:
        pitfall = str(item.get("pitfall") or "").strip()
        if not pitfall:
            continue
        title = str(item.get("title") or pitfall[:64]).strip()
        trigger = str(item.get("trigger") or f"env={env} | {group_key}").strip()
        workaround = str(item.get("workaround") or "").strip()
        try:
            conf = float(item.get("confidence", 0.90))
        except (TypeError, ValueError):
            conf = 0.90
        out.append(
            _make_runbook_function(
                env=env,
                group_key=group_key,
                title=title,
                trigger=trigger,
                pitfall=pitfall,
                workaround=workaround,
                confidence=conf,
                bundles=failed + succeeded,
                now=now,
                llm_used=True,
            )
        )
    return out


def _reflect_group_deterministic(
    env: str,
    group_key: str,
    failed: list[_TrajectoryBundle],
    succeeded: list[_TrajectoryBundle],
    now: str,
) -> list[Function]:
    if not failed:
        return []
    if not succeeded and len(failed) < 2:
        return []
    failed_actions = [act for b in failed for act in b.actions]
    succ_actions = [act for b in succeeded for act in b.actions]
    succ_set = {a.lower() for a in succ_actions}
    fail_set = {a.lower() for a in failed_actions}

    failed_only = [a for a in dict.fromkeys(failed_actions) if a.lower() not in succ_set][:3]
    succ_only = [a for a in dict.fromkeys(succ_actions) if a.lower() not in fail_set][:4]
    error_sigs = _dedupe_errors([err for b in failed for err in b.errors], limit=3)

    pitfall_parts = list(error_sigs)
    if failed_only:
        pitfall_parts.append(f"failed actions: {' -> '.join(failed_only)}")
    pitfall = " ; ".join(p for p in pitfall_parts if p).strip()
    if not pitfall:
        return []
    workaround = " -> ".join(succ_only) if succ_only else ""
    goal_hint = next((b.goal for b in (*succeeded, *failed) if b.goal), group_key)
    return [
        _make_runbook_function(
            env=env,
            group_key=group_key,
            title=goal_hint[:64],
            trigger=f"env={env} | workflow={group_key} | goal={goal_hint[:160]}",
            pitfall=pitfall,
            workaround=workaround,
            confidence=0.85 if workaround else 0.78,
            bundles=failed + succeeded,
            now=now,
            llm_used=False,
        )
    ]


def _fact_sort_key(fact: Fact) -> tuple[int, float, str, str]:
    raw = str(fact.valid_from or fact.updated_at or fact.created_at or "").strip()
    if not raw:
        return (0, 0.0, "", fact.id)
    try:
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return (1, parsed.timestamp(), raw, fact.id)
    except ValueError:
        return (0, 0.0, raw, fact.id)


def _supersede_stale_env_runbooks(
    store: Any,
    existing_env_runbooks: list[Function],
    *,
    scope: tuple[str, str, str, str, str],
    slot: str,
    new_runbook_id: str,
    now: str,
) -> None:
    replace_fn = getattr(store, "replace_function", None)
    for old_rb in existing_env_runbooks:
        if old_rb.id == new_runbook_id or is_premise_superseded(old_rb):
            continue
        if _identity_scope_key(old_rb) != scope:
            continue
        old_ns = old_rb.namespace if isinstance(old_rb.namespace, dict) else {}
        if str(old_ns.get("env_slot") or "").strip().lower() != slot:
            continue
        old_ns["premise_superseded"] = now
        old_ns["superseded_by"] = new_runbook_id
        old_rb.namespace = old_ns
        if callable(replace_fn):
            try:
                replace_fn(old_rb)
            except Exception as exc:  # noqa: BLE001 - best-effort supersede persistence
                logger.debug("env runbook supersede persist failed for %s: %s", old_rb.id, exc)


def _reconcile_env_states(
    store: Any,
    complete_fn: Callable[[str], str] | None,
    now: str,
    *,
    existing_env_runbooks: list[Function] | None = None,
) -> tuple[list[Function], int, int]:
    """Reconcile multi-trajectory env-state drift, superseding stale facts and emitting summaries."""
    list_facts = getattr(store, "list_facts", None)
    add_fact = getattr(store, "add_fact", None)
    if not callable(list_facts) or not callable(add_fact):
        return [], 0, 0
    try:
        facts = list(list_facts(limit=100000))
    except TypeError:
        facts = list(list_facts())
    except Exception:  # noqa: BLE001 - best-effort maintenance
        return [], 0, 0

    by_scoped_slot: dict[tuple[tuple[str, str, str, str, str], str], list[Fact]] = {}
    for fact in facts:
        if not isinstance(fact, Fact) or is_premise_superseded(fact) or fact.invalid_at:
            continue
        ns = fact.namespace if isinstance(fact.namespace, dict) else {}
        slot = str(ns.get("env_slot") or "").strip().lower()
        if not slot and fact.domain != "env-state":
            continue
        key = slot or f"{fact.subject.strip().lower()}:{fact.predicate.strip().lower()}"
        if key:
            by_scoped_slot.setdefault((_identity_scope_key(fact), key), []).append(fact)

    runbooks: list[Function] = []
    reconciliations = 0
    superseded_count = 0
    prior_env_runbooks = list(existing_env_runbooks or ())
    for (scope, slot), group in sorted(by_scoped_slot.items()):
        if len(group) < 2:
            continue
        ordered = sorted(group, key=_fact_sort_key)
        transitions: list[str] = []
        for fact in ordered:
            val = fact.object_.strip()
            if val and (not transitions or transitions[-1].lower() != val.lower()):
                transitions.append(val)
        if len({val.lower() for val in transitions}) < 2:
            continue
        latest = ordered[-1]
        reconciliations += 1
        for older in ordered[:-1]:
            if older.object_.strip().lower() == latest.object_.strip().lower():
                continue
            older.invalid_at = latest.valid_from or now
            if not isinstance(older.namespace, dict):
                older.namespace = {}
            older.namespace["premise_superseded"] = now
            older.namespace["superseded_by"] = latest.id
            try:
                add_fact(older)
                superseded_count += 1
            except Exception as exc:  # noqa: BLE001 - best-effort persistence
                logger.debug("env-state supersede persist failed for %s: %s", older.id, exc)

        timeline = " -> ".join(transitions[-5:])
        summary_text = (
            f"Current {latest.subject} ({slot}) is '{latest.object_}'. "
            f"Observed transitions (oldest -> newest): {timeline}."
        )
        if complete_fn is not None:
            try:
                llm_summary = str(
                    complete_fn(
                        _ENV_REFLECTION_PROMPT.format(slot=slot, timeline=timeline)
                    )
                    or ""
                ).strip()
                if llm_summary and len(llm_summary) >= 12:
                    summary_text = llm_summary[:600]
            except Exception as exc:  # noqa: BLE001 - deterministic summary remains valid
                logger.debug("env reflection LLM failed for %s: %s", slot, exc)

        scope_sig = "|".join(scope)
        seed = f"envrunbook|{scope_sig}|{slot}|{latest.object_.strip().lower()}|{timeline}"
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
        env_name = str(latest.namespace.get("environment") or "env")
        name = f"Env Transition [{slot}]: {latest.object_[:48]}"[:120]
        rb = Function(
            id=f"envrunbook_{digest}",
            name=name,
            name_normalized=normalize_name(name),
            domain="env-state",
            trigger=[
                FieldValue(
                    desc=f"env={env_name} | env_slot={slot} | subject={latest.subject}",
                    source_method="runbook_reflection",
                )
            ],
            action=[FieldValue(desc=summary_text[:800], source_method="runbook_reflection")],
            benefit=[
                FieldValue(
                    desc=f"Authoritative current value: {latest.object_[:200]}",
                    source_method="runbook_reflection",
                )
            ],
            confidence=0.92,
            source_paragraphs=list(latest.source_paragraphs or ()),
            content_hash=digest,
            namespace={
                "trajectory_kind": "env_reflection",
                "env_slot": slot,
                "environment": env_name,
                "current_value": latest.object_[:200],
            },
            created_at=now,
            updated_at=now,
        )
        rb.owner = latest.owner
        rb.tenant_id = latest.tenant_id
        rb.owner_subject_id = latest.owner_subject_id
        rb.workspace_id = latest.workspace_id
        rb.visibility = latest.visibility
        rb.origin_session = latest.origin_session
        rb.trust_tier = latest.trust_tier
        _supersede_stale_env_runbooks(
            store,
            prior_env_runbooks,
            scope=scope,
            slot=slot,
            new_runbook_id=rb.id,
            now=now,
        )
        runbooks.append(rb)
    return runbooks, reconciliations, superseded_count


def reflect_trajectories(
    store: Any,
    complete_fn: Callable[[str], str] | None = None,
    *,
    allow_deterministic: bool = True,
    max_trajectories: int = 500,
) -> ReflectionReport:
    """Run one cross-trajectory AgentRunbook + dynamic-environment reflection pass."""
    fetch_limit = max(max_trajectories * 80, 100000)
    try:
        try:
            all_funcs = list(store.list_functions(limit=fetch_limit))
        except TypeError:
            all_funcs = list(store.list_functions())
    except Exception as exc:  # noqa: BLE001 - best-effort maintenance
        logger.debug("runbook reflection list_functions failed: %s", exc)
        return ReflectionReport(enabled=True, note=f"list_functions failed: {exc}")

    typed_funcs = [fn for fn in all_funcs if isinstance(fn, Function)]
    existing_ids = {fn.id for fn in typed_funcs if fn.id}
    existing_env_runbooks = [
        fn
        for fn in typed_funcs
        if isinstance(fn.namespace, dict)
        and fn.namespace.get("trajectory_kind") == "env_reflection"
    ]
    bundles = _collect_trajectory_bundles(typed_funcs)[: max(1, max_trajectories)]

    now = datetime.now(UTC).isoformat()
    grouped: dict[tuple[tuple[str, str, str, str, str], str, str], list[_TrajectoryBundle]] = {}
    for bundle in bundles:
        grouped.setdefault((bundle.scope, bundle.environment, bundle.route_key), []).append(bundle)

    new_runbooks: list[Function] = []
    groups_analyzed = 0
    for (_scope, env, group_key), group_bundles in sorted(grouped.items()):
        failed = [b for b in group_bundles if b.is_failed]
        succeeded = [b for b in group_bundles if b.is_succeeded]
        if not failed or (not succeeded and len(failed) < 2):
            continue
        groups_analyzed += 1
        synthesized: list[Function] = []
        if complete_fn is not None:
            synthesized = _reflect_group_llm(env, group_key, failed, succeeded, complete_fn, now)
        if not synthesized and allow_deterministic:
            synthesized = _reflect_group_deterministic(env, group_key, failed, succeeded, now)
        for rb in synthesized:
            if rb.id not in existing_ids:
                existing_ids.add(rb.id)
                new_runbooks.append(rb)

    env_runbooks, env_reconciliations, env_superseded = _reconcile_env_states(
        store,
        complete_fn,
        now,
        existing_env_runbooks=existing_env_runbooks,
    )
    for rb in env_runbooks:
        if rb.id not in existing_ids:
            existing_ids.add(rb.id)
            new_runbooks.append(rb)

    created_ids: list[str] = []
    if new_runbooks:
        try:
            store.merge(GraphData(nodes=new_runbooks, edges=[]))
            created_ids = [rb.id for rb in new_runbooks]
        except Exception as exc:  # noqa: BLE001 - logged degradation
            logger.debug("runbook reflection merge failed: %s", exc)

    return ReflectionReport(
        enabled=True,
        trajectories_scanned=len(bundles),
        groups_analyzed=groups_analyzed,
        runbooks_created=len(created_ids),
        env_reconciliations=env_reconciliations,
        env_superseded=env_superseded,
        llm_used=complete_fn is not None,
        created_ids=created_ids,
    )
