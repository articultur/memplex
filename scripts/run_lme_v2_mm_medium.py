#!/usr/bin/env python3
"""LongMemEval-V2 web MEDIUM tier: screenshot-injection paired A/B.

By default each question gets a fresh store containing only its own
haystack. Use --union-haystack to reproduce the exploratory shared
corpus. That mode has different distractors and accessible evidence.

Both arms see the same excerpts and original question image. Only the
second arm receives retrieved page screenshots. A complete pair is
checkpointed once. Missing answers or invalid verdicts remain pending.
Rerun with the same inputs after an interruption. Exit code 2 signals
quota exhaustion. Use --self-check for a small offline diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import struct
import sys
import tempfile
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import httpx

from benchmarks.lme_v2_corpus import trajectory_to_texts
from benchmarks.lme_v2_images import (
    completed_pair,
    media_identity,
    paired_prompt,
    question_images,
    state_image,
)
from benchmarks.lme_v2_scoring import deterministic_score, grading_prompt
from benchmarks.protocol import embedding_identity, experiment, read_records
from scripts.run_lme_v2 import _seed, _session

DATA_ROOT = _PROJECT_ROOT / ".memplex/benchmarks/data/longmemeval-v2"
WEB_SCREENS = DATA_ROOT / "web_screens"
TIER = "medium"
TOP_K = 12
ANSWERER_MODEL = "glm-5.3-flash"
JUDGE_MODEL = "glm-5.3"


# ── API proxy (Anthropic-compatible wire, credentials from user settings) ──


class QuotaExhaustedError(RuntimeError):
    """bigmodel 1310: the weekly/monthly cap is hit - stop, never retry."""


class GlmProxy:
    def __init__(self) -> None:
        settings = json.loads(
            pathlib.Path(os.path.expanduser("~/.claude/settings.json")).read_text()
        )["env"]
        # trust_env=False: a dead local system proxy (QuickQ-style env
        # vars) otherwise hijacks httpx into connection-refused even
        # though the endpoint is directly reachable.
        self._client = httpx.Client(
            base_url=settings["ANTHROPIC_BASE_URL"],
            timeout=180,
            trust_env=False,
            headers={
                "x-api-key": settings["ANTHROPIC_AUTH_TOKEN"],
                "anthropic-version": "2023-06-01",
            },
        )

    def _post(
        self, model: str, content, max_tokens: int, disable_thinking: bool
    ) -> str:
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": content}],
        }
        if disable_thinking:
            # glm-5.3-flash is a thinking model; answer extraction is a
            # short-output task, so thinking would only burn the token
            # budget before the text block.
            payload["thinking"] = {"type": "disabled"}
        for attempt in range(5):
            try:
                resp = self._client.post("/v1/messages", json=payload)
                if resp.status_code == 429 and "1310" in resp.text:
                    # Monthly/weekly cap: retrying cannot succeed, and an
                    # empty answer would be silently scored wrong.
                    raise QuotaExhaustedError(resp.text[:200])
                if resp.status_code == 400 and "1301" in resp.text[:300]:
                    # Content-safety rejection: deterministic per text;
                    # degrade to an empty answer instead of killing the run.
                    return ""
                resp.raise_for_status()
                return "".join(
                    b.get("text", "")
                    for b in resp.json().get("content", [])
                    if b.get("type") == "text"
                )
            except QuotaExhaustedError:
                raise
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(min(60, 5 * 2**attempt))
        return ""

    def complete(
        self, prompt: str, *, model: str, max_tokens: int, disable_thinking: bool = False
    ) -> str:
        return self._post(model, prompt, max_tokens, disable_thinking)

    def complete_vision(
        self,
        prompt: str,
        images: list[tuple[str, str]],
        *,
        model: str,
        max_tokens: int,
        disable_thinking: bool = False,
    ) -> str:
        content: list[dict] = [{"type": "text", "text": prompt}]
        for media, data_b64 in images:
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": media, "data": data_b64},
                }
            )
        return self._post(model, content, max_tokens, disable_thinking)


# Shared V2 scoring rules. Keep incomplete judgments resumable.


_PROXY: GlmProxy | None = None


def llm_judge(question: dict, gold: str, answer: str) -> bool | None:
    """True/False when judged; None = UNJUDGED (empty verdict, API error).

    glm-5.3 thinks by default and thinking shares max_tokens: a 256
    budget can burn entirely on the thinking block and return no text.
    An empty verdict is an unfinished judgment, not a wrong answer -
    scoring it False mixes measurement failure into capability (the
    v2 empty-answer lesson, judge side).
    """
    prompt = grading_prompt(question, gold, answer)
    if prompt is None:
        return None
    try:
        verdict = _PROXY.complete(
            prompt,
            model=JUDGE_MODEL,
            max_tokens=256,
            disable_thinking=True,
        )
    except QuotaExhaustedError:
        raise
    except Exception as exc:  # noqa: BLE001 - unjudged, never crashes
        print(f"judge failed for {question['id']}: {exc}", flush=True)
        return None
    if not verdict.strip():
        return None
    return {"YES": True, "NO": False}.get(verdict.strip().upper().rstrip("."))


def score_answer(question: dict, answer: str) -> bool | None:
    """None = unjudged (empty answer or unfinished llm judgment); the
    summary counts accuracy over judged rows and reports n_unjudged
    separately so measurement failures never masquerade as wrong
    answers."""
    if not answer.strip():
        return None
    spec = question["eval_function"]
    gold = str(question.get("answer", "")).strip()
    if spec.startswith("llm_"):
        return llm_judge(question, gold, answer.strip())
    return deterministic_score(spec, answer, gold)


# ── Text projection + screenshot mapping (firstpoint-compatible) ───────


# Retrieval summaries are extractor-rewritten node digests, not the
# seeded text; they do preserve verbatim "[traj @ url]" fragments, so
# screenshot resolution anchors on (traj_id, url) pairs instead of exact
# state prefixes. Per anchor we take the first and last state's shot
# (the visual answer usually lives at a page-level state).
_ANCHOR = re.compile(r"\[([0-9a-f]{6,12}) @ ([^\s\]]+)\]")


def screenshot_fields_for_summary(summary: str, trajs: dict) -> list[str]:
    picks: list[str] = []
    seen: set[tuple[str, int]] = set()
    for tid, url in _ANCHOR.findall(summary[:2000]):
        traj = trajs.get(tid)
        if traj is None:
            continue
        states = [s for s in traj.get("states", []) if s.get("url") == url]
        chosen = states[:1] + states[-1:] if len(states) > 1 else states
        for state in chosen:
            key = (tid, int(state.get("state_index", -1)))
            shot = state.get("screenshot") or ""
            if not shot or key in seen:
                continue
            seen.add(key)
            picks.append(shot)
    return picks


def load_image_b64(screenshot_field: str, *, root: pathlib.Path = WEB_SCREENS):
    return state_image(root, screenshot_field)


def context_from_summaries(summaries: list[str], *, query: str = "") -> str:
    if not query:
        return "\n".join(f"- {s[:1500]}" for s in summaries[:TOP_K])
    from memplex.query_pipeline import QueryPipeline

    return "\n".join(
        f"- {QueryPipeline.excerpt_summary_for_query(s, query, max_chars=1500)}"
        for s in summaries[:TOP_K]
    )


def images_for_summaries(
    summaries: list[str],
    trajs: dict,
    max_images: int,
    *,
    root: pathlib.Path = WEB_SCREENS,
    visual_refs_per_hit: list[list[str]] | None = None,
) -> list[tuple[str, str]]:
    if max_images <= 0:
        return []
    images: list[tuple[str, str]] = []
    seen_fields: set[str] = set()
    for idx, s in enumerate(summaries[:TOP_K]):
        native_refs = (
            visual_refs_per_hit[idx]
            if visual_refs_per_hit is not None and idx < len(visual_refs_per_hit)
            else []
        )
        candidates = [*native_refs, *screenshot_fields_for_summary(s, trajs)]
        for field in candidates:
            if field in seen_fields:
                continue
            seen_fields.add(field)
            packed = load_image_b64(field, root=root)
            if packed is not None:
                images.append(packed)
                if len(images) >= max_images:
                    return images
    return images


# ── Medium union seeding (run_lme_v2.py --tier medium protocol) ────────


def load_web_questions() -> list[dict]:
    with open(DATA_ROOT / "questions.jsonl") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [r for r in rows if r["domain"] == "web"]


def load_medium_haystack() -> dict[str, list[str]]:
    with open(DATA_ROOT / f"haystacks/lme_v2_{TIER}.json") as fh:
        return json.load(fh)


def union_haystack_ids(haystack: dict[str, list[str]], question_ids: list[str]) -> list[str]:
    """Sorted union for exploratory comparisons under the same shared corpus."""
    union: set[str] = set()
    for qid in question_ids:
        union.update(haystack[qid])  # missing ids fail loudly, not silently
    return sorted(union)


def load_trajectories(wanted: set[str]) -> dict[str, dict]:
    """Stream the 1.1GB trajectories file once, keeping union ids only."""
    trajs: dict[str, dict] = {}
    with open(DATA_ROOT / "trajectories.jsonl") as fh:
        for line in fh:
            if not line.strip():
                continue
            t = json.loads(line)
            if t["id"] in wanted:
                trajs[t["id"]] = t
    return trajs


def _union_fingerprint(union_ids: list[str]) -> str:
    payload = json.dumps(
        {
            "tier": TIER,
            "a11y_cap": os.environ.get("LME2_A11Y_CAP", "6000"),
            "a11y_max_chunks": os.environ.get("LME2_A11Y_MAX_CHUNKS", "6"),
            "ids": union_ids,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _seed_union_store(svc, trajs: dict, union_ids: list[str], store_root: pathlib.Path, *, protocol_id: str):
    """Seed the union haystack once; the marker pins the union scope so a
    scope change reseeds instead of answering against a stale corpus."""
    marker = store_root / "seed_union.txt"
    fp = protocol_id + "-" + _union_fingerprint(union_ids)
    has_corpus = bool(
        getattr(svc.store, "_functions", None) or getattr(svc.store, "_facts", None)
    )
    if marker.exists() and marker.read_text().strip() == fp and has_corpus:
        print(
            f"reusing seeded union store: {len(union_ids)} trajectories "
            f"(fp={fp[:12]})",
            flush=True,
        )
        return
    marker.unlink(missing_ok=True)
    _seed(svc, trajs, union_ids)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(fp + "\n")
    print(
        f"seeded union haystack: {len(union_ids)} trajectories "
        f"(superset of any per-question subset; exploratory union)",
        flush=True,
    )


# ── Paired A/B per question ────────────────────────────────────────────


def run_arm(prompt: str, images: list[tuple[str, str]], proxy: GlmProxy) -> str:
    try:
        if images:
            return proxy.complete_vision(
                prompt,
                images,
                model=ANSWERER_MODEL,
                max_tokens=1024,
                disable_thinking=True,
            ).strip()
        return proxy.complete(
            prompt,
            model=ANSWERER_MODEL,
            max_tokens=1024,
            disable_thinking=True,
        ).strip()
    except QuotaExhaustedError:
        raise
    except Exception as exc:  # noqa: BLE001 - degrade one arm, keep pairing
        print(f"generation failed: {exc}", flush=True)
        return ""


def process_question(
    question: dict,
    svc,
    trajs: dict,
    *,
    proxy: GlmProxy,
    max_images: int,
    orchestrated: bool,
    retrieve_lock: threading.Lock,
    abort: threading.Event,
) -> dict | None:
    if abort.is_set():
        return None
    # svc.query is not share-thread safe: retrieval is serialized (same
    # constraint as the archived mm runner), generation runs in parallel.
    with retrieve_lock:
        t0 = time.time()
        retrieved = svc.query(
            question["question"],
            top_k=TOP_K,
            max_tokens=0,
            orchestrated=orchestrated,
            explain=False,
        )
        latency = time.time() - t0
    top_hits = retrieved.results[:TOP_K]
    summaries = [r.summary for r in top_hits]
    visual_refs_per_hit = [list(getattr(r, "visual_refs", None) or ()) for r in top_hits]
    context = context_from_summaries(summaries, query=question["question"])
    images = images_for_summaries(
        summaries, trajs, max_images, root=WEB_SCREENS, visual_refs_per_hit=visual_refs_per_hit
    )
    originals = question_images(DATA_ROOT, question)
    record = {
        "n_question_images": len(originals),
        "id": question["id"],
        "question_type": question["question_type"],
        "n_images": len(images),
        "latency_s": round(latency, 3),
    }
    for arm in ("text", "mm"):
        recalled = images if arm == "mm" else []
        prompt = paired_prompt(question, context, retrieved=len(recalled))
        answer = run_arm(prompt, originals + recalled, proxy)
        # None = unjudged (empty answer / unfinished judgment): recorded
        # as null, never coerced to False.
        correct = score_answer(question, answer) if answer else None
        record[arm] = {"correct": correct, "answer": answer}
    return record


def _scoped_pair(question, shared, trajs, scope, identity, **kwargs):
    abort = kwargs["abort"]
    if abort.is_set():
        return None
    if shared is not None:
        return process_question(question, shared, trajs, **kwargs)
    with tempfile.TemporaryDirectory(prefix="lme2-mm-question-") as tmp, _session(pathlib.Path(tmp)) as isolated:
        if embedding_identity(isolated._embedding_service) != identity:
            raise ValueError("embedding backend changed during the benchmark")
        subset = {key: trajs[key] for key in scope}
        _seed(isolated, subset, scope)
        return process_question(question, isolated, subset, **kwargs)


def summarize(rows: list[dict], *, orchestrated: bool, wall_s: float, union: bool = False) -> tuple[dict, dict]:
    def arm_acc(arm: str) -> dict:
        judged = [bool(r[arm]["correct"]) for r in rows if r[arm]["correct"] is not None]
        return {
            "n": len(judged),
            "n_unjudged": len(rows) - len(judged),
            "accuracy": round(sum(judged) / len(judged), 4) if judged else None,
        }

    def by_type(arm: str) -> dict:
        buckets: dict[str, list[bool]] = {}
        for r in rows:
            if r[arm]["correct"] is None:
                continue
            buckets.setdefault(r["question_type"], []).append(bool(r[arm]["correct"]))
        return {
            k: round(sum(v) / len(v), 4)
            for k, v in sorted(buckets.items())
        }

    paired = {
        r["id"]: {
            "question_type": r["question_type"],
            "n_images": r["n_images"],
            "text": r["text"]["correct"],
            "mm": r["mm"]["correct"],
        }
        for r in rows
    }
    # Paired gains and paired accuracies are computed on the BOTH-JUDGED
    # subset only (external review phase 1 follow-up): an unjudged (None)
    # side must never count as a flip in either direction — unjudged→correct
    # is a measurement gap, not an improvement — and the two per-arm overall
    # accuracies may sit on different judged subsets, so paired_stats restates
    # both arms on the same question set with unjudged counts listed
    # separately instead of silently dropped.
    both_judged = [
        r
        for r in rows
        if r["text"]["correct"] is not None and r["mm"]["correct"] is not None
    ]
    flips_up = sum(
        1 for r in both_judged if not r["text"]["correct"] and r["mm"]["correct"]
    )
    flips_down = sum(
        1 for r in both_judged if r["text"]["correct"] and not r["mm"]["correct"]
    )
    paired_text_acc = round(
        sum(bool(r["text"]["correct"]) for r in both_judged) / max(len(both_judged), 1), 4
    )
    paired_mm_acc = round(
        sum(bool(r["mm"]["correct"]) for r in both_judged) / max(len(both_judged), 1), 4
    )
    paired_stats = {
        "n_both_judged": len(both_judged),
        "n_unjudged_text": sum(1 for r in rows if r["text"]["correct"] is None),
        "n_unjudged_mm": sum(1 for r in rows if r["mm"]["correct"] is None),
        "flips_up": flips_up,
        "flips_down": flips_down,
        "text_acc": paired_text_acc if both_judged else None,
        "mm_acc": paired_mm_acc if both_judged else None,
        "delta_pp": round((flips_up - flips_down) * 100 / len(both_judged), 1) if both_judged else None,
    }
    lat = sorted(r["latency_s"] for r in rows)
    summary = {
        "benchmark": f"longmemeval_v2_web_{TIER}_multimodal_full",
        "design": (
            "paired screenshot injection with exploratory union haystack"
            if union else "paired screenshot injection with an isolated per-question haystack"
        ),
        "answerer": ANSWERER_MODEL,
        "judge": JUDGE_MODEL,
        "retrieval": "orchestrated" if orchestrated else "plain (shared by both arms)",
        "n": len(rows),
        "text_arm": arm_acc("text"),
        "mm_arm": arm_acc("mm"),
        # Top-level flips are the both-judged paired gains (see paired_stats
        # for the full same-set view incl. unjudged counts).
        "flips_up": flips_up,
        "flips_down": flips_down,
        "paired_stats": paired_stats,
        "by_type_text": by_type("text"),
        "by_type_mm": by_type("mm"),
        "mean_images": round(sum(r["n_images"] for r in rows) / max(len(rows), 1), 2),
        "latency_p50_s": lat[(len(lat) - 1) // 2] if lat else None,
        "latency_p95_s": lat[(95 * len(lat) - 1) // 100] if lat else None,
        "wall_s": round(wall_s, 1),
    }
    return summary, paired


# ── Self-check: pure-function path, 3 synthetic mini trajectories ──────


def _png_1x1() -> bytes:
    """Minimal valid 1x1 RGB PNG built with stdlib only (green pixel)."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)  # 1x1, 8-bit, RGB
    idat = zlib.compress(b"\x00\xff\x00\x00")  # filter byte + one RGB pixel
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(
        b"IEND", b""
    )


class _StubJudge:
    """Stand-in judge for the llm_* scoring branch: no external API."""

    def complete(
        self, prompt: str, *, model: str, max_tokens: int, disable_thinking: bool = False
    ) -> str:
        return "YES"


def _self_check() -> int:
    """Walk 播种→检索→锚点解析→注入内容组装→评分函数 as pure functions:
    in-memory synthetic trajectories, 1x1 PNG placeholders, stub judge.
    No big-data reads, no MemplexService, no external API calls."""
    print("== self-check: 3 synthetic mini trajectories, pure-function path ==")
    trajs = {
        "aa11bb22": {
            "id": "aa11bb22",
            "environment": "webarena-reddit",
            "goal": "post news",
            "outcome": "done",
            "states": [
                {
                    "url": "https://forum.example/home",
                    "action": "click new post",
                    "thought": "open editor",
                    "accessibility_tree": "textbox title; textbox body",
                    "state_index": 0,
                    "screenshot": "screenshots/aa11bb22/0.png",
                },
                {
                    "url": "https://forum.example/home",
                    "action": "type title",
                    "thought": "fill title",
                    "accessibility_tree": "textbox title=hello",
                    "state_index": 1,
                    "screenshot": "screenshots/aa11bb22/1.png",
                },
            ],
        },
        "cc33dd44": {
            "id": "cc33dd44",
            "environment": "webarena-cms",
            "goal": "edit page",
            "outcome": "done",
            "states": [
                {
                    "url": "https://cms.example/edit",
                    "action": "click save",
                    "thought": "persist",
                    "accessibility_tree": "button save",
                    "state_index": 0,
                    "screenshot": "screenshots/cc33dd44/0.png",
                }
            ],
        },
        "ee55ff66": {
            "id": "ee55ff66",
            "environment": "webarena-onestopshop",
            "goal": "buy item",
            "outcome": "done",
            "states": [
                {
                    "url": "https://shop.example/cart",
                    "action": "click checkout",
                    "thought": "pay",
                    "accessibility_tree": "button checkout",
                    "state_index": 0,
                    "screenshot": "screenshots/ee55ff66/0.png",
                }
            ],
        },
    }
    haystack = {
        "q1": ["cc33dd44", "aa11bb22"],
        "q2": ["ee55ff66", "cc33dd44"],
        "q3": ["aa11bb22", "ee55ff66"],
    }

    # 1) 播种: union scope over the sliced question set + text projection.
    union_ids = union_haystack_ids(haystack, list(haystack))
    assert union_ids == ["aa11bb22", "cc33dd44", "ee55ff66"], union_ids
    seeded = {tid: trajectory_to_texts(trajs[tid]) for tid in union_ids}
    n_docs = sum(len(v) for v in seeded.values())
    assert n_docs == 3 + 4, n_docs  # one header per traj + 4 states
    print(f"[seed] union={union_ids}")
    print(f"[seed] docs={n_docs}; sample: {seeded['aa11bb22'][1][:110]}")

    # 2) 检索: context assembly from result summaries (anchors preserved
    #    by the extractor rewrite, per the mm runner's contract).
    summaries = seeded["aa11bb22"][1:]
    context = context_from_summaries(summaries)
    assert "[aa11bb22 @ https://forum.example/home]" in context
    print(f"[retrieve] context head: {context[:150]}")

    # 3) 锚点解析: (traj, url) anchor -> first+last state shots.
    fields = images_for_summaries(summaries, trajs, max_images=6, root=pathlib.Path("/nonexistent"))
    assert fields == [], fields  # no placeholder files yet: anchors resolve nothing
    per_summary = screenshot_fields_for_summary(summaries[0], trajs)
    assert per_summary == ["screenshots/aa11bb22/0.png", "screenshots/aa11bb22/1.png"], (
        per_summary
    )
    print(f"[anchor] {per_summary}")

    # 4) 注入内容组装: 1x1 PNG placeholders -> base64 image blocks.
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        for field in per_summary:
            rel = "/".join(field.split("/")[1:])
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(_png_1x1())
        images = images_for_summaries(summaries, trajs, max_images=6, root=root)
        # Cross-summary deduplication avoids repeating identical screenshots when
        # multi-chunk state summaries share the same screenshot reference.
        assert len(images) == 2, [m for m, _ in images]
        assert all(media in {"image/jpeg", "image/png"} for media, _ in images)
        assert all(len(b64) > 0 for _, b64 in images)
        print(f"[inject] {len(images)} blocks: " + ", ".join(f"{m}:{len(b)}B" for m, b in images))

    # 5) 评分函数: all evaluator families, stub judge for llm_* (no API).
    global _PROXY
    _PROXY = _StubJudge()
    cases = [
        (
            {
                "id": "sc-mc-neg",
                "question": "q",
                "eval_function": "mc_choice_match|require_non_empty=true",
                "answer": "false",
            },
            "It is true.",
            False,
        ),
        (
            {
                "id": "sc-mc-pos",
                "question": "q",
                "eval_function": "mc_choice_match|require_non_empty=true",
                "answer": "false",
            },
            "False.",
            True,
        ),
        (
            {
                "id": "sc-phrase",
                "question": "q",
                "eval_function": "norm_phrase_set_match",
                "answer": "post news; vote button",
            },
            "You can post news and there is a vote button.",
            True,
        ),
        (
            {
                "id": "sc-llm",
                "question": "q",
                "eval_function": "llm_abstention_checker",
                "answer": "reference",
            },
            "model answer",
            True,
        ),
    ]
    for q, ans, want in cases:
        got = score_answer(q, ans)
        spec = q["eval_function"].split("|")[0]
        print(f"[score] {q['id']} spec={spec} -> {got} (want {want})")
        assert got == want, (q["id"], got, want)

    # Union superset property (the disclosure core): every per-question
    # haystack is contained in the seeded union.
    for ids in haystack.values():
        assert set(ids) <= set(union_ids)
    print("[union] every per-question haystack ⊆ seeded union (exploratory union)")
    print("SELF-CHECK OK")
    return 0


# ── Main ────────────────────────────────────────────────────────────────


def _apply_env_defaults() -> None:
    """Runtime env defaults, applied in main() ONLY.

    These are the benchmark's own operating parameters. They must never
    run at import time: a test importing this module's summarize() (the
    paired-summary statistics) would otherwise configure the WHOLE test
    process to bge-m3/mps - on CI, where the embedding extra is absent,
    that import side-effect cascaded into 38 failed / 31 errored
    service tests across the matrix.
    """
    os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")
    os.environ.setdefault("MEMPLEX_LLM_QUERY_ENHANCEMENT", "false")
    os.environ.setdefault("MEMPLEX_EMBEDDING_MODEL", "bge-m3")
    os.environ.setdefault("MEMPLEX_EMBEDDING_DIMENSION", "1024")
    os.environ.setdefault("MEMPLEX_EMBEDDING_DEVICE", "mps")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")


def main() -> int:
    _apply_env_defaults()
    parser = argparse.ArgumentParser(
        description="web medium tier paired A/B: text vs screenshot injection"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="slice to the first N web questions (default: full 240)",
    )
    parser.add_argument("--max-images", type=int, default=6)
    parser.add_argument(
        "--concurrency", type=int, default=None, help="Parallel pairs (default 1 for isolated stores, 4 for union)"
    )
    parser.add_argument(
        "--union-haystack", action="store_true", help="Exploratory shared corpus with additional distractors"
    )
    parser.add_argument("--out", default="benchmarks/results/lme2-v2c-web-mm-medium")
    parser.add_argument(
        "--store-dir",
        default="/tmp/lme2-mm-medium-store",
        help="persistent store dir; reused across restarts so union seeding runs once",
    )
    parser.add_argument(
        "--orchestrated",
        action="store_true",
        help="orchestrated retrieval (default plain: orchestrated deadlocks on a "
        "large reused store, observed reproducibly; both arms share one "
        "retrieval configuration either way)",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="pure-function path check (3 synthetic mini trajectories, 1x1 PNG "
        "placeholders, stub judge); no big data, no external API, then exit",
    )
    args = parser.parse_args()
    if args.self_check:
        return _self_check()

    if args.concurrency is None:
        args.concurrency = 4 if args.union_haystack else 1
    if args.concurrency < 1 or args.max_images < 0 or (args.limit is not None and args.limit < 1):
        parser.error("expected positive concurrency and limit, and a nonnegative image budget")
    questions = load_web_questions()
    if args.limit:
        questions = questions[: args.limit]
    print(f"web {TIER} questions in scope: {len(questions)}", flush=True)
    haystack = load_medium_haystack()
    union_ids = union_haystack_ids(haystack, [q["id"] for q in questions])
    trajs = load_trajectories(set(union_ids))
    if any(key not in trajs for key in union_ids):
        raise ValueError("incomplete trajectory corpus")
    media = media_identity(DATA_ROOT, WEB_SCREENS, questions, trajs, args.max_images)
    print(f"loaded {len(trajs)} trajectories, union={args.union_haystack}", flush=True)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records_path = out / "records.jsonl"
    t_start = time.time()
    quota_hit = False
    ids = {q["id"] for q in questions}
    with tempfile.TemporaryDirectory(prefix="lme2-mm-") as tmp:
        store_root = pathlib.Path(args.store_dir) / "web-medium-union" if args.union_haystack else pathlib.Path(tmp)
        store_root.mkdir(parents=True, exist_ok=True)
        with _session(store_root) as svc:
            identity = embedding_identity(svc._embedding_service)
            protocol = experiment(
                mode="web-medium-union-mm" if args.union_haystack else "web-medium-per-question-mm",
                questions=questions, media=media,
                corpus=DATA_ROOT / "trajectories.jsonl", haystack=haystack, top_k=TOP_K,
                max_images=args.max_images, orchestrated=args.orchestrated,
                answerer=ANSWERER_MODEL, judge=JUDGE_MODEL, embedding=identity,
            )
            done = read_records(records_path, protocol, ids)
            if not all(completed_pair(row) for row in done.values()):
                raise ValueError("invalid paired checkpoint")
            todo = [q for q in questions if q["id"] not in done]
            if todo:
                global _PROXY
                proxy = GlmProxy()
                _PROXY = proxy
                if args.union_haystack:
                    _seed_union_store(svc, trajs, union_ids, store_root, protocol_id=protocol["id"])
                retrieve_lock = threading.Lock()
                abort = threading.Event()
                ex = ThreadPoolExecutor(max_workers=max(1, args.concurrency))
                futures = {
                    ex.submit(
                        _scoped_pair, q, svc if args.union_haystack else None, trajs, haystack[q["id"]], identity,
                        proxy=proxy,
                        max_images=args.max_images,
                        orchestrated=args.orchestrated,
                        retrieve_lock=retrieve_lock,
                        abort=abort,
                    ): q["id"]
                    for q in todo
                }
                n_done = 0
                try:
                    for fut in as_completed(futures):
                        qid = futures[fut]
                        try:
                            rec = fut.result()
                        except QuotaExhaustedError:
                            quota_hit = True
                            break
                        except Exception as exc:  # noqa: BLE001 - one bad question stays resumable
                            print(f"{qid}: task failed: {exc}", flush=True)
                            continue
                        if rec is None or not completed_pair(rec):
                            print(f"{qid}: incomplete pair, resume to retry", flush=True)
                            continue
                        rec["protocol_id"] = protocol["id"]
                        n_done += 1
                        with open(records_path, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        print(
                            f"{n_done}/{len(todo)} {qid} "
                            f"text={rec['text']['correct']} mm={rec['mm']['correct']} "
                            f"imgs={rec['n_images']} lat={rec['latency_s']}s",
                            flush=True,
                        )
                finally:
                    if quota_hit:
                        abort.set()
                        for f in futures:
                            f.cancel()
                    ex.shutdown(wait=True, cancel_futures=True)

    if quota_hit:
        print(
            "bigmodel quota exhausted (1310) - aborted for resume (exit 2); "
            "rerun the same command to continue",
            flush=True,
        )
        return 2

    rows = list(read_records(records_path, protocol, ids).values())
    summary, paired = summarize(
        rows, orchestrated=args.orchestrated, wall_s=time.time() - t_start, union=args.union_haystack
    )
    summary["protocol"] = protocol
    summary["missing"] = len(ids) - len(rows)
    print(json.dumps(summary, indent=1), flush=True)
    (out / "records.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    (out / "paired.json").write_text(json.dumps(paired, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0 if len(rows) == len(ids) else 1


if __name__ == "__main__":
    raise SystemExit(main())
