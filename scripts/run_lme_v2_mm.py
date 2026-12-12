#!/usr/bin/env python3
"""LongMemEval-V2 multimodal slice: screenshot injection A/B on web.

Paired two-arm experiment on the web small tier (100-trajectory shared
haystack, same text projection as the archived text-only firstpoint):
  - arm "text": identical pipeline, answerer = glm-5.3-flash, text only
  - arm "mm":   same pipeline + top retrieval hits' state screenshots
                injected as base64 image blocks, same answerer model
The judge stays glm-5.3 (archived firstpoint protocol). Stratified
sampling separates vision-needed (answer not recoverable from haystack
text) from text-recoverable questions, so the mm arm's delta is
attributable and the control stratum shows any regression.

Usage:
    .venv/bin/python scripts/run_lme_v2_mm.py [--probe] [--n-vn 40] \
        [--n-tr 40] [--max-images 6] [--concurrency 4]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import httpx

from benchmarks.lme_v2_corpus import trajectory_to_texts, write_trajectory_text
from benchmarks.lme_v2_images import (
    completed_pair,
    media_identity,
    paired_prompt,
    question_images,
    state_image,
)
from benchmarks.lme_v2_scoring import deterministic_score, grading_prompt
from benchmarks.protocol import embedding_identity, experiment, read_records
from memplex.config import load_config
from memplex.service import MemplexService


def _apply_runtime_env_defaults() -> None:
    os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")
    os.environ.setdefault("MEMPLEX_LLM_QUERY_ENHANCEMENT", "false")
    os.environ.setdefault("MEMPLEX_EMBEDDING_MODEL", "bge-m3")
    os.environ.setdefault("MEMPLEX_EMBEDDING_DIMENSION", "1024")
    os.environ.setdefault("MEMPLEX_EMBEDDING_DEVICE", "mps")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

DATA_ROOT = _PROJECT_ROOT / ".memplex/benchmarks/data/longmemeval-v2"
WEB_SCREENS = DATA_ROOT / "web_screens"
RECOVERABILITY = pathlib.Path("/tmp/v2_web_recoverability.json")
TOP_K = 12
ANSWERER_MODEL = "glm-5.3-flash"
JUDGE_MODEL = "glm-5.3"


# ── API proxy (Anthropic-compatible wire, credentials from user settings) ──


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

    def _post(self, model: str, content, max_tokens: int) -> str:
        body = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": content}],
        }
        if model == JUDGE_MODEL:
            # Leave the small verdict budget available for visible output.
            body["thinking"] = {"type": "disabled"}
        for attempt in range(5):
            try:
                resp = self._client.post("/v1/messages", json=body)
                resp.raise_for_status()
                return "".join(
                    b.get("text", "")
                    for b in resp.json().get("content", [])
                    if b.get("type") == "text"
                )
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(min(60, 5 * 2**attempt))
        return ""

    def complete(self, prompt: str, *, model: str, max_tokens: int) -> str:
        return self._post(model, prompt, max_tokens)

    def complete_vision(
        self, prompt: str, images: list[tuple[str, str]], *, model: str, max_tokens: int
    ) -> str:
        content: list[dict] = [{"type": "text", "text": prompt}]
        for media, data_b64 in images:
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": media, "data": data_b64},
                }
            )
        return self._post(model, content, max_tokens)


# Shared V2 scoring rules. Keep incomplete judgments resumable.

_PROXY: GlmProxy | None = None


def llm_judge(question: dict, gold: str, answer: str) -> bool | None:
    prompt = grading_prompt(question, gold, answer)
    if prompt is None:
        return None
    try:
        verdict = _PROXY.complete(
            prompt,
            model=JUDGE_MODEL,
            max_tokens=256,
        )
    except Exception as exc:  # noqa: BLE001 - keep an interrupted pair pending
        print(f"judge failed for {question['id']}: {exc}", flush=True)
        return None
    return {"YES": True, "NO": False}.get(verdict.strip().upper().rstrip("."))


def score_answer(question: dict, answer: str) -> bool | None:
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


def load_image_b64(screenshot_field: str) -> tuple[str, str] | None:
    return state_image(WEB_SCREENS, screenshot_field)


# ── Main ────────────────────────────────────────────────────────────────


def _job_from_cache(row: dict) -> dict:
    return {
        "question": None,
        "qid": row["id"],
        "stratum": row["stratum"],
        "context": row["context"],
        "images": [tuple(i) for i in row["images"]],
        "latency_s": row["latency_s"],
    }


def _sample_questions(args) -> tuple[list[tuple[str, str]], dict[str, dict]]:
    questions_all = []
    with open(DATA_ROOT / "questions.jsonl") as fh:
        for line in fh:
            if line.strip():
                questions_all.append(json.loads(line))
    web_questions = {q["id"]: q for q in questions_all if q["domain"] == "web"}
    if args.full_web:
        return [(key, "all") for key in web_questions], web_questions
    scan = json.loads(args.recoverability.read_text())
    # Seeded sampler for reproducible stratified sampling only — not a
    # cryptographic randomness source.
    rng = random.Random(17)
    vn_pool = sorted(scan["vision_needed"])
    tr_pool = sorted(scan["recoverable"])
    n_vn = 10 if args.probe else args.n_vn
    n_tr = 10 if args.probe else args.n_tr
    vn_ids = rng.sample(vn_pool, min(n_vn, len(vn_pool)))
    tr_ids = rng.sample(tr_pool, min(n_tr, len(tr_pool)))
    sampled = [(qid, "vision-needed") for qid in vn_ids] + [
        (qid, "text-recoverable") for qid in tr_ids
    ]
    print(
        f"sampled {len(sampled)} web questions "
        f"(vn={len(vn_ids)}, tr={len(tr_ids)}); probe={args.probe}",
        flush=True,
    )
    return sampled, web_questions


def _ensure_seeded(svc, trajs: dict, traj_ids: list, seed_marker: pathlib.Path, *, protocol_id: str) -> None:
    if (seed_marker.exists() and seed_marker.read_text().strip() == protocol_id
            and (svc.store._functions or svc.store._facts)):
        print("reusing seeded store", flush=True)
        return
    from benchmarks.longmemeval import _clear_store

    seed_marker.unlink(missing_ok=True)
    _clear_store(svc)
    seeded = 0
    with svc.store.deferred_commit():
        for tid in traj_ids:
            traj = trajs[tid]
            for text in trajectory_to_texts(traj):
                write_trajectory_text(svc, text)
            seeded += 1
            if seeded % 10 == 0:
                print(f"seeding {seeded}/{len(traj_ids)}", flush=True)
    seed_marker.parent.mkdir(parents=True, exist_ok=True)
    seed_marker.write_text(protocol_id + "\n")
    print("seeded haystack (text projection)", flush=True)


def _retrieve_jobs(
    svc,
    sampled: list[tuple[str, str]],
    web_questions: dict,
    trajs: dict,
    cached: dict[str, dict],
    cache_path: str,
    orchestrated: bool,
    max_images: int,
    *, protocol_id: str,
) -> list[dict]:
    """Serial retrieval over the shared service; incremental cache writes
    so a stall costs only the in-flight question."""
    jobs: list[dict] = []
    with contextlib.ExitStack() as stack:
        cache = (
            stack.enter_context(open(cache_path, "a", encoding="utf-8"))
            if cache_path
            else None
        )
        for qi, (qid, stratum) in enumerate(sampled):
            if qid in cached:
                jobs.append({**_job_from_cache(cached[qid]), "question": web_questions[qid]})
                continue
            from memplex.query_pipeline import QueryPipeline

            question = web_questions[qid]
            t0 = time.time()
            retrieved = svc.query(
                question["question"],
                top_k=TOP_K,
                max_tokens=0,
                orchestrated=orchestrated,
                explain=False,
            )
            latency = time.time() - t0
            context = "\n".join(
                f"- {QueryPipeline.excerpt_summary_for_query(r.summary, question['question'], max_chars=1500)}"
                for r in retrieved.results[:TOP_K]
            )
            images = _images_for_results(retrieved.results, trajs, max_images)
            row = {
                "id": qid,
                "protocol_id": protocol_id,
                "stratum": stratum,
                "context": context,
                "images": images,
                "latency_s": round(latency, 3),
            }
            if cache is not None:
                cache.write(json.dumps(row) + "\n")
                cache.flush()
            print(
                f"retrieved {qi + 1}/{len(sampled)} {qid} imgs={len(images)} "
                f"latency={latency:.1f}s",
                flush=True,
            )
            jobs.append({**_job_from_cache(row), "question": question})
    return jobs


def _images_for_results(results, trajs: dict, max_images: int) -> list[tuple[str, str]]:
    if max_images <= 0:
        return []
    images: list[tuple[str, str]] = []
    seen_fields: set[str] = set()
    for r in results[:TOP_K]:
        native_refs = list(getattr(r, "visual_refs", None) or ())
        candidates = [*native_refs, *screenshot_fields_for_summary(r.summary, trajs)]
        for field in candidates:
            if field in seen_fields:
                continue
            seen_fields.add(field)
            packed = load_image_b64(field)
            if packed is not None:
                images.append(packed)
                if len(images) >= max_images:
                    return images
    return images


def main() -> int:
    _apply_runtime_env_defaults()
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full-web", action="store_true", help="All web questions without a strata file")
    parser.add_argument("--recoverability", type=pathlib.Path, default=RECOVERABILITY)
    mode.add_argument("--probe", action="store_true", help="10+10 quick calibration")
    parser.add_argument("--n-vn", type=int, default=40)
    parser.add_argument("--n-tr", type=int, default=40)
    parser.add_argument("--max-images", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", default="benchmarks/results/lme2-mm-slice")
    parser.add_argument(
        "--store-dir",
        default="/tmp/lme2-mm-store",
        help="fixed store dir; reused across restarts so seeding runs once",
    )
    parser.add_argument(
        "--retrieval-cache",
        default="",
        help="JSONL cache of retrieval results; present ids are resumed, "
        "so a stall costs only the in-flight item",
    )
    parser.add_argument(
        "--no-orchestrated",
        action="store_true",
        help="plain retrieval; orchestrated deadlocks on a large reused "
        "store (observed reproducibly), and the A/B causal claim only "
        "needs both arms to share one retrieval configuration",
    )
    args = parser.parse_args()

    if args.concurrency < 1 or args.max_images < 0:
        parser.error("expected positive concurrency and a nonnegative image budget")
    sampled, web_questions = _sample_questions(args)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records_path = out / "records.jsonl"
    with open(DATA_ROOT / "haystacks/lme_v2_small.json") as fh:
        haystack = json.load(fh)
    any_web_qid = next(iter(web_questions))
    traj_ids = haystack[any_web_qid]
    print(f"shared web haystack: {len(traj_ids)} trajectories", flush=True)

    # Load only web-haystack trajectories (streamed; file is ~1.1GB total).
    trajs: dict[str, dict] = {}
    wanted = set(traj_ids)
    with open(DATA_ROOT / "trajectories.jsonl") as fh:
        for line in fh:
            if not line.strip():
                continue
            t = json.loads(line)
            if t["id"] in wanted:
                trajs[t["id"]] = t
    print(f"loaded {len(trajs)} trajectories", flush=True)

    if len(trajs) != len(wanted):
        raise ValueError("incomplete trajectory corpus")
    if any(set(haystack[key]) != wanted for key, _ in sampled):
        raise ValueError("small web questions must have a shared haystack")
    config = load_config()
    config.storage.backend = "lite"
    config.llm.query_enhancement = False
    # Use a private benchmark directory. Never clear a user store at --store-dir.
    store_dir = pathlib.Path(args.store_dir) / "web-small-mm"
    config.storage.path = str(store_dir / "s.sqlite3")
    svc = MemplexService(config=config)
    svc.start()
    try:
        protocol = experiment(
            mode="web-small-mm",
            media=media_identity(
                DATA_ROOT, WEB_SCREENS, [web_questions[key] for key, _ in sampled], trajs, args.max_images,
            ),
            questions=[{**web_questions[key], "stratum": stratum} for key, stratum in sampled],
            corpus=DATA_ROOT / "trajectories.jsonl", haystack=haystack, top_k=TOP_K,
            max_images=args.max_images, orchestrated=not args.no_orchestrated,
            answerer=ANSWERER_MODEL, judge=JUDGE_MODEL, embedding=embedding_identity(svc._embedding_service),
        )
        ids = {key for key, _ in sampled}
        done = read_records(records_path, protocol, ids)
        if not all(completed_pair(row) for row in done.values()):
            raise ValueError("invalid paired checkpoint")
        todo = [(key, tag) for key, tag in sampled if key not in done]
        cached = read_records(pathlib.Path(args.retrieval_cache), protocol, ids) if args.retrieval_cache else {}
        if any(key not in cached for key, _ in todo):
            marker = store_dir / "seeded.txt"
            _ensure_seeded(svc, trajs, traj_ids, marker, protocol_id=protocol["id"])
        jobs = _retrieve_jobs(
            svc, todo, web_questions, trajs, cached, args.retrieval_cache,
            orchestrated=not args.no_orchestrated, max_images=args.max_images, protocol_id=protocol["id"],
        )
    finally:
        svc.stop()
    global _PROXY
    if jobs:
        _PROXY = GlmProxy()
    print(f"retrieval done for {len(jobs)} questions", flush=True)

    def run_arm(job: dict, arm: str, originals: list) -> dict:
        question = job["question"]
        recalled = job["images"] if arm == "mm" else []
        images = originals + recalled
        prompt = paired_prompt(question, job["context"], retrieved=len(recalled))
        try:
            if images:
                answer = _PROXY.complete_vision(
                    prompt, images, model=ANSWERER_MODEL, max_tokens=1024
                ).strip()
            else:
                answer = _PROXY.complete(prompt, model=ANSWERER_MODEL, max_tokens=1024).strip()
        except Exception as exc:  # noqa: BLE001 - an unfinished pair will be retried
            print(f"{question['id']}/{arm}: generation failed {exc}", flush=True)
            answer = ""
        return {
            "id": question["id"], "protocol_id": protocol["id"], "stratum": job["stratum"],
            "question_type": question["question_type"], "arm": arm, "n_images": len(recalled),
            "n_question_images": len(originals), "latency_s": job["latency_s"],
            "correct": score_answer(question, answer), "answer": answer,
        }

    def run_pair(job: dict) -> dict:
        originals = question_images(DATA_ROOT, job["question"])
        return {
            "id": job["question"]["id"], "protocol_id": protocol["id"],
            "text": run_arm(job, "text", originals), "mm": run_arm(job, "mm", originals),
        }

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for pair in ex.map(run_pair, jobs):
            if not completed_pair(pair):
                print(f"{pair['id']}: incomplete pair, resume to retry", flush=True)
                continue
            with records_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
            done[pair["id"]] = pair
            print(f"{len(done)}/{len(ids)} {pair['id']}", flush=True)

    records = [pair[arm] for pair in done.values() for arm in ("text", "mm")]

    def arm_stats(arm: str, stratum: str | None = None) -> dict:
        rows = [
            r
            for r in records
            if r["arm"] == arm and (stratum is None or r["stratum"] == stratum)
        ]
        n = len(rows)
        acc = sum(r["correct"] for r in rows) / max(n, 1)
        return {"n": n, "accuracy": round(acc, 4) if n else None}

    paired = {}
    for qid in done:
        t = next(r for r in records if r["id"] == qid and r["arm"] == "text")
        m = next(r for r in records if r["id"] == qid and r["arm"] == "mm")
        paired[qid] = {"stratum": t["stratum"], "text": t["correct"], "mm": m["correct"]}
    flips_up = sum(1 for v in paired.values() if not v["text"] and v["mm"])
    flips_down = sum(1 for v in paired.values() if v["text"] and not v["mm"])

    summary = {
        "benchmark": "longmemeval_v2_web_small_multimodal_slice",
        "protocol": protocol,
        "answerer": ANSWERER_MODEL,
        "judge": JUDGE_MODEL,
        "design": "retrieved screenshot injection, paired on completed questions",
        "sampling": "all web" if args.full_web else "stratified",
        "missing": len(ids) - len(done),
        "probe": args.probe,
        "text_arm": arm_stats("text"),
        "mm_arm": arm_stats("mm"),
        "text_arm_vn": arm_stats("text", "vision-needed"),
        "mm_arm_vn": arm_stats("mm", "vision-needed"),
        "text_arm_tr": arm_stats("text", "text-recoverable"),
        "mm_arm_tr": arm_stats("mm", "text-recoverable"),
        "flips_up": flips_up,
        "flips_down": flips_down,
        "wall_s": round(time.time() - t_start, 1),
    }
    print(json.dumps(summary, indent=1), flush=True)

    (out / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=1))
    (out / "paired.json").write_text(json.dumps(paired, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0 if len(done) == len(ids) else 1


if __name__ == "__main__":
    raise SystemExit(main())
