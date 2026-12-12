#!/usr/bin/env python3
"""LongMemEval-V2 V2-a smoke: Memplex memory adapter over text trajectories.

Implements the official ``Memory`` interface (insert/query) on top of
MemplexService and runs the small-tier text-only pipeline end to end:
per question, seed the 100-trajectory haystack (text projection: goal +
per-state url/action/thought), retrieve with orchestrated query, answer
with glm-5.3, and score with the deterministic evaluator specs
and the configured LLM for judgment questions. Reports accuracy + query latency (p50/p95).

Usage:
    .venv/bin/python scripts/run_lme_v2.py [--limit N] [--domain web|enterprise]
        [--out DIR]

Resume: appends one JSON line per question to <out>/records.jsonl and
skips ids already present, so an interrupted run continues where it
stopped. Quota exhaustion (bigmodel 1310) aborts with exit code 2 -
resumable - instead of silently scoring a wall of empty answers wrong.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import re
import sys
import tempfile
import time

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import httpx

from benchmarks.lme_v2_corpus import retrieval_corpora, trajectory_to_texts, write_trajectory_text
from benchmarks.lme_v2_images import paired_prompt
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
    # 100-trajectory haystacks overflow the default MPS watermark in the
    # smoke; ratio 0 lets the allocator use the shared pool fully.
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

DATA_ROOT = _PROJECT_ROOT / ".memplex/benchmarks/data/longmemeval-v2"
_PROXY: object = None  # set in main(); judges must not run before it
TOP_K = 12


def load_questions(domain: str | None) -> list[dict]:
    with open(DATA_ROOT / "questions.jsonl") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if domain:
        rows = [r for r in rows if r["domain"] == domain]
    return rows


def load_haystack(tier: str = "small") -> dict[str, list[str]]:
    with open(DATA_ROOT / f"haystacks/lme_v2_{tier}.json") as fh:
        return json.load(fh)


def load_trajectories(wanted: set[str] | None = None) -> dict[str, dict]:
    trajs: dict[str, dict] = {}
    with open(DATA_ROOT / "trajectories.jsonl") as fh:
        for line in fh:
            if line.strip():
                t = json.loads(line)
                if wanted is None or t["id"] in wanted:
                    trajs[t["id"]] = t
    return trajs


class QuotaExhaustedError(RuntimeError):
    """bigmodel 1310: the weekly/monthly cap is hit - stop, never retry."""


class GlmProxy:
    def __init__(self) -> None:
        settings = json.loads(
            pathlib.Path(os.path.expanduser("~/.claude/settings.json")).read_text()
        )["env"]
        self._client = httpx.Client(
            base_url=settings["ANTHROPIC_BASE_URL"],
            timeout=120,
            headers={
                "x-api-key": settings["ANTHROPIC_AUTH_TOKEN"],
                "anthropic-version": "2023-06-01",
            },
        )

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        thinking: str = "default",
    ) -> str:
        """One completion. ``thinking="disabled"`` short-circuits the
        thinking block (glm-5.3 on the bigmodel endpoint thinks by
        default, and thinking tokens share the max_tokens budget)."""
        body = {
            "model": "glm-5.3",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if thinking == "disabled":
            body["thinking"] = {"type": "disabled"}
        for attempt in range(5):
            try:
                resp = self._client.post("/v1/messages", json=body)
                if resp.status_code == 429 and "1310" in resp.text:
                    # Monthly/weekly cap: retrying cannot succeed, and an
                    # empty answer would be silently scored wrong.
                    raise QuotaExhaustedError(resp.text[:200])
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

    def complete_answer(self, prompt: str) -> str:
        """Answerer path with the empty-answer degradation fixed.

        glm-5.3 thinks by default and thinking shares max_tokens: on
        reasoning-heavy questions a 1024 cap burned the whole budget on
        the thinking block (HTTP 200, stop_reason=max_tokens, no text
        block) - the measured cause of all 33 web-medium empty answers
        (docs/evidence/lme2-empty-answers-audit). Two-stage fix: give
        thinking room to finish (8192; the reproduced worst case needed
        5805), and if the response still carries no text, retry once
        with thinking disabled (87-147 tokens observed) so an answer is
        always produced.
        """
        answer = self.complete(prompt, max_tokens=8192)
        if answer.strip():
            return answer
        return self.complete(prompt, max_tokens=1024, thinking="disabled")


def _normalize(text: str) -> list[str]:
    lowered = text.lower().replace("-", " ")
    lowered = re.sub(r"[^\w\s]", " ", lowered)
    return [t for t in lowered.split() if t]



def llm_judge(question: dict, gold: str, answer: str) -> bool | None:
    """glm-5.3 judge for llm_abstention/llm_gotchas checker specs."""
    prompt = grading_prompt(question, gold, answer)
    if prompt is None:
        return None
    try:
        verdict = _PROXY.complete(
            prompt,
            max_tokens=256,
            thinking="disabled",
        )
    except QuotaExhaustedError:
        raise
    except Exception as exc:  # noqa: BLE001 - an interrupted judge must remain resumable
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


@contextlib.contextmanager
def _session(root: pathlib.Path):
    config = load_config()
    config.storage.backend = "lite"
    config.storage.path = str(root / "s.sqlite3")
    config.llm.query_enhancement = False
    svc = MemplexService(config=config)
    svc.start()
    try:
        yield svc
    finally:
        svc.stop()


def _seed(svc, trajectories: dict, ids: list[str]) -> None:
    from benchmarks.longmemeval import _clear_store

    if any(key not in trajectories for key in ids):
        raise ValueError("incomplete trajectory corpus")
    _clear_store(svc)
    with svc.store.deferred_commit():
        for tid in ids:
            for text in trajectory_to_texts(trajectories[tid]):
                write_trajectory_text(svc, text)


def _answer(svc, proxy: GlmProxy, question: dict) -> dict:
    from memplex.query_pipeline import QueryPipeline

    start = time.perf_counter()
    retrieved = svc.query(
        question["question"], top_k=TOP_K, max_tokens=0, orchestrated=True, explain=False,
    )
    latency = time.perf_counter() - start
    context = "\n".join(
        f"- {QueryPipeline.excerpt_summary_for_query(r.summary, question['question'], max_chars=1500)}"
        for r in retrieved.results[:TOP_K]
    )
    answer = proxy.complete_answer(
        paired_prompt(question, context, retrieved=0, question_image=False),
    ).strip()
    correct = score_answer(question, answer) if answer else None
    if correct is None:
        raise RuntimeError(f"unscored prediction for {question['id']}. Resume after checking the reader and judge.")
    return {
        "id": question["id"], "domain": question["domain"], "question_type": question["question_type"],
        "latency_s": round(latency, 3), "correct": correct, "answer": answer,
    }


def _run_scopes(args, questions: list[dict], haystack: dict, out: pathlib.Path, root: pathlib.Path) -> int:
    strict = args.tier == "medium" and not args.union_haystack
    mode = "medium-per-question" if strict else ("medium-union" if args.union_haystack else "small-shared")
    scopes = retrieval_corpora(questions, haystack, union=args.union_haystack)
    if not strict and any(scope != scopes[questions[0]["id"]] for scope in scopes.values()):
        raise ValueError("shared retrieval requires identical haystacks")
    ids = {q["id"] for q in questions}
    records_path = out / "records.jsonl"
    t_start = time.time()
    with _session(root) as svc:
        protocol = experiment(
            mode=mode, questions=questions, corpus=DATA_ROOT / "trajectories.jsonl", haystack=haystack,
            top_k=TOP_K, max_images=0, orchestrated=True, answerer="glm-5.3", judge="glm-5.3",
            embedding=embedding_identity(svc._embedding_service),
        )
        done = read_records(records_path, protocol, ids)
        todo = [q for q in questions if q["id"] not in done]
        if todo:
            global _PROXY
            proxy = GlmProxy()
            _PROXY = proxy
            marker = root / "seed.txt"
            reuse = (
                not strict and marker.is_file() and marker.read_text().strip() == protocol["id"]
                and bool(svc.store._functions or svc.store._facts)
            )
            trajectories = {} if reuse else load_trajectories({tid for q in todo for tid in scopes[q["id"]]})
            if not strict and not reuse:
                marker.unlink(missing_ok=True)
                _seed(svc, trajectories, scopes[todo[0]["id"]])
                marker.write_text(protocol["id"] + "\n")
            for i, question in enumerate(todo):
                try:
                    if strict and i:
                        # Never share history, working memory or feedback across
                        # distinct medium haystacks, including after a resume.
                        with tempfile.TemporaryDirectory(prefix="lme2-question-") as tmp, _session(pathlib.Path(tmp)) as isolated:
                            if embedding_identity(isolated._embedding_service) != protocol["embedding"]:
                                raise ValueError("embedding backend changed during the benchmark")
                            _seed(isolated, trajectories, scopes[question["id"]])
                            row = _answer(isolated, proxy, question)
                    else:
                        if strict:
                            _seed(svc, trajectories, scopes[question["id"]])
                        row = _answer(svc, proxy, question)
                except QuotaExhaustedError:
                    print(f"{question['id']}: quota exhausted. Resume with the same options.", flush=True)
                    return 2
                row["protocol_id"] = protocol["id"]
                with records_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{i+1}/{len(todo)} {question['id']} correct={row['correct']}", flush=True)

    all_rows = list(read_records(records_path, protocol, ids).values())
    lat = sorted(r["latency_s"] for r in all_rows)
    summary = {
        "benchmark": f"longmemeval_v2_{args.tier}", "protocol": protocol, "domain": args.domain,
        "n": len(all_rows), "accuracy": round(sum(r["correct"] for r in all_rows) / len(all_rows), 4),
        "latency_p50_s": lat[(len(lat)-1)//2], "latency_p95_s": lat[(95*len(lat)-1)//100],
        "wall_s": round(time.time() - t_start, 1),
    }
    print(json.dumps(summary, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


def main() -> int:
    _apply_runtime_env_defaults()
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--domain", choices=["web", "enterprise"], default="web")
    parser.add_argument("--tier", choices=["small", "medium"], default="small")
    parser.add_argument(
        "--union-haystack", action="store_true",
        help="Explore medium retrieval with a shared superset. This changes the benchmark protocol.",
    )
    parser.add_argument("--out", default="benchmarks/results/lme2-smoke")
    parser.add_argument("--store-dir", help="Reusable directory for shared haystacks. Isolated runs use scratch stores.")
    args = parser.parse_args()
    if args.union_haystack and args.tier != "medium":
        parser.error("--union-haystack only applies to medium")
    if args.limit < 1:
        parser.error("--limit must be positive")
    questions = load_questions(args.domain)[:args.limit]
    haystack = load_haystack(args.tier)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.store_dir and (args.tier == "small" or args.union_haystack):
        root = pathlib.Path(args.store_dir) / f"text-{args.tier}-{args.domain}"
        root.mkdir(parents=True, exist_ok=True)
        return _run_scopes(args, questions, haystack, out, root)
    with tempfile.TemporaryDirectory(prefix="lme2-") as tmp:
        return _run_scopes(args, questions, haystack, out, pathlib.Path(tmp))


if __name__ == "__main__":
    raise SystemExit(main())
