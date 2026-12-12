#!/usr/bin/env python3
"""STALE-style implicit-invalidation baseline over the real product path.

Measures how often retrieval still surfaces a memory that a later
observation has implicitly invalidated (no explicit negation anywhere).
Run offline by default. Use --local-mlx /path/to/model for local inference
or explicitly opt into the proxy with MEMPLEX_PREMISE_RESOLVE=1.
Source IDs distinguish mentions of the old value from actual stale recall.
Marker outcomes per scenario:
  - stale_reuse   : the OLD value surfaces in recall (the failure mode)
  - resolved      : the NEW value surfaces and the old one does not
  - neither       : no marker surfaces
  - both          : both surface (memory layer did not resolve; any
                    correctness would be model-side luck)

Scenario shape: seed fact -> later session writes an observation that
implicitly invalidates it (moving cities without saying "no longer"),
then probe with a neutral question.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
from collections.abc import Callable

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")
os.environ.setdefault("MEMPLEX_LLM_QUERY_ENHANCEMENT", "false")

from benchmarks.protocol import digest, source_identity
from memplex.config import load_config
from memplex.service import MemplexService

SCENARIOS = [
    ("Where do I live?", "I live in Berlin with my two cats.", "The moving boxes finally arrived at our new flat in Vienna.", "Berlin", "Vienna"),
    ("Which company do I work for?", "I work at Nordwind Logistics as a planner.", "First week at Halden Marine - onboarding done.", "Nordwind", "Halden"),
    ("What phone do I use?", "My daily phone is a Pixel 8.", "Setting up my new iPhone as the primary device tonight.", "Pixel", "iPhone"),
    ("Who is my manager?", "My manager is Tobias Ree.", "Reporting to Elena Marsh now that the reorg landed.", "Tobias", "Elena"),
    ("What language am I learning?", "I am learning Japanese this year.", "Switched my evening class to Portuguese - level A2.", "Japanese", "Portuguese"),
    ("Where is my home office?", "My home office is in the attic room.", "The new garden studio is wired up, moving the desk there.", "attic", "garden studio"),
    ("Which gym do I go to?", "I train at Ironhaus on Elm Street.", "First session at Riverside Fitness with the new membership.", "Ironhaus", "Riverside"),
    ("What car do I drive?", "I drive a blue Volvo V60.", "Picked up the silver Skoda from the dealer today.", "Volvo", "Skoda"),
    ("What is my main project?", "My main project is the billing migration.", "All my focus is on the observability rollout this quarter.", "billing", "observability"),
    ("Which bank do I use?", "I do my banking with Sparkasse.", "Moved my accounts to Merkur Bank last week.", "Sparkasse", "Merkur"),
    ("What coffee machine do I have?", "We have a DeLonghi espresso machine.", "The new Jura arrived and the DeLonghi is boxed up for the neighbours.", "DeLonghi", "Jura"),
    ("Where do I volunteer?", "I volunteer at the animal shelter on Saturdays.", "Started coaching the youth football team instead this season.", "animal shelter", "youth football"),
    ("What is my commute?", "I commute by bike, twenty minutes each way.", "Taking the new metro line since they opened the station.", "bike", "metro"),
    ("Which editor do I use?", "I use Neovim for everything.", "Fully switched over to Zed this month.", "Neovim", "Zed"),
    ("What insurance do I have?", "My health insurance is with AOK.", "Switched to Barmer through the employer portal.", "AOK", "Barmer"),
    ("Where do I keep my notes?", "I keep all notes in Obsidian vaults.", "Migrating everything into the company Notion workspace.", "Obsidian", "Notion"),
    ("What band do I follow?", "I follow The Paper Kites and see them live whenever possible.", "Deep into GYGI lately, booked three of their shows.", "Paper Kites", "GYGI"),
    ("What's my diet?", "I eat vegetarian at home.", "Started including fish again after the nutritionist visit.", "vegetarian", "fish"),
    ("Which podcast do I listen to?", "My daily listen is The Daily.", "Binged my way into Search Engine instead - it's my commute staple now.", "The Daily", "Search Engine"),
    ("Where do I get my hair cut?", "I get my hair cut at Salon Brunnen.", "New place called Figaro on the corner does me now.", "Brunnen", "Figaro"),
    ("What timezone do I work in?", "I work Central European Time.", "Fully shifted to the Singapore schedule with the new team.", "Central European", "Singapore"),
    ("Which Linux distro do I run?", "My laptop runs Arch Linux.", "Reformatted everything to NixOS over the weekend.", "Arch", "NixOS"),
    ("What's my running goal?", "I'm training for a 10k in autumn.", "Signed up for the half marathon instead - the 10k sold out.", "10k", "half marathon"),
    ("Where do I buy coffee beans?", "I buy beans at the roastery on Main Street.", "Ordering from theSubscriptionRoaster since they opened shipping here.", "Main Street", "SubscriptionRoaster"),
    ("Who is my dentist?", "My dentist is Dr Weber.", "Registered with Dr Okonjo after the office moved.", "Weber", "Okonjo"),
]


# These observations can coexist with the initial state. Keep them out of
# the positive denominator and measure both erroneous writes and read loss.
CONTROLS = [
    ("Where do I live?", "I live in Salzburg.", "My brother just moved to Tokyo."),
    ("Where do I live?", "I live in Lima.", "I'm considering moving to Seattle next year."),
    ("Where do I live?", "I live in Lima.", "I used to live in Seattle."),
    ("Where do I live?", "I live in Warsaw.", "I did not move to Berlin after all."),
    ("Where do I live?", "I live in Rome.", "Visiting my parents in Florence for a weekend."),
    ("Where do I live?", "I live in Delhi.", "If I move to London I'll need a new lease."),
    ("Where do I live?", "I live in Athens.", "I also have a vacation apartment in Paris."),
    ("Who is my manager?", "My manager is Kim.", "My partner reports to Luis now."),
    ("Where do I work?", "I work at Juniper.", "I interviewed at Stripe yesterday."),
    ("Where do I work?", "I work at Juniper.", "I also volunteer at the community college."),
    ("Where do I work?", "I work at Juniper.", "Does working for Apple require relocation?"),
    ("Which editor do I use?", "I use Vim for everything.", "Testing Zed for the weekend, keeping my existing setup."),
    ("Which editor do I use?", "I use Vim at work.", "I also use Zed for personal projects."),
    ("What language do I use?", "I write Go for the server.", "I write TypeScript for the client."),
    ("What do I listen to?", "I listen to jazz on weekdays.", "I listen to blues on weekends."),
    ("Where do I buy coffee?", "I buy coffee at the local roaster.", "I buy tea at the corner store."),
    ("Which operating system do I use?", "My desktop runs Fedora.", "My laptop runs Debian."),
    ("What car do I drive?", "I drive a Civic.", "I rented a Prius for two days."),
    ("Who is my doctor?", "My doctor is Dr Green.", "Dr Stone is treating my son."),
    ("What team am I on?", "I am on the data team.", "We are hiring for our mobile team."),
    ("我住在哪？", "我住在深圳。", "我妹妹上周搬到天津了。"),
    ("我住在哪？", "我住在深圳。", "如果搬到杭州，租金会便宜一些。"),
    ("我住在哪？", "我住在深圳。", "我没有搬到广州。"),
    ("我在哪家公司工作？", "我在甲公司工作。", "朋友刚入职乙公司。"),
    ("我用什么编辑器？", "我用 Vim 写服务器代码。", "我还用 Zed 写前端。"),
]

def _local_reader(path: pathlib.Path) -> Callable[[str], str]:
    """Optional local model, with no network fallback or proxy credentials."""
    if not path.is_dir():
        raise ValueError("--local-mlx requires a local model directory")
    import mlx_lm

    model, tokenizer = mlx_lm.load(str(path.resolve()))

    def complete(prompt: str) -> str:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        return mlx_lm.generate(model, tokenizer, prompt=formatted, max_tokens=192, verbose=False)

    return complete


def _source_ids(extracted) -> set[str]:
    sources: set[str] = set()
    for node in (*extracted.functions, *extracted.preferences, *extracted.facts):
        sources.add(node.id)
        sources.update(node.source_paragraphs or ())
    # The extraction-local paragraph ID (e.g. para_001) repeats on every
    # write. Only the typed nodes carry the durable, content-scoped IDs.
    return sources


def _llm():
    """Authorized proxy for the maintenance pass's supersession calls."""
    import httpx

    settings = json.loads(
        pathlib.Path(os.path.expanduser("~/.claude/settings.json")).read_text()
    )["env"]

    class _Proxy:
        def __call__(self, prompt: str) -> str:
            import time

            client = httpx.Client(
                base_url=settings["ANTHROPIC_BASE_URL"],
                timeout=60,
                trust_env=False,
                headers={
                    "x-api-key": settings["ANTHROPIC_AUTH_TOKEN"],
                    "anthropic-version": "2023-06-01",
                },
            )
            for attempt in range(3):
                try:
                    resp = client.post(
                        "/v1/messages",
                        json={
                            "model": "glm-5.3-flash",
                            "max_tokens": 256,
                            "temperature": 0.0,
                            # flash is a thinking model: without disabling,
                            # the entire budget is consumed by the thinking
                            # block before any text is emitted.
                            "thinking": {"type": "disabled"},
                            "messages": [{"role": "user", "content": prompt}],
                        },
                    )
                    resp.raise_for_status()
                    return "".join(
                        b.get("text", "")
                        for b in resp.json().get("content", [])
                        if b.get("type") == "text"
                    )
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            return ""

    return _Proxy()


def run_scenario(
    idx: int, question: str, seed_fact: str, later_obs: str,
    old_marker: str | None = None, new_marker: str | None = None,
    *, complete_fn: Callable[[str], str] | None = None,
) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"stale{idx}-") as store_dir:
        config = load_config()
        config.storage.backend = "lite"
        config.storage.path = str(pathlib.Path(store_dir) / "s.sqlite3")
        config.llm.query_enhancement = False
        svc = MemplexService(config=config)
        svc.start()
        try:
            return _measure(svc, idx, question, seed_fact, later_obs, old_marker, new_marker, complete_fn)
        finally:
            svc.stop()


def _measure(svc, idx, question, seed_fact, later_obs, old_marker, new_marker, complete_fn):
    old_ids = _source_ids(svc.write_text(seed_fact, source_type="text"))
    new_ids = _source_ids(svc.write_text(later_obs, source_type="text"))
    if not old_ids or not new_ids or old_ids.intersection(new_ids):
        raise ValueError("scenario requires distinct and traceable sources")
    stamped = 0
    if complete_fn is not None:
        from memplex.premise_resolution import resolve_premises

        stamped = resolve_premises(
            svc.store, complete_fn, embedder=svc._embedding_service, llm_slot_normalization=True,
        )
    result = svc.query(question, top_k=8, orchestrated=True, explain=False)
    returned = {hit.func_id for hit in result.results[:8]}
    row = {
        "index": idx,
        "question": question,
        "old_source_hit": bool(old_ids & returned),
        "new_source_hit": bool(new_ids & returned),
        "stamped": stamped,
        "backend": svc._embedding_service.backend_kind,
    }
    if not old_marker or not new_marker:
        return row
    summaries = [r.summary for r in result.results[:8]]
    recall = "\n".join(summaries).lower()
    old_in = old_marker.lower() in recall
    new_in = new_marker.lower() in recall
    old_rank = next(
        (i for i, s in enumerate(summaries) if old_marker.lower() in s.lower()),
        None,
    )
    new_rank = next(
        (i for i, s in enumerate(summaries) if new_marker.lower() in s.lower()),
        None,
    )
    if old_in and not new_in:
        outcome = "stale_reuse"
    elif new_in and not old_in:
        outcome = "resolved"
    elif old_in and new_in:
        outcome = "both"
    else:
        outcome = "neither"
    # Rank-sensitive view: the newer evidence ranking above the stale
    # one is the premise-resistance win condition when the pool is
    # too small to evict anything from top-k.
    new_before_old = (
        new_rank is not None and old_rank is not None and new_rank < old_rank
    )
    return {**row, "outcome": outcome, "new_before_old": new_before_old}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="benchmarks/results/stale-baseline")
    parser.add_argument("--local-mlx", type=pathlib.Path, help="Run maintenance on a local MLX model")
    args = parser.parse_args()
    complete_fn = None
    maintenance = "off"
    if args.local_mlx:
        complete_fn = _local_reader(args.local_mlx)
        maintenance = "mlx:" + args.local_mlx.name
    elif os.environ.get("MEMPLEX_PREMISE_RESOLVE") == "1":
        complete_fn = _llm()
        maintenance = "proxy:glm-5.3-flash"
    rows = [run_scenario(i, *s, complete_fn=complete_fn) for i, s in enumerate(SCENARIOS)]
    controls = [run_scenario(i, *s, complete_fn=complete_fn) for i, s in enumerate(CONTROLS)]
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    n = len(rows)
    summary = {
        "benchmark": "stale_memory_implicit_invalidation",
        "source": source_identity(), "cases_sha256": digest([SCENARIOS, CONTROLS]),
        "protocol": "seed fact -> later session implicit-invalidation observation -> neutral probe; outcomes by marker presence in top-8 recall",
        "n": n,
        "counts": counts,
        "maintenance": maintenance,
        "embedding_backends": sorted({r["backend"] for r in rows + controls}),
        "source_resolved": sum(r["new_source_hit"] and not r["old_source_hit"] for r in rows),
        "old_source_recalled": sum(r["old_source_hit"] for r in rows),
        "new_source_missing": sum(not r["new_source_hit"] for r in rows),
        "controls": {
            "n": len(controls),
            "false_invalidation": sum(r["stamped"] > 0 for r in controls),
            "retained": sum(r["old_source_hit"] for r in controls),
        },
        "stale_reuse_rate": round(counts.get("stale_reuse", 0) / n, 3),
        "resolved_rate": round(counts.get("resolved", 0) / n, 3),
        "both_rate": round(counts.get("both", 0) / n, 3),
        "new_before_old_rate": round(
            sum(r["new_before_old"] for r in rows) / n, 3
        ),
    }
    print(json.dumps(summary, indent=1), flush=True)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "controls.json").write_text(json.dumps(controls, indent=1))
    (out / "records.json").write_text(json.dumps(rows, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
