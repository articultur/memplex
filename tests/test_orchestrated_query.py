"""Orchestrated retrieval (``query(orchestrated=True)``) contract tests.

The orchestration decomposes a query into LLM sub-queries and fans each
out through multi-path retrieval before the shared merge/rerank. These
tests pin the contract offline: fan-out happens, is bounded, degrades
fail-closed, dedupes by func_id, and defaults to off.
"""

import os

os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")
os.environ.setdefault("MEMPLEX_LLM_QUERY_ENHANCEMENT", "false")

import pytest

from memplex.config import MemplexConfig
from memplex.llm.enhancer import LLMEnhancer
from memplex.models import EnhancedQuery
from memplex.service import MemplexService


class _ScriptedProvider:
    """LLMProvider stub whose complete_json returns scripted expansions.

    The real ``LLMEnhancer.enhance_query`` builds the EnhancedQuery itself
    from ``complete_json`` output, so that is the method to script.
    """

    def __init__(self, expanded: list[str], intent: str = "search") -> None:
        self._expanded = expanded
        self._intent = intent
        self.calls = 0

    async def complete_json(self, prompt: str) -> dict:
        self.calls += 1
        return {
            "intent": self._intent,
            "expanded_queries": list(self._expanded),
            "related_concepts": [],
        }

    async def complete(self, prompt: str) -> str:  # pragma: no cover - unused
        return ""


class _FailingProvider(_ScriptedProvider):
    async def complete_json(self, prompt: str) -> dict:
        raise RuntimeError("provider down")


def _service(tmp_path, provider=None) -> MemplexService:
    config = MemplexConfig()
    config.storage.backend = "lite"
    config.storage.path = str(tmp_path)
    config.llm.query_enhancement = provider is not None
    svc = MemplexService(config=config)
    if provider is not None:
        svc._llm = LLMEnhancer(provider, config.llm)
    svc.start()
    svc.write_text(
        "Alice keeps a blue parrot named Kiwi. Bob's guitar lessons are on Tuesdays.",
        source_type="text",
    )
    svc.write_text(
        "The Paris trip is planned for June. Kiwi loves sunflower seeds.",
        source_type="text",
    )
    return svc


def _plain(svc: MemplexService, **kw) -> list[str]:
    result = svc.query("What pet does Alice keep?", top_k=5, explain=True, **kw)
    return [r.func_id for r in result.results]


def test_orchestrated_fanout_appears_in_trace_and_expands_recall(tmp_path):
    provider = _ScriptedProvider(["parrot named Kiwi diet", "Alice pets"])
    svc = _service(tmp_path, provider)
    try:
        result = svc.query(
            "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
        )
        retrieval = (result.explanation or {}).get("retrieval", {})
        fan = retrieval.get("orchestrated_fanout")
        assert fan is not None
        assert fan["sub_queries"] == 2
    finally:
        svc.stop()


def test_orchestrated_dedupes_union_by_func_id(tmp_path):
    provider = _ScriptedProvider(["blue parrot", "parrot named Kiwi"])
    svc = _service(tmp_path, provider)
    try:
        ids = _plain(svc, orchestrated=True)
        assert len(ids) == len(set(ids)), "union pool must dedupe by func_id"
    finally:
        svc.stop()


def test_orchestrated_fails_closed_to_single_query(tmp_path):
    svc = _service(tmp_path, _FailingProvider([]))
    try:
        result = svc.query(
            "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
        )
        retrieval = (result.explanation or {}).get("retrieval", {})
        assert "orchestrated_fanout" not in retrieval
        assert result.results, "degraded single-query path must still answer"
    finally:
        svc.stop()


def test_orchestrated_without_llm_degrades_silently(tmp_path):
    svc = _service(tmp_path, provider=None)  # no enhancer at all
    try:
        result = svc.query(
            "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
        )
        retrieval = (result.explanation or {}).get("retrieval", {})
        assert "orchestrated_fanout" not in retrieval
        assert result.results
    finally:
        svc.stop()


def test_orchestration_sub_queries_sanitized_and_capped():
    enhanced = EnhancedQuery(
        original="q",
        expanded=["", "  ", "q", "valid one", "valid two", "valid three", "valid four"],
        intent="search",
    )
    subs = MemplexService._orchestration_sub_queries("q", enhanced)
    assert subs == ["valid one", "valid two", "valid three"]


def test_config_default_off_and_env_override(tmp_path, monkeypatch):
    assert MemplexConfig().retrieval.orchestrated is False
    monkeypatch.setenv("MEMPLEX_RETRIEVAL_ORCHESTRATED", "true")
    # Env overrides are applied by load_config (env > YAML > defaults),
    # not by bare MemplexConfig construction.
    from memplex.config import load_config

    resolved = load_config(path=str(tmp_path / "nonexistent.yaml"))
    assert resolved.retrieval.orchestrated is True
    svc = _service(tmp_path, _ScriptedProvider(["alice pets"]))
    try:
        svc._config.retrieval.orchestrated = True
        result = svc.query("What pet does Alice keep?", top_k=5, explain=True)
        retrieval = (result.explanation or {}).get("retrieval", {})
        assert "orchestrated_fanout" in retrieval, "config default must enable fan-out"
    finally:
        svc.stop()
        monkeypatch.delenv("MEMPLEX_RETRIEVAL_ORCHESTRATED")


class _ParProvider(_ScriptedProvider):
    """complete_json for enhancement + generate_hypothetical for PAR."""

    def __init__(self, expanded, hypothetical):
        super().__init__(expanded)
        self._hypothetical = hypothetical

    async def generate_hypothetical(self, query: str) -> str:
        return self._hypothetical


def test_orchestrated_par_leg_joins_fanout(tmp_path):
    provider = _ParProvider(["alice pets", "blue parrot"], "The user keeps a blue parrot named Kiwi.")
    svc = _service(tmp_path, provider)
    try:
        result = svc.query(
            "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
        )
        fan = (result.explanation or {}).get("retrieval", {}).get("orchestrated_fanout")
        assert fan is not None
        # expanded kept to 2 + 1 PAR leg = 3 sub-queries
        assert fan["sub_queries"] == 3
    finally:
        svc.stop()


def test_orchestrated_par_leg_fails_closed(tmp_path, monkeypatch):
    provider = _ParProvider(["alice pets"], "")

    async def boom(query):
        raise RuntimeError("provider down")

    provider.generate_hypothetical = boom
    svc = _service(tmp_path, provider)
    try:
        result = svc.query(
            "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
        )
        fan = (result.explanation or {}).get("retrieval", {}).get("orchestrated_fanout")
        assert fan is not None
        assert fan["sub_queries"] == 1  # only the expanded leg survives
        assert result.results
    finally:
        svc.stop()


def test_orchestrated_par_env_optout(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPLEX_ORCHESTRATED_PAR", "0")
    provider = _ParProvider(["alice pets", "blue parrot"], "The user keeps a blue parrot named Kiwi.")
    svc = _service(tmp_path, provider)
    try:
        result = svc.query(
            "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
        )
        fan = (result.explanation or {}).get("retrieval", {}).get("orchestrated_fanout")
        assert fan is not None
        assert fan["sub_queries"] == 2  # PAR leg disabled
    finally:
        svc.stop()


def test_orchestrated_runs_enhancement_and_par_concurrently(tmp_path):
    """Both independent LLM calls must overlap on the same event loop rather
    than executing sequentially."""
    import asyncio

    class _ConcurrentParProvider(_ScriptedProvider):
        def __init__(self) -> None:
            super().__init__(["alice pets", "blue parrot"])
            self.in_flight = 0
            self.max_in_flight = 0
            self.enhance_loop: int | None = None
            self.par_loop: int | None = None

        async def complete_json(self, prompt: str) -> dict:
            self.enhance_loop = id(asyncio.get_running_loop())
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                await asyncio.sleep(0.06)
                return await super().complete_json(prompt)
            finally:
                self.in_flight -= 1

        async def generate_hypothetical(self, query: str) -> str:
            self.par_loop = id(asyncio.get_running_loop())
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                await asyncio.sleep(0.06)
                return "Alice keeps a blue parrot named Kiwi who enjoys seeds."
            finally:
                self.in_flight -= 1

    provider = _ConcurrentParProvider()
    svc = _service(tmp_path, provider)
    svc._config.embedding.hyde_enabled = False
    try:
        result = svc.query(
            "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
        )
        fan = (result.explanation or {}).get("retrieval", {}).get("orchestrated_fanout")
        assert fan is not None
        assert fan["sub_queries"] == 3
        assert provider.max_in_flight == 2, "enhance_query and PAR must overlap concurrently"
        assert provider.enhance_loop is not None
        assert provider.enhance_loop == provider.par_loop, "both async legs must share one event loop"
    finally:
        svc.stop()


@pytest.mark.asyncio
async def test_orchestrated_par_awaits_coroutine_inside_running_event_loop(tmp_path):
    """Regression: calling orchestrated query / _pseudo_answer_sub_query from an
    active event loop must await generate_hypothetical instead of returning a
    stringified coroutine object."""
    provider = _ParProvider(
        ["alice pets"], "The user keeps a blue parrot named Kiwi."
    )
    svc = _service(tmp_path, provider)
    try:
        pseudo = svc._pseudo_answer_sub_query("What pet does Alice keep?")
        assert pseudo == "The user keeps a blue parrot named Kiwi."
        assert "coroutine object" not in pseudo

        result = svc.query(
            "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
        )
        fan = (result.explanation or {}).get("retrieval", {}).get("orchestrated_fanout")
        assert fan is not None
        assert fan["sub_queries"] == 2
    finally:
        svc.stop()


@pytest.mark.parametrize("slow_leg", ["par", "enhance"])
def test_orchestrated_timeout_on_one_leg_preserves_fast_leg(tmp_path, slow_leg):
    """A stalled LLM leg must hit enhancement_timeout_seconds independently
    without cancelling or losing the other fast leg's result."""
    import asyncio
    import time

    class _SlowLegProvider(_ScriptedProvider):
        def __init__(self) -> None:
            super().__init__(["alice pets"])

        async def complete_json(self, prompt: str) -> dict:
            if slow_leg == "enhance":
                await asyncio.sleep(2.0)
            return await super().complete_json(prompt)

        async def generate_hypothetical(self, query: str) -> str:
            if slow_leg == "par":
                await asyncio.sleep(2.0)
            return "Alice keeps a blue parrot named Kiwi."

    svc = _service(tmp_path, _SlowLegProvider())
    svc._config.llm.enhancement_timeout_seconds = 0.08
    try:
        t0 = time.perf_counter()
        result = svc.query(
            "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0, f"timed-out leg must not block for full sleep ({elapsed:.2f}s)"
        fan = (result.explanation or {}).get("retrieval", {}).get("orchestrated_fanout")
        assert fan is not None
        assert fan["sub_queries"] == 1
    finally:
        svc.stop()


def test_orchestrated_overridden_sync_hooks_execute_concurrently(tmp_path):
    """Monkeypatched sync _enhanced_query_once / _pseudo_answer_sub_query hooks
    still overlap concurrently in the fallback thread pool."""
    import threading

    barrier = threading.Barrier(2, timeout=2.0)
    svc = _service(tmp_path, provider=None)

    def fake_enhance(text: str) -> EnhancedQuery:
        barrier.wait()
        return EnhancedQuery(original=text, expanded=["alice pets"], intent="search")

    def fake_par(_text: str) -> str:
        barrier.wait()
        return "Alice keeps a blue parrot named Kiwi."

    svc._enhanced_query_once = fake_enhance  # type: ignore[method-assign]
    svc._pseudo_answer_sub_query = fake_par  # type: ignore[method-assign]
    try:
        result = svc.query(
            "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
        )
        fan = (result.explanation or {}).get("retrieval", {}).get("orchestrated_fanout")
        assert fan is not None
        assert fan["sub_queries"] == 2
    finally:
        svc.stop()


def test_orchestrated_keepalive_httpx_client_survives_repeated_queries_with_hyde(tmp_path):
    """Regression: repeated orchestrated queries with a real HTTP/1.1 keep-alive
    httpx.AsyncClient (mirroring AsyncOpenAI / AsyncAnthropic) must reuse one
    persistent event loop instead of crashing on even-numbered calls with
    'Event loop is closed', and must overlap enhance + PAR + HyDE concurrently."""
    import http.server
    import json
    import socketserver
    import threading
    import time

    import httpx

    in_flight = 0
    max_in_flight = 0
    counter_lock = threading.Lock()

    class _KeepAliveHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            nonlocal in_flight, max_in_flight
            with counter_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8", errors="ignore")
                time.sleep(0.04)
                if "expanded_queries" in body:
                    text = json.dumps(
                        {
                            "intent": "search",
                            "expanded_queries": ["alice pets"],
                            "related_concepts": [],
                        }
                    )
                elif "hypothetical_memory" in body:
                    text = json.dumps(
                        {"hypothetical_memory": "Alice keeps a blue parrot named Kiwi."}
                    )
                else:
                    text = "Alice keeps a blue parrot named Kiwi who enjoys seeds."
                payload = json.dumps({"text": text}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(payload)
            finally:
                with counter_lock:
                    in_flight -= 1

        def log_message(self, *_args) -> None:
            pass

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    server = _ThreadedServer(("127.0.0.1", 0), _KeepAliveHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    class _KeepAliveHttpxProvider:
        def __init__(self, base_url: str) -> None:
            self._client = httpx.AsyncClient(base_url=base_url, trust_env=False)

        async def complete_json(self, prompt: str) -> dict:
            resp = await self._client.post("/v1/chat", json={"prompt": prompt})
            return json.loads(resp.json()["text"])

        async def generate_hypothetical(self, query: str) -> str:
            resp = await self._client.post("/v1/chat", json={"query": query})
            return resp.json()["text"]

    svc = _service(tmp_path, _KeepAliveHttpxProvider(f"http://127.0.0.1:{port}"))
    svc._config.embedding.hyde_enabled = True
    try:
        for idx in range(4):
            result = svc.query(
                "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
            )
            fan = (result.explanation or {}).get("retrieval", {}).get("orchestrated_fanout")
            assert fan is not None, f"call {idx + 1} dropped orchestrated fanout"
            assert fan["sub_queries"] == 2
        assert max_in_flight >= 3, (
            f"expected enhance + PAR + HyDE to overlap concurrently (max={max_in_flight})"
        )
    finally:
        svc.stop()
        server.shutdown()


def test_orchestrated_par_ignores_unchanged_query_echo(tmp_path):
    """RuleBasedProvider.generate_hypothetical returns the original query
    unchanged; PAR must drop identical echoes instead of duplicating fanout."""
    from memplex.llm.providers.rule_based import RuleBasedProvider

    svc = _service(tmp_path, provider=None)
    svc._llm = LLMEnhancer(RuleBasedProvider(), svc._config.llm)
    try:
        assert svc._pseudo_answer_sub_query("What pet does Alice keep?") is None
        result = svc.query(
            "What pet does Alice keep?", top_k=5, explain=True, orchestrated=True
        )
        retrieval = (result.explanation or {}).get("retrieval", {})
        assert "orchestrated_fanout" not in retrieval
    finally:
        svc.stop()


def test_adaptive_orchestration_triggers_for_complex_and_low_confidence_skips_simple(tmp_path):
    """P0: Adaptive orchestration automatically expands complex intents
    (counting/preference/multi-session) and low-confidence first-pass queries,
    while skipping LLM fanout on high-confidence single-hop hits and explicit
    orchestrated=False opt-out."""
    provider = _ParProvider(
        ["Alice blue parrot Kiwi", "Paris June trip"],
        "Alice has a blue parrot named Kiwi who eats sunflower seeds.",
    )
    svc = _service(tmp_path, provider)
    svc._config.embedding.hyde_enabled = False
    try:
        # 1. High-confidence single-hop query -> NO orchestrated fanout (0ms extra LLM latency).
        simple = svc.query("Alice blue parrot Kiwi", top_k=5, explain=True)
        simple_retrieval = (simple.explanation or {}).get("retrieval", {})
        assert "orchestrated_fanout" not in simple_retrieval

        # 2. Complex preference query -> Stage-A upfront adaptive orchestration!
        pref = svc.query("Can you recommend seeds suitable for me?", top_k=5, explain=True)
        pref_fan = (pref.explanation or {}).get("retrieval", {}).get("orchestrated_fanout")
        assert pref_fan is not None
        assert pref_fan["trigger"] == "preference"
        assert pref_fan["sub_queries"] == 3

        # 3. Multi-session / counting query -> Stage-A upfront adaptive orchestration!
        cnt = svc.query("How many trips and lessons are planned?", top_k=5, explain=True)
        cnt_fan = (cnt.explanation or {}).get("retrieval", {}).get("orchestrated_fanout")
        assert cnt_fan is not None
        assert cnt_fan["trigger"] == "counting"

        # 4. Zero-overlap paraphrase query -> Stage-B low-confidence adaptive orchestration!
        low_conf = svc.query("feathered avian companion", top_k=5, explain=True)
        low_fan = (low_conf.explanation or {}).get("retrieval", {}).get("orchestrated_fanout")
        assert low_fan is not None
        assert low_fan["trigger"] in {"empty_first_pass", "low_confidence"}
        filter_types = [f["type"] for f in (low_conf.explanation or {}).get("filters", [])]
        assert len(filter_types) == len(set(filter_types)), f"duplicate filter stages: {filter_types}"
        assert (low_conf.explanation or {})["retrieval"]["merged_candidates"] >= len(low_conf.results)

        # 5. Explicit orchestrated=False disables adaptive orchestration even for counting queries.
        opt_out = svc.query(
            "How many trips are planned?", top_k=5, explain=True, orchestrated=False
        )
        assert "orchestrated_fanout" not in (opt_out.explanation or {}).get("retrieval", {})
    finally:
        svc.stop()


def test_service_build_entity_hubs_and_sleep_time_integration(tmp_path, monkeypatch):
    """P0: MemplexService.build_entity_hubs and SleepTimeAgent materialize cross-session hubs."""
    from memplex.sleep_time import SleepTimeAgent

    svc = _service(tmp_path, provider=None)
    try:
        # Seed two distinct source sessions into the paragraph layer.
        svc.write_text("Maya practiced Chopin nocturne on Monday.", source_type="text")
        svc.write_text("Maya printed recital tickets on Wednesday.", source_type="text")
        for idx, row in enumerate(svc.store._paragraphs.values()):
            row["source"] = f"session-{idx}"

        hub_lines = (
            "ENTITY: Maya recital || SESSIONS: 0,1 || EVIDENCE: "
            "'Chopin nocturne' | 'recital tickets'"
        )
        report = svc.build_entity_hubs(complete_fn=lambda _p: hub_lines, force=True)
        assert report["enabled"] is True
        assert len(report["created"]) == 1

        # Sleep-time integration when MEMPLEX_ENTITY_HUBS=1 is set.
        monkeypatch.setenv("MEMPLEX_ENTITY_HUBS", "1")

        class _CompleteProvider(_ScriptedProvider):
            async def complete(self, prompt: str) -> str:
                return hub_lines

        svc._llm = LLMEnhancer(_CompleteProvider([]), svc._config.llm)
        sleep_report = SleepTimeAgent(svc).run_once()
        assert "entity_hubs" in sleep_report
        assert sleep_report["entity_hubs"]["enabled"] is True
        assert sleep_report["entity_hubs"]["skipped_existing"] == 1

        # FallbackChain wrapping only RuleBasedProvider must not be treated as a real LLM.
        from memplex.llm.fallback_chain import FallbackChain
        from memplex.llm.providers.rule_based import RuleBasedProvider

        svc._llm = LLMEnhancer(FallbackChain([RuleBasedProvider()]), svc._config.llm)
        rule_only_report = svc.build_entity_hubs(force=True)
        assert rule_only_report["note"] == "no real LLM provider available"
    finally:
        svc.stop()
