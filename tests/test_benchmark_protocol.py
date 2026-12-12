"""Results with incompatible inputs must not share a score or retrieval cache."""
import json
from types import SimpleNamespace

import pytest


def test_protocol_records_the_action_index_mode(tmp_path, monkeypatch):
    from benchmarks.protocol import experiment

    source = tmp_path / "corpus"
    source.write_text("data")
    options = {
        "mode": "small", "questions": [{"id": "a"}], "corpus": source, "haystack": {"a": ["b"]},
        "top_k": 12, "max_images": 2, "orchestrated": True, "answerer": "reader", "judge": "judge",
    }
    monkeypatch.delenv("LME2_A11Y_INDEX", raising=False)
    baseline = experiment(**options)
    assert baseline["trajectory_index"] == "observations"
    monkeypatch.setenv("LME2_A11Y_INDEX", "actions")
    projected = experiment(**options)
    assert projected["trajectory_index"] == "actions"
    assert baseline["id"] != projected["id"]
    monkeypatch.setenv("LME2_A11Y_INDEX", "action")
    with pytest.raises(ValueError, match="LME2_A11Y_INDEX"):
        experiment(**options)


def test_source_fingerprint_covers_sql_and_dictionaries(tmp_path, monkeypatch):
    from benchmarks import protocol

    monkeypatch.setattr(protocol, "_ROOT", tmp_path)
    for item in ("storage/migrations/0011.sql", "core/dictionaries/base_terms.yaml"):
        asset = tmp_path / "memplex" / item
        asset.parent.mkdir(parents=True, exist_ok=True)
        asset.write_text("original")
        original = protocol.source_identity()
        asset.write_text("updated")
        assert original["sha256"] != protocol.source_identity()["sha256"]


def test_projection_runtime_changes_invalidate_resume_without_changing_space(tmp_path):
    from benchmarks.protocol import embedding_identity

    path = tmp_path / "weights.onnx"
    path.write_bytes(b"model")
    encoder = SimpleNamespace(model_path=str(path), intra_op_threads=3)
    service = SimpleNamespace(
        backend_kind="local_onnx", dimension=384, model="local-onnx", _embedder=encoder, batch_size=16,
    )
    first = embedding_identity(service)
    encoder.intra_op_threads = 8
    second = embedding_identity(service)
    service.batch_size = 32
    third = embedding_identity(service)
    assert first != second != third
    assert first["space_sha256"] == second["space_sha256"] == third["space_sha256"]


def test_resume_tracks_fusion_and_scheduler_settings_without_credentials(tmp_path, monkeypatch):
    from benchmarks import protocol

    monkeypatch.setattr(protocol, "_ROOT", tmp_path)
    corpus = tmp_path / "corpus"
    corpus.write_text("one")

    def spec():
        return protocol.experiment(
            mode="small-web", questions=[{"id": "one"}], corpus=corpus, haystack={"one": ["a"]},
            top_k=12, max_images=2, orchestrated=True, answerer="reader", judge="judge",
        )

    original = spec()
    monkeypatch.setenv("MEMPLEX_EMBEDDING_API_KEY", "not-a-real-key")
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_DIR", str(tmp_path))
    assert spec() == original
    for setting in (
        "MEMPLEX_FTS_FIELD_WEIGHTS", "MEMPLEX_SPARSE_LEG", "MEMPLEX_PARAGRAPH_FUSION",
        "MEMPLEX_TRUST_PENALTY", "MEMPLEX_RAW_PARAGRAPH_LAYER", "MEMPLEX_LOCAL_ONNX_THREADS",
    ):
        with monkeypatch.context() as patch:
            patch.setenv(setting, "variant")
            assert spec()["id"] != original["id"], setting


def test_run_protocol_pins_corpus_model_budget_metric_and_source(tmp_path):
    from benchmarks.lme_v2_scoring import METRIC_VERSION
    from benchmarks.protocol import experiment, read_records

    corpus = tmp_path / "trajectories.jsonl"
    corpus.write_text("one")
    spec = {
        "mode": "small-web", "questions": [{"id": "one", "question": "where"}],
        "corpus": corpus, "haystack": {"one": ["a", "b"]}, "top_k": 12, "max_images": 2,
        "orchestrated": True, "answerer": "reader", "judge": "judge",
    }
    original = experiment(**spec)
    assert original["metric"] == METRIC_VERSION
    assert len(original["source"]["sha256"]) == 64
    assert original == experiment(**spec)
    path = tmp_path / "records.jsonl"
    row = {"id": "one", "protocol_id": original["id"], "correct": True}
    path.write_text(json.dumps(row) + "\n")
    assert read_records(path, original, {"one"}) == {"one": row}
    for change in (
        {"max_images": 3}, {"top_k": 16}, {"answerer": "other"}, {"judge": "other"},
        {"questions": [{"id": "one", "question": "when"}]}, {"haystack": {"one": ["b"]}},
        {"orchestrated": False},
    ):
        with pytest.raises(ValueError, match="incompatible"):
            read_records(path, experiment(**{**spec, **change}), {"one"})
    corpus.write_text("two")
    with pytest.raises(ValueError, match="incompatible"):
        read_records(path, experiment(**spec), {"one"})


def test_reader_rejects_ambiguous_or_unversioned_samples(tmp_path):
    from benchmarks.protocol import read_records

    path = tmp_path / "existing.jsonl"
    for lines in (
        [{"id": "one"}],
        [{"id": "two", "protocol_id": "p"}],
        [{"id": "one", "protocol_id": "p"}] * 2,
    ):
        text = "\n".join(map(json.dumps, lines))
        path.write_text(text)
        with pytest.raises(ValueError):
            read_records(path, {"id": "p"}, {"one"})
        assert path.read_text() == text


def test_runtime_records_the_effective_embedding_and_checked_model(tmp_path):
    from benchmarks.protocol import embedding_identity

    path = tmp_path / "weights.onnx"
    path.write_bytes(b"weights")
    service = SimpleNamespace(
        backend_kind="local_onnx", dimension=1024, model=f"local-onnx:{path}",
        _embedder=SimpleNamespace(model_path=str(path)),
    )
    state = embedding_identity(service)
    assert state["backend"] == "local_onnx" and state["dimension"] == 1024
    assert str(tmp_path) not in json.dumps(state)
    path.write_bytes(b"other model")
    assert embedding_identity(service) != state


def test_partly_cached_image_slice_binds_each_question(tmp_path):
    from scripts.run_lme_v2_mm import _retrieve_jobs

    class Service:
        def query(self, prompt, **_kwargs):
            assert prompt == "second"
            return SimpleNamespace(results=[])

    first = {"id": "x", "stratum": "vn", "context": "original", "images": [], "latency_s": 0}
    questions = {"x": {"id": "x", "question": "first"}, "y": {"id": "y", "question": "second"}}
    path = tmp_path / "cached.jsonl"
    jobs = _retrieve_jobs(
        Service(), [("x", "vn"), ("y", "tr")], questions, {}, {"x": first},
        str(path), False, 2, protocol_id="run-a",
    )
    assert [job["question"] for job in jobs] == list(questions.values())
    assert jobs[0]["context"] == "original"
    assert json.loads(path.read_text())["protocol_id"] == "run-a"


def test_zero_image_budget_never_decodes_the_first_image(monkeypatch):
    from scripts import run_lme_v2_mm as small
    from scripts import run_lme_v2_mm_medium as medium

    def unexpected(*_args, **_kwargs):
        pytest.fail("zero budget must skip loading images")

    monkeypatch.setattr(small, "load_image_b64", unexpected)
    monkeypatch.setattr(medium, "load_image_b64", unexpected)
    hits = [SimpleNamespace(visual_refs=["screenshots/t/123.png"], summary="body")]
    assert small._images_for_results(hits, {}, 0) == []
    assert medium.images_for_summaries(["body"], {}, 0, visual_refs_per_hit=[hits[0].visual_refs]) == []


def test_medium_uses_each_questions_actual_haystack_unless_explicit_union():
    from scripts.run_lme_v2 import retrieval_corpora

    questions = [{"id": "q1", "domain": "web"}, {"id": "q2", "domain": "web"}]
    sets = {"q1": ["one", "two"], "q2": ["two", "three"]}
    assert retrieval_corpora(questions, sets, union=False) == sets
    assert retrieval_corpora(questions, sets, union=True) == {
        "q1": ["one", "three", "two"], "q2": ["one", "three", "two"],
    }


def test_text_medium_end_to_end_uses_disjoint_scopes_resumes_and_rejects_drift(tmp_path, monkeypatch):
    import sys

    from scripts import run_lme_v2 as runner

    out = tmp_path / "results"
    root = tmp_path / "lme"
    (root / "haystacks").mkdir(parents=True)
    questions = [
        {"id": tid, "domain": "web", "question_type": "procedure",
         "question": "What is the approval code?", "answer": code, "eval_function": "norm_phrase_set_match"}
        for tid, code in (("q1", "PLUM"), ("q2", "PEAR"))
    ]
    trajectories = [
        {"id": row["id"], "environment": "web", "goal": "Approval code " + row["answer"],
         "states": [{"url": "https://desk.local/approval", "action": "open",
                     "accessibility_tree": "heading 'Approval code " + row["answer"] + "'"}]}
        for row in questions
    ]
    (root / "questions.jsonl").write_text("\n".join(map(json.dumps, questions)))
    (root / "trajectories.jsonl").write_text("\n".join(map(json.dumps, trajectories)))
    (root / "haystacks/lme_v2_medium.json").write_text('{"q1":["q1"],"q2":["q2"]}')
    prompts = []

    class Reader:
        def complete_answer(self, prompt):
            prompts.append(prompt)
            return "PLUM" if "PLUM" in prompt else "PEAR"

    monkeypatch.setattr(runner, "DATA_ROOT", root)
    monkeypatch.setattr(runner, "GlmProxy", Reader)
    monkeypatch.setattr(runner, "_PROXY", None)
    monkeypatch.setenv("MEMPLEX_EMBEDDING_MODEL", "default")
    monkeypatch.setenv("MEMPLEX_AUTO_DENSE_DISABLE", "1")
    monkeypatch.setenv("MEMPLEX_EMBEDDING_DIMENSION", "384")
    monkeypatch.setattr(sys, "argv", ["run", "--tier", "medium", "--out", str(out)])
    assert runner.main() == 0
    assert len(prompts) == 2
    assert "PLUM" in prompts[0] and "PEAR" not in prompts[0]
    assert "PEAR" in prompts[1] and "PLUM" not in prompts[1]
    report = json.loads((out / "summary.json").read_text())
    assert report["accuracy"] == 1 and report["protocol"]["mode"] == "medium-per-question"
    assert runner.main() == 0
    assert len(prompts) == 2
    monkeypatch.setattr(runner, "TOP_K", 8)
    with pytest.raises(ValueError, match="incompatible"):
        runner.main()
    assert len(prompts) == 2


@pytest.mark.parametrize("tier", ["small", "medium"])
def test_paired_runs_scope_images_to_the_question_and_retry_only_incomplete_pairs(tmp_path, monkeypatch, tier):
    import sys

    from scripts import run_lme_v2_mm as small
    from scripts import run_lme_v2_mm_medium as medium

    runner = medium if tier == "medium" else small
    root = tmp_path / "dataset"
    out = tmp_path / "records"
    (root / "haystacks").mkdir(parents=True)
    (root / "question_screenshots").mkdir()
    shot = root / "question_screenshots/q1.png"
    shot.write_bytes(medium._png_1x1())
    qs = [
        {"id": key, "domain": "web", "question_type": "procedure", "question": key + " approval?",
         "eval_function": "norm_phrase_set_match", "answer": code,
         "image": "question_screenshots/q1.png" if key == "q1" else None}
        for key, code in [("q1", "PEAR"), ("q2", "PLUM")]
    ]
    trajs = [
        {"id": q["id"], "goal": "Approval " + q["answer"], "environment": "web",
         "states": [{"action": "open", "url": "https://desk.example/forms",
                     "accessibility_tree": "heading 'Approval " + q["answer"] + "'"}]}
        for q in qs
    ]
    (root / "trajectories.jsonl").write_text("\n".join(map(json.dumps, trajs)))
    (root / "questions.jsonl").write_text("\n".join(map(json.dumps, qs)))
    haystack = {k: [k] if tier == "medium" else ["q1", "q2"] for k in ("q1", "q2")}
    (root / f"haystacks/lme_v2_{tier}.json").write_text(json.dumps(haystack))
    calls = []

    class Reader:
        def complete_vision(self, prompt, images, **kw):
            calls.append((prompt, len(images)))
            return "PEAR"

        def complete(self, prompt, **kwargs):
            calls.append((prompt, 0))
            return "" if len(calls) < 5 else "PLUM"

    monkeypatch.setattr(runner, "DATA_ROOT", root)
    monkeypatch.setattr(runner, "WEB_SCREENS", root / "web_screens")
    monkeypatch.setattr(runner, "GlmProxy", Reader)
    monkeypatch.setattr(runner, "_PROXY", None)
    monkeypatch.setenv("MEMPLEX_EMBEDDING_MODEL", "default")
    monkeypatch.setenv("MEMPLEX_AUTO_DENSE_DISABLE", "1")
    monkeypatch.setenv("MEMPLEX_EMBEDDING_DIMENSION", "384")
    extra = ["--full-web"] if tier == "small" else []
    monkeypatch.setattr(sys, "argv", ["cli", "--out", str(out), "--store-dir", str(tmp_path / "scratch"),
                                     "--concurrency", "1", "--max-images", "0", *extra])
    assert runner.main() == 1
    assert [n for _, n in calls] == [1, 1, 0, 0]
    assert calls[0][0] == calls[1][0] and calls[2][0] == calls[3][0]
    assert len((out / "records.jsonl").read_text().splitlines()) == 1
    assert json.loads((out / "summary.json").read_text())["missing"] == 1
    if tier == "medium":
        assert "PEAR" in calls[0][0] and "PLUM" not in calls[0][0]
        assert "PLUM" in calls[3][0] and "PEAR" not in calls[3][0]
    assert runner.main() == 0 and len(calls) == 6
    assert runner.main() == 0 and len(calls) == 6
    summary = json.loads((out / "summary.json").read_text())
    assert summary["missing"] == 0 and summary["text_arm"]["accuracy"] == 1
    if tier == "medium":
        assert "per-question" in summary["protocol"]["mode"] and "union" not in summary["design"]
    shot.write_bytes(shot.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="incompatible"):
        runner.main()
    assert len(calls) == 6
