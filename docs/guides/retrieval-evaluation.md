# Choosing and measuring retrieval

Use a disposable store when comparing encoders. Run the following commands
from a source checkout with its virtual environment active. The optional
setup command downloads the selected model. Status, probes and the first
three evaluation commands below work offline once inputs are available.

## Choose a projection

Pin `MEMPLEX_EMBEDDING_MODEL=hashed` to avoid model discovery. With
`default`, the backend can change when a local model becomes available.
Check the backend recorded in each result before comparing runs.

| Preset | Dimensions | Input limit | Intended use |
| --- | ---: | ---: | --- |
| `minilm` | 384 | 256 | Small English workload |
| `bge-small-en` | 384 | 512 | English paraphrases |
| `bge-small-zh` | 512 | 512 | Chinese text |
| `e5-small` | 384 | 512 | Multilingual text with asymmetric prefixes |
| `bge-m3` | 1024 | 512 | Multilingual work with room for a larger model |

Limits describe these ONNX presets in Memplex. The BGE-M3 preset uses the
dense output of a quantized conversion. It requires about 587 MB for the
weights and tokenizer. Measure cold CLI latency as well as warm queries.

```sh
python -m pip install '.[local-onnx]'
export MEMPLEX_EMBEDDING_MODEL=local-onnx
export MEMPLEX_EMBEDDING_DIMENSION=1024
export MEMPLEX_LOCAL_ONNX_DIR="$HOME/.cache/memplex/bge-m3"
memplex embedding setup --backend local-onnx --preset bge-m3 --cache-dir "$MEMPLEX_LOCAL_ONNX_DIR"
memplex --output json embedding status --probe
```

Use a different directory for each preset. Look for verified cache
integrity, a successful query/document probe and matching dimensions.
Record `probe.space_sha256` with the store when indexing. To check an
existing deployment, set `INDEXED_SPACE` to that saved fingerprint and run

```sh
memplex --output json embedding status --previous-space-sha256 "$INDEXED_SPACE"
```

The probe compares the selected weights, tokenizer and encoding options to
the fingerprint you supply. It does not read or rewrite the database.
`unknown` means no previous fingerprint was supplied. `same_projection`
assumes that all stored rows use the recorded projection. With
`rebuild_required`, re-embed from the original inputs into a fresh index
and verify known queries before switching traffic. Equal dimensions alone
cannot establish compatibility.

### CPU and restart cost

The CPU backend uses eight intra-op threads with spinning disabled on
Apple Silicon Macs reporting at least 12 logical CPUs. Other machines keep
ONNX Runtime defaults. Set `MEMPLEX_LOCAL_ONNX_THREADS=0` to let the runtime
choose, or use 1–64 to supply an explicit budget per session and disable
spinning. Check `local_onnx_threads` in JSON status. Benchmark the expected
number of concurrent processes before increasing the budget.

Lite can reuse local ONNX document vectors across CLI runs. This costs
additional disk space and keeps sensitive derived data on disk. It is off
by default. On POSIX, create a dedicated directory under a trusted parent.

```sh
export MEMPLEX_LITE_VECTOR_CACHE_DIR="$HOME/.cache/memplex/lite-vectors"
mkdir -p -m 700 "$MEMPLEX_LITE_VECTOR_CACHE_DIR"
```

Use the same absolute path on all readers and writers for this store. A
missing directory, a symlink at the directory path or group/other access
disables caching. Each store has one replaceable `.vbin` file. Its maximum
payload is 512 MiB at eight bytes per coordinate. A changed document list,
encoder fingerprint, runtime version, batch size or thread budget causes a
miss. Cache hits still encode the query and apply access controls. To test
equivalence, compare two fresh processes with identical store contents
and access histories. Queries can update frequency and change later ranks.

Unset the variable to disable reuse. Stop the processes and remove the
dedicated cache directory when retiring a store or changing retention
policies. See [security considerations](../../SECURITY.md#local-vector-cache).

### Upgrade and rollback

* The managed E5 preset now adds `passage: ` to documents and `query: ` to
  queries, including when loading an older E5 manifest. For a store built
  without a document prefix, set `MEMPLEX_LOCAL_ONNX_DOCUMENT_PREFIX=''`
  until the rebuild. Apply the same settings to every worker.
* Lite constructs its in-process vector index from records. Restart the
  process after a model change. For PostgreSQL, create the replacement
  schema with the intended dimension and re-ingest data using the selected
  encoder. The missing-vector backfill only handles NULL embeddings.
  Keep the old store and a tested backup until validation succeeds.
* PostgreSQL migration 0011 builds nine partial hash indexes for user,
  workspace and session visibility across functions, facts and preferences.
  The transactional index builds can block writers. Test on a restored
  copy first, schedule a write window and allow extra disk space. An older
  runner that only knows migration 0010 rejects the newer ledger. Roll back
  the application and database together from the pre-upgrade backup.
  Check the number returned and recall against a full visible-row cosine
  search at several scope sizes. A full result list can still miss near
  neighbors. On pgvector 1.x, the default iterative scan can fill the list
  with distant rows. Memplex disables that default for the vector query
  and uses the exact fallback on underfilled branches. If you explicitly
  configure `hnsw.iterative_scan`, measure that setting separately.
* Trajectory identifiers now include the page URL and screenshot reference.
  Re-ingest historical trajectories into a fresh index to recover distinct
  pages. Rebuilding vectors alone cannot restore merged source evidence.
* Chroma is separately managed. If you use that adapter, provision and
  validate a compatible `chromadb` installation in its environment before
  upgrading. The locked vector and all extras no longer install it.

## Local comparisons

Use an empty output folder for each run. These examples select a fixed
offline baseline. Repeat in a fresh shell with the encoder settings above
and another output folder for a dense comparison.

```sh
export MEMPLEX_STORAGE_BACKEND=lite MEMPLEX_LLM_QUERY_ENHANCEMENT=false
export MEMPLEX_PREMISE_RESOLVE=0 MEMPLEX_EMBEDDING_MODEL=hashed
out=$(mktemp -d)
python -m benchmarks.agent_handoff --seed 17 --budget 350 --out "$out/handoff.json"
python scripts/stale_memory_eval.py --out "$out/state"
python -m benchmarks.paraphrase_eval --popqa /path/to/pop.jsonl --distractors 200 --output "$out/paraphrase.json"
```

* Handoff covers 20 directed host pairs with synthetic receipts. It
  exercises the runtime event handlers, closes the writer and reopens the
  store. Compare receipt presence, the first receipt, latency and the three
  isolation checks per query. Raw BM25 and empty context use the same
  questions. A receipt in context does not prove a host completed a task.
* For an optional maintenance comparison on Apple Silicon, install
  `mlx-lm` in the test environment and pass
  `--local-mlx /path/to/local-model` to the state script. Keep the proxy
  disabled. Report old and new source IDs separately from mentions of
  values in the returned text. Include coexisting facts as negative controls.
* Keep the PopQA file, question list and distractor count fixed. Inspect
  per-question differences, including low-overlap cases. Small synthetic
  sets are useful for regressions and do not establish general accuracy.

For LongMemEval-S, place `longmemeval_s_cleaned.json` under
`.memplex/benchmarks/data/`. Run `python scripts/product_retrieval_baseline.py`
in a clean checkout. It writes to
`benchmarks/results/product-retrieval-baseline/`. Set `MEMPLEX_PRB_LIMIT=2`
for a smoke test and unset it for a full comparison. Any-session recall
credits one supporting session. Full coverage requires every distinct
supporting session in the top 24. Neither metric scores a generated answer.

When past conversations are available as structured exports, also try
[`examples/transcript_recall.py`](../../examples/transcript_recall.py).
It keeps the user's question with the start of its reply. Run the same
queries on each import, measure the answerer's responses and track any
sessions excluded by safety checks. Changes in ingestion can change the
number of passages, so keep the context and generation budgets fixed.

### Dates in reader context

Store a source's report date separately from the day an event happened.
When a trusted application knows the question date, render an authorized
assembly with `assembly.for_question(query, budget, reference_date=day)`.
Pass a Python `datetime.date` in the user's calendar. The host adapter uses
the local date. For historical replay, use the original question date.
Omit it when unknown. The renderer can still include source dates without
guessing the current day. It gives priority to the evidence when notes
would exceed the estimated token budget. Measure which sources survive
assembly and score reader answers separately from retrieval.

For current-state checks, write two independent reports from the same
principal. Compare top-one accuracy, top-eight coverage of each source,
and a separate historical question. Repeat with a different owner, a
temporary assignment and a negated change. Keep any historical dates
associated with the original report when backfilling. An ambiguous
observation can legitimately leave both values visible. A later mention
of a different interest alone should not invalidate a previous interest.

### NanoBEIR

Download the desired [NanoBEIR datasets](https://huggingface.co/zeta-alpha-ai)
in advance. Each local dataset directory should contain `corpus/`, `queries/`
and `qrels/` with the original Parquet files, including blank abstracts.
DuckDB is required only for reading these files. For example, with the
offline settings above and `out` pointing to a fresh directory, run

```sh
uv run --with duckdb==1.5.6 python -m benchmarks.nanobeir_eval \
  /path/to/NanoNQ /path/to/NanoSciFact \
  --require-backend hashed_lexical --bm25 --output "$out/nano.json"
```

For dense retrieval, activate a verified preset, add `--extra local-onnx`
to `uv run`, require `local_onnx` and use a new output file. The runner
populates a fresh Lite store for each corpus. It records file hashes,
encoder identity, result IDs, first-query timing and warm latency.
`--bm25` adds an independent lexical baseline on the same documents.
Compare the same query order and dataset versions. Keep warm latency
separate from startup, model download and indexing time.

* `top1` and `hit` count any labeled document at rank one and within ten,
  respectively. `recall` divides the number of distinct labeled hits by
  the full number of labeled documents, even when there are more than ten.
* `ndcg` uses binary relevance at ten. A hit at rank *r* contributes
  `1 / log2(r + 1)`. The ideal ranking places up to ten labeled documents
  first. Unjudged items receive zero credit. The macro summary gives
  each dataset equal weight. Inspect individual datasets for regressions.
* Hashed retrieval discounts the overlapping hash signal in mixed pools.
  Pools containing only procedures and error records keep full weight
  because individual steps often share a goal and a page title.

### Multilingual checks

The same command accepts [NanoMIRACL](https://huggingface.co/datasets/hotchpotch/NanoMIRACL)
splits. Put the three Parquet files for a single language under their
respective folders, for example `zh/corpus/`, `zh/queries/` and `zh/qrels/`.
Pass `zh` as the dataset directory. Run each language separately before
computing the macro average. The provided `bm25` lists use the dataset
builder's tokenizer. The runner's `--bm25` flag computes a different,
local baseline. Keep the two results separate.

When testing a Lite upgrade, restart all processes accessing the store.
Use queries with two-character terms embedded inside longer passages
to check the refreshed FTS5 index. Include mixed identifiers and short
names in both functions and typed memories. The extra search terms can
increase index size and the time spent building it.

For a collection of articles with the same trust level, compare the
defaults with a second run that gives more weight to dense similarity.
Keep the document order, model, query order and other settings fixed.
For example, with the same verified E5 or BGE-M3 setup in both runs,
use the following command for the second run only.

```sh
MEMPLEX_RERANKER_WEIGHTS_RAW_RELEVANCE=0.04 \
MEMPLEX_RERANKER_WEIGHTS_SEMANTIC_SIMILARITY=0.51 \
uv run --with duckdb==1.5.6 --extra local-onnx python -m benchmarks.nanobeir_eval \
  /path/to/zh --require-backend local_onnx --output "$out/zh-dense.json"
```

These two weights retain their combined share of 0.55 and override the
automatic adjustment for lexical overlap. Record them alongside the
output. Check both top-one hits and recall on a separate query set.
Avoid carrying this setting over to mixed-trust collections, personal
history or exact code lookups without testing those workloads.

## LongMemEval-V2

Run `python scripts/run_lme_v2_mm_medium.py --self-check` for an offline
diagnostic. The full reader scripts can use a configured external provider
and incur charges. Review data permissions, credentials and budget before
running them. Keep generated contexts and screenshots private.

Under `.memplex/benchmarks/data/longmemeval-v2/`, keep
`questions.jsonl`, `trajectories.jsonl`, the selected JSON in `haystacks/`,
`question_screenshots/` and the extracted trajectory screenshots in
`web_screens/`. Preserve the relative paths from the dataset.

* Small supports `--full-web` in `scripts/run_lme_v2_mm.py`. Medium uses
  each question's own haystack by default. `--union-haystack` changes the
  available evidence and must be reported as a separate experiment.
* In a paired image experiment keep the question image and retrieved
  text identical. Vary only the additional page images. Record the
  image cap, model, token limits, per-arm cost, wins, losses and missing
  pairs. Break results down by task type.
* Reuse checkpoints only with the same protocol and inputs. Changed
  source, dataset, media or model settings can invalidate a run. Use new
  output and store paths when changing them. After interruption, resume
  with the original arguments. A partial pair still needs work.
* All three readers share instructions. The reader sees the question and
  evidence. Only the evaluator receives the reference and scoring family.
  The image runners save the full generated answers so the verdicts can
  be audited. Treat those files as sensitive.
* Report the denominator of deterministically scored questions separately
  from questions requiring a model judge. The local rubrics distinguish
  a false premise from a request for operational insight. A generic
  refusal does not establish a false premise. A correct insight with a
  contradictory claim fails. Missing answers, unknown judge families and
  invalid verdicts stay pending.
* The deterministic metrics target the [pinned upstream implementation](https://github.com/xiaowu0162/LongMemEval-V2/blob/2cc8c540bdb87fe6761629b585e727e1c4704520/evaluation/qa_eval_metrics.py).
  The binary model judge uses a local prompt and format. Report its model
  and protocol, even on a full dataset run. Comparing leaderboard scores
  requires the same reader, judge, data, budgets and timing conventions.

### Comparing repeated actions with separate observations

An identical action can occur on several pages. Keep the default
`LME2_A11Y_INDEX=observations` for page-specific recall, changing state
and live stores. Each distinct URL or screenshot can carry evidence.
Repeated actions can also crowd other results out of a small context.
For a fixed corpus, run the same command with `LME2_A11Y_INDEX=actions`
and a fresh store and output directory to measure this tradeoff. The
protocol fingerprint includes the index mode.

To build the equivalent secondary index in an application, use the same
scope and permissions as the source. Supply one serialized trajectory
step per write to a separate, disposable service. Keep the complete trace
and its screenshots available for page-level lookup.

```python
from memplex.processing.trajectory_extractor import TrajectoryActionDocument

service.write(TrajectoryActionDocument(type="text", content=step_text))
```

Matching single-step procedures in the same trajectory can share a
representative image. This can hide a later page. Do not mix both index
modes in one store. Multi-step documents retain page identity.

### Optional screenshot budget

For questions with explicit A and B alternatives on separate lines, try
omitting retrieved screenshots. The helper only reads the question text.
Always attach the user's own images separately. Retain a fixed budget
when the choices require a visual comparison.

```python
from memplex.processing.multimodal import retrieved_image_budget

budget = retrieved_image_budget(question, max_images=2)
extra_images = service.resolve_visual_attachments(
    results, max_images=budget, screenshot_root=screenshot_root
)
```

Measure this policy on held-out questions and record image count, prompt
tokens and accuracy. The benchmark's fixed text and image arms remain
separate. Report a policy that selects between those arms independently
of either fixed arm.
