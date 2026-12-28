# LongMemEval Benchmark Harness

Date: 2026-09-20
Status: approved for planning

## Goal

Measure MemCache on LongMemEval (Wu et al., ICLR 2025), the standard long-term
memory recall benchmark, using the project's existing eval machinery wherever
it fits. The immediate deliverable is a MemCache score against a naive RAG
baseline under identical conditions. The harness is designed so third-party
memory systems (Mem0, Zep, Letta, and similar) can be added later as
additional conditions and compared head to head under the same answerer and
judge; those integrations are out of scope for this spec.

## Decisions

These were settled during brainstorming and are fixed inputs to the plan:

1. **Dataset slice.** A 50-question stratified sample of LongMemEval_S,
   10 questions per ability type (single-session recall, multi-session
   reasoning, temporal reasoning, knowledge update, abstention). Sampling is
   deterministic under a fixed seed, and a larger sample must be a superset
   of a smaller one at the same seed, so a later 100-question run reuses
   every completed question. Sample size and type filters are CLI flags.
2. **Conditions.** `memcache` and `naive_rag` only, both at the existing
   1200-token retrieval cap. `full_transcript` is skipped on this benchmark
   because a LongMemEval_S haystack is roughly 115k tokens, which a local
   model cannot answer over at reasonable cost; the report states this.
   `no_memory` is skipped because the comparison of interest is between
   retrieval systems.
3. **Answerer.** `qwen3:14b` via Ollama at temperature 0, using the eval's
   existing shared prompt template. Absolute scores are therefore not
   comparable to the paper's leaderboard (frontier answerers); the report
   says so explicitly. Relative comparison between conditions remains valid
   because every condition shares the answerer.
4. **Judge.** The benchmark's official LLM-judge prompts, per question type,
   including the abstention variant, run through `qwen3:14b` at
   temperature 0 and parsed to a binary verdict. Judge noise applies equally
   to all conditions.
5. **Timestamps.** LongMemEval sessions carry real dates and the temporal
   reasoning and knowledge update types depend on them. The ingest API gains
   an optional backdating field (section "App change") so episodes carry the
   haystack's dates and recency decay operates on real time. The session
   date is also prepended to the session text so summaries and the RAG
   corpus both see it.

## Architecture

A parallel package, `evals/longmemeval/`, rather than a retrofit of
`evals/scenarios.py`. The existing scenario abstraction (anchored
improvisation, required-fact substrings, interleaved distractors, planted
goals) does not match LongMemEval's shape (per-question haystacks of fixed
transcripts, gold answers, an LLM judge). The new package reuses the
existing seams: the in-process API bootstrap from `frontend.demo_runtime`,
`MemcacheCondition` and `NaiveRagCondition` with their injected callables,
`RunRecord`, the dedicated CPU embedder, token counting from
`evals/scoring.py`, and the result-file naming convention from
`scripts/run_eval.py`.

### Components

**`evals/longmemeval/dataset.py`**
Downloads `longmemeval_s` from its Hugging Face distribution on first use and
caches it under `evals/longmemeval/data/` (gitignored). Exposes the
stratified sampler: given a seed, a per-type count, and optional type
filters, it returns question instances ordered deterministically. The
superset property is achieved by shuffling each type's question ids once
under the seed and taking a prefix.

**`evals/longmemeval/adapter.py`**
Pure conversion of one benchmark instance into the harness's shapes: an
ordered list of sessions, each with a session id, the haystack timestamp,
and the messages exactly as recorded. The date travels separately, as
`occurred_at`, because a date line in the first message was extracted as if
it were something the user had said. Also
extracts the question, gold answer, question type, and question date. No I/O
and no store access, so it is unit testable in isolation.

**`evals/longmemeval/runner.py`**
Owns every side effect, mirroring `evals/runner.py`. Per question:

1. Prefix-scoped reset of prior eval data. The reset logic is shared with
   the existing runner; the alias-release step, which is scenario specific,
   is factored so both callers use one implementation.
2. Seed each haystack session in timestamp order through the real
   `POST /memory/ingest`, passing the backdated timestamp, and build a
   `RunRecord`.
3. Measure both conditions: build context, answer with the shared template,
   judge against the gold answer, and record context tokens, retrieval
   latency, retrieval warnings, and MemCache tier usage. Condition order
   alternates per question so warm-up effects do not bias latency toward
   either condition.

Each question uses its own user id under the existing `demo-ui-eval-`
prefix, so the demo runtime's scoped-reset safety assertion continues to
hold.

**`evals/longmemeval/judge.py`**
The official judge prompt per question type, a single Ollama generation at
temperature 0, and a strict parser for the verdict. An unparseable judge
response is recorded as an error, not silently coerced to incorrect.

**`evals/longmemeval/report.py`**
Renders JSON and Markdown into `evals/results/` using the existing
fresh-path naming rule, with a `longmemeval-` filename prefix so benchmark
results never collide with the scenario eval's dated names. The report
contains: accuracy per ability type per condition, overall accuracy, mean
context tokens, mean retrieval latency, tier usage for MemCache, a failure
footer listing errored questions, and the comparability caveat from
Decisions 3 and 2.

**`scripts/run_longmemeval.py`**
CLI entry mirroring `scripts/run_eval.py`: preflight (stack health plus the
`qwen3:14b` model present), flags for sample size, seed, question types, and
output directory, a `--smoke` flag that runs 2 questions end to end, and
checkpointed persistence.

### Checkpointing and resume

Ingesting roughly 2,500 sessions is an overnight run. Per-question results
append to a JSONL checkpoint file as they complete. On start, the runner
reads the checkpoint and skips completed question ids, so a crash resumes
rather than restarts. A failed question is recorded with its error, never
dropped, and retried on resume. If Ollama stops answering, the run aborts
instead of recording every remaining question as an error. Ollama replies
made during ingest are cached on disk by request content, so a rerun after a
retrieval-only change does not pay for ingest again. The final JSON and Markdown are rendered from the checkpoint, so an
interrupted run still produces a partial report.

## App change: backdated ingestion

`POST /memory/ingest` gains an optional `occurred_at` field (ISO 8601
datetime). When present, the ingestion worker uses it for the episode's
`start_time` and `end_time` and for any other place a session timestamp is
persisted. When absent, behavior is unchanged. This is the only app change
in this project. Retrieval recency decay then measures the haystack's real
chronology, and knowledge-update questions exercise MemCache's ordering as
designed.

## Fairness rules

Carried over from the existing eval and enforced by construction:

- Both conditions are built from the same `RunRecord`, so they see identical
  ingested content. Session dates reach MemCache as `occurred_at` and
  `naive_rag` through its session headers.
- Both search with the bare question. The current date is given to the
  answering model only.
- `naive_rag` embeds with the same model MemCache uses (the dedicated CPU
  instance) and packs under the same 1200-token cap.
- The answering prompt and the judge prompt are identical across conditions.
- Condition measurement order alternates per question.

## Error handling

- A session that stores no episode is ingested again, up to three attempts.
  If it still stores nothing, the question fails, is recorded, and is retried
  on resume; other questions proceed.
- A failed retrieval, answer, or judge call is recorded on that question's
  result with the exception text.
- Preflight refuses to start when the stack or the `qwen3:14b` model is
  unavailable, with remediation printed, matching the existing runner.

## Testing

Unit tests, store-free:

- Adapter: session ordering, date-line injection, message shapes, gold
  answer and type extraction.
- Sampler: determinism under a seed, stratification counts, and the
  superset property between sample sizes.
- Judge parser: verdict extraction and the unparseable-response path.
- Report: aggregation per type and the caveat text's presence.

Integration:

- `occurred_at` plumbing: ingest a session with a backdated timestamp and
  assert the episode row carries it.
- `--smoke`: 2 questions end to end against the live stack before
  committing to the full 50.

## Out of scope

- Third-party memory system conditions (planned as follow-up work once API
  credits are available; the condition interface is the plug-in seam).
- LongMemEval_M and the oracle variant.
- API-model answering or judging.
- Any leaderboard submission.
