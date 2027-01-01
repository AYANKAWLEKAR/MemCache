# Episode Facts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** During ingestion, extract a list of specific facts the user stated in each session, attach them to that session's episode (Postgres rows with embeddings, plus a `facts` property on the Neo4j Episode node), and surface the facts that match a query as a dated "Relevant Facts" context section.

**Architecture:** The Celery task that already summarizes each session makes one more Ollama call over the session's user turns only (JSON output, temperature 0, pinned context). Facts are stored in a new `episode_facts` table keyed to the episode, embedded with the same MiniLM model, and set on the Episode node. Retrieval searches facts directly (same user/session scope as episodes), keeps those above a similarity floor, and renders them chronologically with their session date. Extraction is best-effort: it never fails or retries the ingest task. The LongMemEval harness records the retrieved context and the stored evidence-session facts so results can be analyzed.

**Tech Stack:** Python 3, SQLAlchemy + pgvector, Neo4j driver, Celery (eager in tests and evals), httpx to Ollama, sentence-transformers, pytest.

Background measurements (the raw results were not kept in the repository): user-turn-only extraction kept the answer in 40/54 answer-bearing sessions on qwen2.5:3b and 53/54 on qwen3:14b with `think: false`; searching extracted facts ranked every extracted answer fact in the top 5 at similarity 0.34 to 0.85; qwen2.5:3b JSON output repeated keys in 46/54 sessions, so plain `json.loads` silently drops facts.

## Global Constraints

- Run Python as `.venv/bin/python`; install with `.venv/bin/python -m pip`, never `.venv/bin/pip`.
- No em dashes or en dashes in any prose: docs, comments, docstrings, commit messages.
- Commit messages end with the trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Settings, with these exact names and defaults, in `app/config.py`:
  - `fact_extraction_enabled: bool = True`
  - `fact_extraction_model: str = "qwen2.5:3b"` (initial default; the controller sets the final default from the extraction-model bake-off in a separate one-line commit)
  - `fact_extraction_think: bool | None = None` (None: omit the Ollama `think` field; False: send `"think": false`; the controller sets it together with the model)
  - `fact_extraction_num_ctx: int = 8192`
  - `fact_extraction_num_predict: int = 1024`
  - `fact_extraction_timeout_seconds: float = 120.0`
  - `fact_extraction_max_facts: int = 40`
  - `retrieval_max_facts: int = 15`
  - `retrieval_fact_similarity_threshold: float = 0.25`
- Extraction reads ONLY `role == "user"` turns. Assistant text never reaches the extraction prompt.
- Extraction is best-effort: any failure (HTTP, timeout, parse) yields an empty fact list, logs a warning, and never raises out of `process_conversation` or triggers `self.retry`.
- Fact search uses exactly the episode scope rule: `user_id == X OR session_id == Y` when a user_id is given, else `session_id == Y`.
- With `fact_extraction_enabled=False` ingestion behaves exactly as before; with `retrieval_max_facts <= 0` retrieval behaves exactly as before.
- Fact lines render as `[YYYY-MM-DD] <fact text>` in chronological order (oldest first) after selection by similarity.
- Section title `Relevant Facts`; merge order: Recent Conversation, User Profile, Relevant Facts, Known Failures, Relevant Past Episodes, Proactive Context (or Graph Facts).
- Source type string for a fact is `"fact"` and its tier is `"L2"`.

---

### Task 1: Settings, `episode_facts` schema, and store methods

**Files:**
- Modify: `app/config.py` (add the settings listed in Global Constraints next to the retrieval and summarization settings)
- Modify: `app/db/postgres.py` (ORM model `EpisodeFact`; DDL in `ensure_l2_schema`)
- Modify: `scripts/init-postgres.sql` (same DDL)
- Modify: `app/services/postgres_store.py` (`FactSearchResult`, `insert_facts`, `get_episode_facts`, `search_facts`)
- Test: `tests/test_episode_facts_store.py` (integration, live Postgres, follow `tests/test_l2_postgres.py` fixtures and `pytestmark = pytest.mark.integration`)

**Interfaces produced:**
- `app.db.postgres.EpisodeFact` ORM model, table `episode_facts`.
- `app.services.postgres_store.FactSearchResult` frozen dataclass: `id: int, episode_id: int, session_id: str, user_id: str | None, text: str, occurred_at: datetime, distance: float`.
- `PostgresStore.insert_facts(episode_id: int, *, session_id: str, user_id: str | None, facts: Sequence[str], embeddings: Sequence[Sequence[float]], occurred_at: datetime) -> int` returns rows written. Replace semantics: deletes the episode's existing facts first, then inserts with `ordinal` 0..n-1. Raises `ValueError` if `len(facts) != len(embeddings)`.
- `PostgresStore.get_episode_facts(episode_id: int) -> list[str]` ordered by ordinal.
- `PostgresStore.search_facts(query_embedding: Sequence[float], session_id: str, limit: int = 15, user_id: str | None = None) -> list[FactSearchResult]` ordered by cosine distance ascending; `limit <= 0` returns `[]`.

DDL (in both `ensure_l2_schema` and `scripts/init-postgres.sql`, after the episodes table; `{dim}` is `settings.embedding_dimension`, 384 in the SQL file):

```sql
CREATE TABLE IF NOT EXISTS episode_facts (
    id SERIAL PRIMARY KEY,
    episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    session_id VARCHAR(255) NOT NULL,
    user_id VARCHAR(255),
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding vector({dim}) NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL,
    UNIQUE (episode_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_episode_facts_episode_id ON episode_facts (episode_id);
CREATE INDEX IF NOT EXISTS idx_episode_facts_user_id ON episode_facts (user_id);
CREATE INDEX IF NOT EXISTS idx_episode_facts_session_id ON episode_facts (session_id);
```

Also confirm (grep `ensure_l2_schema`) that every process that serves retrieval ensures the schema; if the API startup path does not call it, note that in the report rather than adding a new call site.

- [ ] Write failing integration tests: insert an episode, `insert_facts` with 3 facts and unit embeddings (use `tests.conftest.unit_embedding_384`), `get_episode_facts` returns them in order; calling `insert_facts` again with 2 facts leaves exactly those 2 (replace semantics); mismatched lengths raise `ValueError`; `search_facts` orders by distance and respects scope (a fact of another user and another session is excluded; a fact with `user_id` NULL in the queried session is included when searching with a user_id); deleting the episode deletes its facts (cascade); `limit=0` returns `[]`.
- [ ] Run them against the stack (`docker compose up -d redis postgres neo4j` if needed): `.venv/bin/python -m pytest tests/test_episode_facts_store.py -q`. Expect failures for missing code.
- [ ] Implement settings, ORM model, DDL, and store methods.
- [ ] Re-run the new tests plus `tests/test_l2_postgres.py`; all pass.
- [ ] Commit: `feat(l2): episode_facts table and store methods`.

---

### Task 2: Fact extraction module

**Files:**
- Create: `app/services/fact_extraction.py`
- Test: `tests/test_fact_extraction.py` (unit, mocked HTTP; follow `tests/test_summarization.py`)

**Interfaces produced:**
- `build_extraction_prompt(messages: list[dict[str, Any]], date_label: str) -> str | None`
- `parse_facts(raw: str, *, max_facts: int) -> list[str]`
- `extract_facts(messages: list[dict[str, Any]], *, date_label: str, settings: Settings | None = None) -> list[str]` (never raises)

Implement exactly this core (docstrings may be expanded, logic may not change without a failing test that justifies it):

```python
"""Per-session fact extraction via Ollama, over the user's turns only."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any

import httpx

from app.config import Settings
from app.config import settings as default_settings

logger = logging.getLogger(__name__)

INSTRUCTION = (
    "Above are the user's messages from one conversation dated {date}. Extract every "
    "specific fact the user states about themselves, their life, possessions, purchases, "
    "plans, people they know, preferences, numbers, amounts, dates, durations, names and "
    "places. Write each fact as one short standalone sentence in third person starting "
    "with 'The user', copying exact numbers, amounts, names and item names. Keep relative "
    "time phrases (like 'last month') exactly as written. Skip greetings, questions to "
    "the assistant, and generic requests for help that reveal no fact. Return JSON: "
    '{{"facts": ["...", ...]}}. Return {{"facts": []}} if there are none.'
)


class _Pairs(list):
    """A JSON object kept as (key, value) pairs, so repeated keys survive parsing."""


def build_extraction_prompt(messages: list[dict[str, Any]], date_label: str) -> str | None:
    turns = [
        str(m.get("content", "")).strip()
        for m in messages
        if str(m.get("role", "")) == "user"
    ]
    turns = [t for t in turns if t]
    if not turns:
        return None
    body = "\n".join(f"User: {t}" for t in turns)
    return f"{body}\n\n{INSTRUCTION.format(date=date_label)}"


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, _Pairs):
        for _key, value in node:
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


def parse_facts(raw: str, *, max_facts: int) -> list[str]:
    try:
        doc = json.loads(raw, object_pairs_hook=_Pairs)
    except (TypeError, ValueError):
        return []
    root: Any = doc
    if isinstance(doc, _Pairs):
        under_facts = [value for key, value in doc if key == "facts"]
        root = under_facts if under_facts else doc
    out: list[str] = []
    seen: set[str] = set()
    for text in _strings(root):
        fact = " ".join(text.split())
        if len(fact) < 3:
            continue
        key = fact.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(fact)
        if len(out) >= max_facts:
            break
    return out


def extract_facts(
    messages: list[dict[str, Any]],
    *,
    date_label: str,
    settings: Settings | None = None,
) -> list[str]:
    cfg = settings or default_settings
    prompt = build_extraction_prompt(messages, date_label)
    if prompt is None:
        return []
    payload: dict[str, Any] = {
        "model": cfg.fact_extraction_model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "num_ctx": cfg.fact_extraction_num_ctx,
            "num_predict": cfg.fact_extraction_num_predict,
        },
    }
    if cfg.fact_extraction_think is not None:
        payload["think"] = cfg.fact_extraction_think
    headers = {"Content-Type": "application/json"}
    if (cfg.ollama_api_key or "").strip():
        headers["Authorization"] = f"Bearer {cfg.ollama_api_key.strip()}"
    url = cfg.ollama_base_url.rstrip("/") + "/api/generate"
    try:
        with httpx.Client(timeout=cfg.fact_extraction_timeout_seconds) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            raw = resp.json().get("response") or ""
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Fact extraction failed: %s", exc)
        return []
    return parse_facts(raw, max_facts=cfg.fact_extraction_max_facts)
```

Required test cases:
- `build_extraction_prompt` keeps user turns only (an assistant turn's text is absent), drops empty turns, returns `None` for no user turns, contains `dated 2023-05-20` for that label, and ends with the instruction.
- `parse_facts('{"facts": ["The user spent $800 on a handbag.", "The user has a cat."]}', max_facts=40)` returns both, in order.
- Repeated keys: `parse_facts('{"facts": [{"user": "The user owns an Instant Pot.", "user": "The user bought an Air Fryer."}]}', max_facts=40)` returns BOTH strings.
- Whitespace normalized, duplicates removed case-insensitively, strings shorter than 3 chars dropped, `max_facts` enforced.
- Malformed JSON, empty string, and `"{}"` return `[]`.
- `extract_facts` sends `format: "json"`, `options.temperature == 0`, `options.num_ctx` and `options.num_predict` from settings, includes `"think": False` only when `fact_extraction_think=False`, omits it when None, and returns `[]` (no exception) on `httpx.HTTPError` and on a non-JSON response body.

- [ ] Write the failing tests; run `.venv/bin/python -m pytest tests/test_fact_extraction.py -q`; expect import failure.
- [ ] Implement; re-run; all pass.
- [ ] Commit: `feat(ingest): user-turn fact extraction via Ollama`.

---

### Task 3: Wire extraction into the Celery ingest task and the Episode node

**Files:**
- Modify: `app/workers/tasks.py` (`process_conversation`, `_write_l3`, new helpers)
- Modify: `app/services/neo4j_store.py` (`set_episode_facts`)
- Test: extend `tests/test_celery_tasks.py` (unit, follow its `reset_worker_globals` fixture and mocking style); add one assertion-level integration test for the Neo4j property if `tests/test_l3_neo4j.py` has a suitable live fixture.

**Interfaces consumed:** Task 1 store methods, Task 2 `extract_facts`.

**Interfaces produced:**
- `Neo4jStore.set_episode_facts(episode_id: int, facts: list[str]) -> None`: `MATCH (e:Episode {id: $episode_id}) SET e.facts = $facts`.
- `_write_l3(..., facts: list[str] | None = None)`: after `upsert_episode`, calls `set_episode_facts` when `facts` is non-empty.

Required behavior in `process_conversation`:
1. New-episode path, after a non-empty summary and after `start_time, end_time = _episode_times(meta)`: when `settings.fact_extraction_enabled`, call a helper `_extract_facts_best_effort(messages, start_time)` that calls `extract_facts(messages, date_label=start_time.strftime("%Y-%m-%d"))` and returns `[]` on ANY exception (log a warning). When disabled, facts are `[]` and `extract_facts` is not called.
2. Embed the facts with the same embedder (`normalize_embeddings=True`) in a helper that returns `[]` embeddings and clears the facts on any exception (best-effort; must not trigger `self.retry`).
3. Insert the facts inside the SAME `session_scope` transaction as `insert_episode`, via `store.insert_facts(episode_id, session_id=..., user_id=..., facts=..., embeddings=..., occurred_at=start_time)`, only when facts are non-empty.
4. Pass `facts` to `_write_l3` so the Episode node gets the property.
5. Dedup/retry path (`existing_episode_id` found): read `store.get_episode_facts(existing_episode_id)` in the existing read block and pass them to `_write_l3`. Do not call `extract_facts` again on this path.

Required test cases (mock Ollama summary, `extract_facts`, stores and driver as the existing tests do):
- Facts returned by a mocked `extract_facts` are passed to `insert_facts` with matching embedding count and `occurred_at == start_time`, and `set_episode_facts` receives them.
- `extract_facts` raising an exception still yields `status == "ok"`, no `insert_facts` call, and no retry.
- `fact_extraction_enabled=False` (monkeypatch the settings object used by tasks.py): `extract_facts` is never called.
- Dedup path: `get_episode_facts` result is forwarded to `_write_l3`; `extract_facts` is not called.
- `date_label` passed to `extract_facts` equals the `occurred_at` date when metadata carries `occurred_at`.

- [ ] Write failing tests; run `.venv/bin/python -m pytest tests/test_celery_tasks.py -q`.
- [ ] Implement; re-run the file plus `tests/test_task_worker.py tests/test_ingest_occurred_at.py` (live-stack tests there may skip or error if the stack is down; report exactly which).
- [ ] Commit: `feat(ingest): attach extracted facts to episodes`.

---

### Task 4: "Relevant Facts" retrieval section

**Files:**
- Modify: `app/services/retrieval.py` (`retrieve_context`, `_source_tier`, new `_format_fact_hits`)
- Test: extend `tests/test_retrieval.py` (unit, follow its monkeypatched fakes)
- Modify: every existing fake Postgres store used by retrieval tests (grep `search_episodes` under `tests/`) so it also provides `search_facts` returning `[]`; existing expectations must not otherwise change.

**Interfaces consumed:** Task 1 `PostgresStore.search_facts`, `FactSearchResult`.

Required behavior:
1. Compute the query embedding once. Fact retrieval runs when `settings.retrieval_max_facts > 0` and the embedding was computed, in its OWN try/except, so a fact failure never hides episodes. On failure: `overall_status = "degraded"` and warning `"Fact retrieval unavailable; returning partial context"`.
2. `search_facts(query_embedding, session_id, limit=settings.retrieval_max_facts, user_id=user_id)`; keep hits with similarity `1 - distance >= settings.retrieval_fact_similarity_threshold`.
3. `_format_fact_hits(hits)` renders kept hits sorted by `occurred_at` ascending (stable for ties) as `f"[{occurred_at:%Y-%m-%d}] {text}"`, with sources `_source("fact", fact_id=..., episode_id=..., session_id=..., similarity=round(1 - distance, 4))`.
4. `_source_tier("fact") == "L2"`.
5. Merge order exactly as in Global Constraints (Relevant Facts after User Profile, before Known Failures).

Required test cases:
- Facts above the threshold render under `Relevant Facts:` in date order even when the search returned them in a different similarity order; a fact below the threshold is excluded.
- `Relevant Facts` appears after `User Profile` and before `Relevant Past Episodes` in the context string.
- `search_facts` raising yields status `degraded`, the fact warning, and episodes still rendered.
- `retrieval_max_facts = 0` never calls `search_facts`.
- Source for a fact line has type `fact` and tier `L2`.

- [ ] Write failing tests; update existing fakes; run `.venv/bin/python -m pytest tests/test_retrieval.py tests/test_retrieval_profile.py tests/test_multi_session_recall.py tests/test_recency_ranking.py -q` (the live-stack ones may skip or error with the stack down; report which).
- [ ] Implement; re-run; all pass.
- [ ] Commit: `feat(retrieval): Relevant Facts section`.

---

### Task 5: LongMemEval harness diagnostics

**Files:**
- Modify: `evals/longmemeval/adapter.py` (`LongMemEvalQuestion.answer_session_ids: tuple[str, ...] = ()`, populated from the instance)
- Modify: `evals/longmemeval/runner.py` (record context, source counts, evidence facts)
- Test: extend `tests/test_longmemeval_adapter.py` and `tests/test_longmemeval_runner.py`

Required behavior:
1. `adapt()` fills `answer_session_ids` from `instance.get("answer_session_ids", [])` as a tuple.
2. `ConditionOutcome` gains `context: str = ""` (the built context text) and `source_counts: dict[str, int]` (count of `built.sources` by their `"type"` key; empty for conditions without sources), default empty via `field(default_factory=dict)`.
3. `QuestionResult` gains `facts_stored: int = 0` (total `episode_facts` rows for the question's user after seeding) and `evidence_facts: dict[str, list[str]]` keyed by the DATASET session id of each answer session, value = that session's stored facts in ordinal order. Default empty.
4. A pure helper `_evidence_session_map(question, user_id) -> dict[str, str]` maps harness session ids (`f"{user_id}-s{i:03d}"`, i = index in `question.sessions`) to dataset session ids, for answer sessions only. The DB read around it is best-effort: any exception logs and leaves the defaults.
5. The Markdown report and `summarize` keep working with the new fields (older checkpoint rows without them still load).

Required test cases: adapter carries `answer_session_ids`; `_evidence_session_map` maps only answer sessions and uses the adapted (time-sorted) order; `ConditionOutcome`/`QuestionResult` with the new fields round-trip through `_append_checkpoint`/`load_checkpoint`; `summarize` accepts rows lacking the new fields.

- [ ] Write failing tests; run `.venv/bin/python -m pytest tests/test_longmemeval_adapter.py tests/test_longmemeval_runner.py tests/test_longmemeval_report.py -q`.
- [ ] Implement; re-run; all pass.
- [ ] Commit: `feat(evals): record context and evidence facts in LongMemEval runs`.
