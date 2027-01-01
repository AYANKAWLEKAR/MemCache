# LongMemEval Benchmark Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run MemCache against a naive RAG baseline on a 50-question stratified sample of LongMemEval_S, with the benchmark's official judge prompts scored by a local model.

**Architecture:** A new `evals/longmemeval/` package (dataset download and sampling, instance adapter, per-question runner with JSONL checkpointing, official judge, report) that reuses the existing eval seams: `MemcacheCondition`, `NaiveRagCondition`, `RunRecord`, the CPU embedder, the in-process API bootstrap, and the fresh-path result naming. The single app change is an optional `occurred_at` field on `POST /memory/ingest` that backdates episode timestamps.

**Tech Stack:** Python 3.12, pytest, FastAPI in-process via `frontend.demo_runtime`, Ollama (`qwen3:14b` for answering and judging), sentence-transformers CPU embedder, tiktoken.

Spec: `docs/superpowers/specs/2026-09-20-longmemeval-benchmark-design.md`.

## Global Constraints

- Install with `.venv/bin/python -m pip`, never `.venv/bin/pip`; run tools as `.venv/bin/python -m pytest ...`.
- No em or en dashes in any prose (docs, comments, report copy).
- Conditions run at the existing 1200-token cap; do not change `MemcacheCondition` or `NaiveRagCondition`.
- Answerer and judge model default: `qwen3:14b`, temperature 0.
- Dataset file: `longmemeval_s_cleaned.json` from `https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json`, cached under `evals/longmemeval/data/` (gitignored).
- Judge prompts must match the official `evaluate_qa.py` templates verbatim.
- Result files use the `longmemeval-` stem prefix in `evals/results/` and must never overwrite earlier runs (markdown, json, or jsonl existing reserves the stem).
- Eval user ids stay under the `demo-ui-eval-` prefix.
- Commit after every task with the `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>` trailer.

---

### Task 1: Backdated ingestion (`occurred_at`)

**Files:**
- Modify: `app/api/models.py` (MemoryIngestRequest, near line 17)
- Modify: `app/api/routes.py` (ingest_memory, near line 67)
- Modify: `app/workers/tasks.py` (the `now = datetime.now(UTC)` block near line 356)
- Test: `tests/test_ingest_occurred_at.py`

**Interfaces:**
- Produces: `MemoryIngestRequest.occurred_at: datetime | None`. When present, the route serializes it to ISO 8601 into the task metadata under the key `"occurred_at"`, and the worker uses it for the episode's `start_time` and `end_time`. Absent means today's behavior (now). The Celery task signature does not change; the value rides in `metadata`, which is also persisted on the episode as provenance.

- [ ] **Step 1: Write the failing tests**

```python
"""Backdated ingestion: occurred_at flows from the API to the episode row."""

from datetime import UTC, datetime

from app.workers.tasks import _episode_times


def test_episode_times_uses_occurred_at():
    meta = {"occurred_at": "2023-05-20T02:21:00+00:00"}
    start, end = _episode_times(meta)
    assert start == end == datetime(2023, 5, 20, 2, 21, tzinfo=UTC)


def test_episode_times_defaults_to_now():
    before = datetime.now(UTC)
    start, end = _episode_times({})
    assert start == end
    assert start >= before


def test_episode_times_ignores_garbage():
    start, end = _episode_times({"occurred_at": "not-a-date"})
    assert start == end
    assert start.tzinfo is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_ingest_occurred_at.py -v`
Expected: FAIL with `ImportError: cannot import name '_episode_times'`.

- [ ] **Step 3: Implement**

In `app/api/models.py`, add to `MemoryIngestRequest`:

```python
    #: Optional real-world time of the conversation, for backdated ingestion
    #: (benchmarks replay historical sessions). Absent means "now".
    occurred_at: datetime | None = None
```

with `from datetime import datetime` added to the imports.

In `app/api/routes.py`, inside `ingest_memory` before the enqueue, merge the
field into metadata so the Celery task signature is untouched:

```python
    metadata = dict(payload.metadata or {})
    if payload.occurred_at is not None:
        metadata["occurred_at"] = payload.occurred_at.isoformat()
```

and pass `metadata or None` instead of `payload.metadata` to
`enqueue_conversation_task`.

In `app/workers/tasks.py`, add near the top-level helpers:

```python
def _episode_times(meta: dict[str, Any]) -> tuple[datetime, datetime]:
    """Episode start/end: the caller's occurred_at when parseable, else now.

    An unparseable value falls back to now rather than failing the task:
    the timestamp is auxiliary provenance, not the payload.
    """
    raw = meta.get("occurred_at")
    if isinstance(raw, str):
        try:
            when = datetime.fromisoformat(raw)
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            return when, when
        except ValueError:
            logger.warning("Ignoring unparseable occurred_at: %r", raw)
    now = datetime.now(UTC)
    return now, now
```

and replace the `now = datetime.now(UTC)` line plus the
`start_time=now, end_time=now` arguments with:

```python
    start_time, end_time = _episode_times(meta)
```

passing `start_time=start_time, end_time=end_time` to `insert_episode`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_ingest_occurred_at.py -v`
Expected: 3 passed.

- [ ] **Step 5: Run the existing suite to catch regressions**

Run: `.venv/bin/python -m pytest tests -x -q -k "not agentic"`
Expected: no new failures.

- [ ] **Step 6: Commit**

```bash
git add app/api/models.py app/api/routes.py app/workers/tasks.py tests/test_ingest_occurred_at.py
git commit -m "feat(api): optional occurred_at for backdated ingestion"
```

---

### Task 2: Shared reset and parameterized answering

**Files:**
- Modify: `evals/runner.py` (`_reset_eval_data`, near line 314)
- Modify: `evals/answering.py` (`ask`, near line 30)
- Test: existing suite only (behavior is unchanged; both edits are refactors)

**Interfaces:**
- Produces: `evals.runner.reset_prefix_data(alias_names: tuple[str, ...]) -> None`, the prefix-wide wipe with the alias release parameterized. `_reset_eval_data(scenario)` becomes a one-line wrapper calling `reset_prefix_data(scenario.alias_names)`.
- Produces: `evals.answering.ask(question: str, context: str | None, model: str = ANSWER_MODEL) -> AgentAnswer`.

- [ ] **Step 1: Refactor `_reset_eval_data`**

Rename the body to `reset_prefix_data(alias_names: tuple[str, ...]) -> None`,
replacing the one use of `scenario.alias_names` with the parameter, and keep:

```python
def _reset_eval_data(scenario: EvalScenario) -> None:
    reset_prefix_data(tuple(scenario.alias_names))
```

(docstring moves to `reset_prefix_data`).

- [ ] **Step 2: Parameterize `ask`**

Change the signature to `def ask(question: str, context: str | None, model: str = ANSWER_MODEL) -> AgentAnswer:` and use `model` in the request body instead of `ANSWER_MODEL`.

- [ ] **Step 3: Run the eval unit tests**

Run: `.venv/bin/python -m pytest tests -q -k "eval"`
Expected: all pass (pure refactor).

- [ ] **Step 4: Commit**

```bash
git add evals/runner.py evals/answering.py
git commit -m "refactor(evals): shared prefix reset and model-parameterized ask"
```

---

### Task 3: Dataset download and stratified sampler

**Files:**
- Create: `evals/longmemeval/__init__.py` (empty)
- Create: `evals/longmemeval/dataset.py`
- Modify: `.gitignore` (add `evals/longmemeval/data/`)
- Test: `tests/test_longmemeval_dataset.py`

**Interfaces:**
- Produces: `ability(instance: dict) -> str` mapping to one of `ABILITIES = ("single-session", "multi-session", "temporal-reasoning", "knowledge-update", "abstention")`; `stratified_sample(instances, per_type, seed, types=None) -> list[dict]` (deterministic, superset property); `load_dataset(path: Path | None = None) -> list[dict]` (downloads on first use).

- [ ] **Step 1: Write the failing tests**

```python
"""Sampler determinism, stratification, and the superset property."""

import pytest

from evals.longmemeval.dataset import ABILITIES, ability, stratified_sample


def _fake(qid, qtype):
    return {"question_id": qid, "question_type": qtype}


def _pool():
    instances = []
    for i in range(20):
        instances.append(_fake(f"ssu-{i}", "single-session-user"))
        instances.append(_fake(f"ms-{i}", "multi-session"))
        instances.append(_fake(f"tr-{i}", "temporal-reasoning"))
        instances.append(_fake(f"ku-{i}", "knowledge-update"))
        instances.append(_fake(f"ab-{i}_abs", "single-session-user"))
    return instances


def test_ability_mapping():
    assert ability(_fake("x", "single-session-user")) == "single-session"
    assert ability(_fake("x", "single-session-assistant")) == "single-session"
    assert ability(_fake("x", "single-session-preference")) == "single-session"
    assert ability(_fake("x", "multi-session")) == "multi-session"
    assert ability(_fake("x", "temporal-reasoning")) == "temporal-reasoning"
    assert ability(_fake("x", "knowledge-update")) == "knowledge-update"
    assert ability(_fake("x_abs", "multi-session")) == "abstention"


def test_stratified_counts_and_determinism():
    sample_a = stratified_sample(_pool(), per_type=3, seed=7)
    sample_b = stratified_sample(_pool(), per_type=3, seed=7)
    assert [i["question_id"] for i in sample_a] == [i["question_id"] for i in sample_b]
    per = {}
    for inst in sample_a:
        per[ability(inst)] = per.get(ability(inst), 0) + 1
    assert per == {a: 3 for a in ABILITIES}


def test_superset_property():
    small = {i["question_id"] for i in stratified_sample(_pool(), per_type=2, seed=7)}
    large = {i["question_id"] for i in stratified_sample(_pool(), per_type=5, seed=7)}
    assert small <= large


def test_insufficient_pool_raises():
    with pytest.raises(ValueError):
        stratified_sample(_pool(), per_type=25, seed=7)


def test_type_filter():
    sample = stratified_sample(_pool(), per_type=2, seed=7, types=["abstention"])
    assert len(sample) == 2
    assert all(ability(i) == "abstention" for i in sample)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_longmemeval_dataset.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'evals.longmemeval'`.

- [ ] **Step 3: Implement `evals/longmemeval/dataset.py`**

```python
"""LongMemEval_S download, caching, and deterministic stratified sampling.

The five reported abilities collapse the dataset's three single-session
question types into one bucket; abstention is flagged by the official
"_abs" question id convention, overriding the recorded type. Sampling
shuffles each ability's ids once under the seed and takes a prefix, so a
larger sample at the same seed is a superset of a smaller one and a
scale-up run reuses every completed question.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

DATASET_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned"
    "/resolve/main/longmemeval_s_cleaned.json"
)
DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET_PATH = DATA_DIR / "longmemeval_s_cleaned.json"

ABILITIES = (
    "single-session",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
    "abstention",
)


def ability(instance: dict) -> str:
    """The reported ability bucket for one benchmark instance."""
    if "_abs" in instance["question_id"]:
        return "abstention"
    qtype = instance["question_type"]
    if qtype.startswith("single-session"):
        return "single-session"
    return qtype


def load_dataset(path: Path | None = None) -> list[dict]:
    """Load (downloading and caching on first use) the S variant."""
    target = path or DATASET_PATH
    if not target.exists():
        _download(target)
    with open(target) as f:
        return json.load(f)


def _download(target: Path) -> None:
    import httpx

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    with httpx.stream(
        "GET", DATASET_URL, follow_redirects=True, timeout=600
    ) as resp:
        resp.raise_for_status()
        with open(partial, "wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
    partial.rename(target)


def stratified_sample(
    instances: list[dict],
    per_type: int,
    seed: int,
    types: list[str] | None = None,
) -> list[dict]:
    """`per_type` questions per ability, deterministic under `seed`."""
    unknown = sorted(set(types or ()) - set(ABILITIES))
    if unknown:
        raise ValueError(f"Unknown abilities: {unknown}; valid: {ABILITIES}")
    groups: dict[str, list[dict]] = {a: [] for a in ABILITIES}
    for inst in instances:
        groups[ability(inst)].append(inst)
    chosen: list[dict] = []
    for name in types or ABILITIES:
        pool = sorted(groups[name], key=lambda i: i["question_id"])
        random.Random(f"{seed}:{name}").shuffle(pool)
        if per_type > len(pool):
            raise ValueError(
                f"{name}: requested {per_type}, only {len(pool)} available"
            )
        chosen.extend(pool[:per_type])
    return chosen
```

Create the empty `evals/longmemeval/__init__.py` and append to `.gitignore`:

```
evals/longmemeval/data/
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_longmemeval_dataset.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add evals/longmemeval/__init__.py evals/longmemeval/dataset.py tests/test_longmemeval_dataset.py .gitignore
git commit -m "feat(evals): LongMemEval dataset loading and stratified sampling"
```

---

### Task 4: Instance adapter

**Files:**
- Create: `evals/longmemeval/adapter.py`
- Test: `tests/test_longmemeval_adapter.py`

**Interfaces:**
- Consumes: `ability` from `evals.longmemeval.dataset`.
- Produces:
  - `AdaptedSession(session_id: str, occurred_at: datetime, messages: tuple[dict, ...])`
  - `LongMemEvalQuestion(question_id, ability, question_type, question, answer, question_date, is_abstention, sessions: tuple[AdaptedSession, ...])`
  - `adapt(instance: dict) -> LongMemEvalQuestion`
  - `parse_timestamp(text: str) -> datetime` (format `%Y/%m/%d (%a) %H:%M`, UTC)

- [ ] **Step 1: Write the failing tests**

```python
"""Adapter: shapes, ordering, date lines, and empty-turn filtering."""

from datetime import UTC, datetime

from evals.longmemeval.adapter import adapt, parse_timestamp


def _instance():
    return {
        "question_id": "q1",
        "question_type": "multi-session",
        "question": "What did I adopt?",
        "answer": "a cat",
        "question_date": "2023/06/01 (Thu) 10:00",
        "haystack_session_ids": ["sess_b", "sess_a"],
        "haystack_dates": ["2023/05/25 (Thu) 09:00", "2023/05/20 (Sat) 02:21"],
        "haystack_sessions": [
            [
                {"role": "user", "content": "Later session."},
                {"role": "assistant", "content": "Noted."},
            ],
            [
                {"role": "user", "content": ""},
                {"role": "user", "content": "I adopted a cat.", "has_answer": True},
                {"role": "assistant", "content": "Congrats!"},
            ],
        ],
        "answer_session_ids": ["sess_a"],
    }


def test_parse_timestamp():
    assert parse_timestamp("2023/05/20 (Sat) 02:21") == datetime(
        2023, 5, 20, 2, 21, tzinfo=UTC
    )


def test_adapt_orders_by_time_and_prepends_date():
    q = adapt(_instance())
    assert q.question_id == "q1"
    assert q.ability == "multi-session"
    assert not q.is_abstention
    assert [s.session_id for s in q.sessions] == ["sess_a", "sess_b"]
    first = q.sessions[0]
    assert first.occurred_at == datetime(2023, 5, 20, 2, 21, tzinfo=UTC)
    assert first.messages[0]["content"].startswith(
        "[Session date: 2023/05/20 (Sat) 02:21]"
    )
    assert "I adopted a cat." in first.messages[0]["content"]


def test_adapt_drops_empty_turns():
    q = adapt(_instance())
    contents = [m["content"] for s in q.sessions for m in s.messages]
    assert all(c.strip() for c in contents)


def test_abstention_flag():
    inst = _instance()
    inst["question_id"] = "q1_abs"
    assert adapt(inst).is_abstention
    assert adapt(inst).ability == "abstention"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_longmemeval_adapter.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `evals/longmemeval/adapter.py`**

```python
"""Pure conversion of one LongMemEval instance into harness shapes.

No I/O and no store access. Sessions are sorted by their real timestamp
(the S variant ships sorted, but the contract here does not rely on it),
each session's first message gains a bracketed date line so summaries and
the RAG corpus both see the date, and empty turns are dropped because the
ingest API requires non-empty content.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from evals.longmemeval.dataset import ability

TIMESTAMP_FORMAT = "%Y/%m/%d (%a) %H:%M"


def parse_timestamp(text: str) -> datetime:
    return datetime.strptime(text, TIMESTAMP_FORMAT).replace(tzinfo=UTC)


@dataclass(frozen=True)
class AdaptedSession:
    session_id: str
    occurred_at: datetime
    messages: tuple[dict, ...]


@dataclass(frozen=True)
class LongMemEvalQuestion:
    question_id: str
    ability: str
    question_type: str
    question: str
    answer: str
    question_date: str
    is_abstention: bool
    sessions: tuple[AdaptedSession, ...]


def adapt(instance: dict) -> LongMemEvalQuestion:
    sessions = []
    triples = zip(
        instance["haystack_session_ids"],
        instance["haystack_dates"],
        instance["haystack_sessions"],
    )
    for session_id, date_text, turns in triples:
        messages = [
            {"role": t["role"], "content": t["content"]}
            for t in turns
            if (t.get("content") or "").strip()
        ]
        if not messages:
            continue
        messages[0] = {
            "role": messages[0]["role"],
            "content": f"[Session date: {date_text}]\n{messages[0]['content']}",
        }
        sessions.append(
            AdaptedSession(
                session_id=session_id,
                occurred_at=parse_timestamp(date_text),
                messages=tuple(messages),
            )
        )
    sessions.sort(key=lambda s: s.occurred_at)
    return LongMemEvalQuestion(
        question_id=instance["question_id"],
        ability=ability(instance),
        question_type=instance["question_type"],
        question=instance["question"],
        answer=instance["answer"],
        question_date=instance["question_date"],
        is_abstention="_abs" in instance["question_id"],
        sessions=tuple(sessions),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_longmemeval_adapter.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add evals/longmemeval/adapter.py tests/test_longmemeval_adapter.py
git commit -m "feat(evals): LongMemEval instance adapter"
```

---

### Task 5: Official judge

**Files:**
- Create: `evals/longmemeval/judge.py`
- Test: `tests/test_longmemeval_judge.py`

**Interfaces:**
- Produces:
  - `judge_prompt(question_type: str, abstention: bool, question: str, answer: str, response: str) -> str` (official templates verbatim)
  - `JudgeParseError(Exception)` carrying the raw judge text
  - `parse_verdict(text: str) -> bool`
  - `judge_answer(question_type, abstention, question, answer, response, model: str = JUDGE_MODEL) -> bool` (one Ollama generation at temperature 0; raises `JudgeParseError`)
  - `JUDGE_MODEL = os.environ.get("LONGMEMEVAL_JUDGE_MODEL", "qwen3:14b")`

- [ ] **Step 1: Write the failing tests**

```python
"""Judge prompt selection and verdict parsing."""

import pytest

from evals.longmemeval.judge import JudgeParseError, judge_prompt, parse_verdict


def test_prompt_selects_by_type():
    p = judge_prompt("multi-session", False, "Q", "A", "R")
    assert "contains the correct answer" in p
    assert "Question: Q" in p and "Correct Answer: A" in p and "Model Response: R" in p


def test_temporal_prompt_forgives_off_by_one():
    p = judge_prompt("temporal-reasoning", False, "Q", "A", "R")
    assert "off-by-one" in p


def test_knowledge_update_prompt():
    assert "updated answer" in judge_prompt("knowledge-update", False, "Q", "A", "R")


def test_preference_prompt_uses_rubric():
    assert "Rubric: A" in judge_prompt("single-session-preference", False, "Q", "A", "R")


def test_abstention_prompt_overrides_type():
    p = judge_prompt("multi-session", True, "Q", "A", "R")
    assert "unanswerable" in p


def test_unknown_type_raises():
    with pytest.raises(KeyError):
        judge_prompt("mystery-type", False, "Q", "A", "R")


def test_parse_verdict():
    assert parse_verdict("Yes") is True
    assert parse_verdict("yes, the response is correct") is True
    assert parse_verdict("No.") is False
    with pytest.raises(JudgeParseError):
        parse_verdict("The response is partially correct")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_longmemeval_judge.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `evals/longmemeval/judge.py`**

The four non-abstention templates and the abstention template are copied
verbatim from the official `src/evaluation/evaluate_qa.py`
(`get_anscheck_prompt`). Single-session user, single-session assistant, and
multi-session share one template.

```python
"""The benchmark's official answer-correctness judge, run locally.

Templates are verbatim from LongMemEval's evaluate_qa.py. The official
parser accepts any response containing "yes"; this parser is stricter in
one way only: a response containing neither "yes" nor "no" raises
JudgeParseError so an off-script judge is recorded as an error rather
than silently coerced to incorrect.
"""

from __future__ import annotations

import os
import re

import httpx

JUDGE_MODEL = os.environ.get("LONGMEMEVAL_JUDGE_MODEL", "qwen3:14b")
JUDGE_TIMEOUT = float(os.environ.get("LONGMEMEVAL_JUDGE_TIMEOUT", "300"))

_STANDARD = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_TEMPORAL = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_KNOWLEDGE_UPDATE = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_PREFERENCE = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_ABSTENTION = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."

_BY_TYPE = {
    "single-session-user": _STANDARD,
    "single-session-assistant": _STANDARD,
    "multi-session": _STANDARD,
    "temporal-reasoning": _TEMPORAL,
    "knowledge-update": _KNOWLEDGE_UPDATE,
    "single-session-preference": _PREFERENCE,
}


class JudgeParseError(Exception):
    """The judge produced neither yes nor no."""


def judge_prompt(
    question_type: str, abstention: bool, question: str, answer: str, response: str
) -> str:
    template = _ABSTENTION if abstention else _BY_TYPE[question_type]
    return template.format(question, answer, response)


def parse_verdict(text: str) -> bool:
    lowered = text.casefold()
    if re.search(r"\byes\b", lowered):
        return True
    if re.search(r"\bno\b", lowered):
        return False
    raise JudgeParseError(text[:200])


def judge_answer(
    question_type: str,
    abstention: bool,
    question: str,
    answer: str,
    response: str,
    model: str = JUDGE_MODEL,
) -> bool:
    from app.config import settings
    from frontend.demo_runtime import strip_think

    prompt = judge_prompt(question_type, abstention, question, answer, response)
    resp = httpx.post(
        settings.ollama_base_url.rstrip("/") + "/api/generate",
        json={
            "model": model,
            "prompt": prompt + " /no_think",
            "stream": False,
            "options": {"temperature": 0.0},
        },
        timeout=JUDGE_TIMEOUT,
    )
    resp.raise_for_status()
    return parse_verdict(strip_think((resp.json().get("response") or "").strip()))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_longmemeval_judge.py -v`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add evals/longmemeval/judge.py tests/test_longmemeval_judge.py
git commit -m "feat(evals): official LongMemEval judge via local Ollama"
```

---

### Task 6: Per-question runner with JSONL checkpointing

**Files:**
- Create: `evals/longmemeval/runner.py`
- Test: `tests/test_longmemeval_runner.py`

**Interfaces:**
- Consumes: `LongMemEvalQuestion`/`AdaptedSession` (Task 4), `judge_answer`/`JudgeParseError` (Task 5), `reset_prefix_data` and `_eval_embedder` and `EVAL_USER_PREFIX` from `evals.runner`, `ask` (Task 2), `MemcacheCondition`/`NaiveRagCondition`/`RunRecord` from `evals.conditions`, `EvalProbe`/`EvalSession`/`PlacedSession` from `evals.scenarios`.
- Produces:
  - `ConditionOutcome` dataclass: `condition, answer, correct: bool | None, judge_error: str | None, context_tokens: int, latency_seconds: float, tiers_used: tuple[str, ...], warnings: tuple[str, ...], error: str | None`
  - `QuestionResult` dataclass: `question_id, ability, question_type, question, gold_answer, seeded_sessions: int, outcomes: tuple[ConditionOutcome, ...], error: str | None`, with `to_dict()`
  - `run_benchmark(questions, checkpoint_path: Path, answer_model: str, judge_model: str, progress_cb=None) -> list[QuestionResult]`
  - `load_checkpoint(checkpoint_path: Path) -> list[dict]`
  - `ANSWER_MODEL = os.environ.get("LONGMEMEVAL_ANSWER_MODEL", "qwen3:14b")`

- [ ] **Step 1: Write the failing tests** (pure parts: checkpoint round-trip and resume skipping; the run record construction helper)

```python
"""Checkpoint round-trip, resume skipping, and run record construction."""

import json
from datetime import UTC, datetime

from evals.longmemeval.adapter import AdaptedSession, LongMemEvalQuestion
from evals.longmemeval.runner import (
    ConditionOutcome,
    QuestionResult,
    _append_checkpoint,
    _build_run_record,
    load_checkpoint,
)


def _question(qid="q1"):
    return LongMemEvalQuestion(
        question_id=qid,
        ability="multi-session",
        question_type="multi-session",
        question="What did I adopt?",
        answer="a cat",
        question_date="2023/06/01 (Thu) 10:00",
        is_abstention=False,
        sessions=(
            AdaptedSession(
                session_id="sess_a",
                occurred_at=datetime(2023, 5, 20, tzinfo=UTC),
                messages=(
                    {"role": "user", "content": "[Session date: x]\nI adopted a cat."},
                ),
            ),
        ),
    )


def _result(qid="q1"):
    return QuestionResult(
        question_id=qid,
        ability="multi-session",
        question_type="multi-session",
        question="What did I adopt?",
        gold_answer="a cat",
        seeded_sessions=1,
        outcomes=(
            ConditionOutcome(
                condition="memcache",
                answer="a cat",
                correct=True,
                judge_error=None,
                context_tokens=10,
                latency_seconds=1.0,
                tiers_used=("L2",),
                warnings=(),
                error=None,
            ),
        ),
        error=None,
    )


def test_checkpoint_round_trip(tmp_path):
    path = tmp_path / "run.jsonl"
    _append_checkpoint(path, _result("q1"))
    _append_checkpoint(path, _result("q2"))
    rows = load_checkpoint(path)
    assert [r["question_id"] for r in rows] == ["q1", "q2"]
    assert rows[0]["outcomes"][0]["condition"] == "memcache"


def test_load_checkpoint_missing_file(tmp_path):
    assert load_checkpoint(tmp_path / "absent.jsonl") == []


def test_load_checkpoint_skips_torn_last_line(tmp_path):
    path = tmp_path / "run.jsonl"
    _append_checkpoint(path, _result("q1"))
    with open(path, "a") as f:
        f.write('{"question_id": "q2", "trunc')
    rows = load_checkpoint(path)
    assert [r["question_id"] for r in rows] == ["q1"]


def test_build_run_record_shapes():
    q = _question()
    record = _build_run_record(q, "demo-ui-eval-lme-q1", ["demo-ui-eval-lme-q1-s000"])
    assert record.user_id == "demo-ui-eval-lme-q1"
    assert record.session_ids == ("demo-ui-eval-lme-q1-s000",)
    assert record.placed[0].fact_index is None
    assert record.placed[0].session.fixed_messages == q.sessions[0].messages
    assert "2023-05-20" in record.placed[0].session.label
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_longmemeval_runner.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `evals/longmemeval/runner.py`**

```python
"""Per-question orchestration: reset, seed with real timestamps, measure.

Mirrors evals.runner but at LongMemEval's grain: each question is its own
isolated user under the eval prefix, its haystack is seeded once through
the real ingest pipeline with backdated timestamps, and both capped
retrieval conditions answer from that identical state. Results stream to
a JSONL checkpoint as each question completes so an overnight run resumes
after a crash instead of restarting.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from evals.conditions import MemcacheCondition, NaiveRagCondition, RunRecord
from evals.longmemeval.adapter import LongMemEvalQuestion
from evals.longmemeval.judge import JudgeParseError, judge_answer
from evals.runner import EVAL_USER_PREFIX, _eval_embedder, reset_prefix_data
from evals.scenarios import EvalProbe, EvalSession, PlacedSession
from evals.scoring import count_tokens

logger = logging.getLogger(__name__)

ANSWER_MODEL = os.environ.get("LONGMEMEVAL_ANSWER_MODEL", "qwen3:14b")


@dataclass(frozen=True)
class ConditionOutcome:
    condition: str
    answer: str
    #: True/False from the judge; None when the judge errored or the
    #: condition itself failed.
    correct: bool | None
    judge_error: str | None
    context_tokens: int
    latency_seconds: float
    tiers_used: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class QuestionResult:
    question_id: str
    ability: str
    question_type: str
    question: str
    gold_answer: str
    seeded_sessions: int
    outcomes: tuple[ConditionOutcome, ...]
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def load_checkpoint(checkpoint_path: Path) -> list[dict]:
    """Completed rows; a torn final line (crash mid-write) is dropped."""
    if not checkpoint_path.exists():
        return []
    rows = []
    with open(checkpoint_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Dropping torn checkpoint line")
    return rows


def _append_checkpoint(checkpoint_path: Path, result: QuestionResult) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_path, "a") as f:
        f.write(json.dumps(result.to_dict()) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_benchmark(
    questions: list[LongMemEvalQuestion],
    checkpoint_path: Path,
    answer_model: str = ANSWER_MODEL,
    judge_model: str | None = None,
    progress_cb=None,
) -> list[dict]:
    """All questions, resuming past checkpointed ids. Returns all rows."""
    rows = load_checkpoint(checkpoint_path)
    done = {r["question_id"] for r in rows}
    for index, question in enumerate(questions):
        if question.question_id in done:
            continue
        if progress_cb:
            progress_cb(index, question)
        try:
            result = _run_question(question, index, answer_model, judge_model)
        except Exception as exc:
            logger.exception("question failed: %s", question.question_id)
            result = QuestionResult(
                question_id=question.question_id,
                ability=question.ability,
                question_type=question.question_type,
                question=question.question,
                gold_answer=question.answer,
                seeded_sessions=0,
                outcomes=(),
                error=f"{type(exc).__name__}: {exc}",
            )
        _append_checkpoint(checkpoint_path, result)
        rows.append(result.to_dict())
    return rows


def _run_question(
    question: LongMemEvalQuestion,
    index: int,
    answer_model: str,
    judge_model: str | None,
) -> QuestionResult:
    from frontend import demo_runtime as rt

    handle = rt.bootstrap()
    user_id = f"{EVAL_USER_PREFIX}lme-{question.question_id}"
    reset_prefix_data(alias_names=())

    session_ids = _seed(handle, question, user_id)
    run = _build_run_record(question, user_id, session_ids)

    def retrieve_fn(session_id: str, uid: str, query: str, max_tokens: int) -> dict:
        resp = handle.client.post(
            "/memory/retrieve",
            headers=handle.auth,
            json={
                "session_id": session_id,
                "user_id": uid,
                "query": query,
                "max_tokens": max_tokens,
            },
        )
        resp.raise_for_status()
        return resp.json()

    def embed_fn(texts: list[str]) -> list[list[float]]:
        return _eval_embedder().encode(texts, normalize_embeddings=True).tolist()

    conditions = [
        MemcacheCondition(retrieve_fn=retrieve_fn),
        NaiveRagCondition(embed_fn=embed_fn),
    ]
    # Alternate measurement order per question so warm-up and cache
    # effects do not bias latency toward either condition.
    shift = index % len(conditions)
    ordered = conditions[shift:] + conditions[:shift]

    probe = EvalProbe(
        question=f"(Current date: {question.question_date})\n{question.question}",
        required_facts=(),
    )
    outcomes = [
        _measure(cond, run, probe, question, answer_model, judge_model)
        for cond in ordered
    ]
    return QuestionResult(
        question_id=question.question_id,
        ability=question.ability,
        question_type=question.question_type,
        question=question.question,
        gold_answer=question.answer,
        seeded_sessions=len(session_ids),
        outcomes=tuple(outcomes),
    )


def _measure(
    condition,
    run: RunRecord,
    probe: EvalProbe,
    question: LongMemEvalQuestion,
    answer_model: str,
    judge_model: str | None,
) -> ConditionOutcome:
    from evals.answering import ask
    from evals.longmemeval import judge as judge_mod

    try:
        built = condition.build_context(run, probe, probe_index=0)
        answer = ask(probe.question, built.context, model=answer_model)
        correct: bool | None = None
        judge_error: str | None = None
        try:
            correct = judge_answer(
                question.question_type,
                question.is_abstention,
                question.question,
                question.answer,
                answer.text,
                model=judge_model or judge_mod.JUDGE_MODEL,
            )
        except JudgeParseError as exc:
            judge_error = f"unparseable verdict: {exc}"
        tiers: tuple[str, ...] = ()
        if condition.name == "memcache":
            tiers = tuple(sorted({s.get("tier", "?") for s in built.sources}))
        return ConditionOutcome(
            condition=condition.name,
            answer=answer.text,
            correct=correct,
            judge_error=judge_error,
            context_tokens=count_tokens(built.context or ""),
            latency_seconds=round(answer.seconds, 2),
            tiers_used=tiers,
            warnings=built.warnings,
        )
    except Exception as exc:
        logger.exception("condition %s failed", condition.name)
        return ConditionOutcome(
            condition=condition.name,
            answer="",
            correct=None,
            judge_error=None,
            context_tokens=0,
            latency_seconds=0.0,
            error=f"{type(exc).__name__}: {exc}",
        )


def _seed(handle, question: LongMemEvalQuestion, user_id: str) -> list[str]:
    """Ingest every haystack session, oldest first, with its real date."""
    session_ids = []
    for i, sess in enumerate(question.sessions):
        sid = f"{user_id}-s{i:03d}"
        session_ids.append(sid)
        resp = handle.client.post(
            "/memory/ingest",
            headers=handle.auth,
            json={
                "session_id": sid,
                "user_id": user_id,
                "messages": list(sess.messages),
                "occurred_at": sess.occurred_at.isoformat(),
            },
        )
        assert resp.status_code == 202, resp.text
    return session_ids


def _build_run_record(
    question: LongMemEvalQuestion, user_id: str, session_ids: list[str]
) -> RunRecord:
    placed, realized = [], []
    for sess in question.sessions:
        label = f"session on {sess.occurred_at.date().isoformat()}"
        placed.append(
            PlacedSession(
                session=EvalSession(label=label, fixed_messages=sess.messages),
                fact_index=None,
            )
        )
        realized.append(sess.messages)
    return RunRecord(
        user_id=user_id,
        placed=tuple(placed),
        realized_messages=tuple(realized),
        session_ids=tuple(session_ids),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_longmemeval_runner.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add evals/longmemeval/runner.py tests/test_longmemeval_runner.py
git commit -m "feat(evals): LongMemEval per-question runner with JSONL checkpointing"
```

---

### Task 7: Report

**Files:**
- Create: `evals/longmemeval/report.py`
- Test: `tests/test_longmemeval_report.py`

**Interfaces:**
- Consumes: checkpoint row dicts (the `QuestionResult.to_dict()` shape from Task 6).
- Produces: `render_markdown(rows: list[dict], title: str) -> str` and `summarize(rows: list[dict]) -> dict` (the aggregation used by both the markdown and the JSON summary).

- [ ] **Step 1: Write the failing tests**

```python
"""Aggregation per ability per condition, and the report's required copy."""

from evals.longmemeval.report import render_markdown, summarize


def _row(qid, ability, correct_mem, correct_rag, error=None):
    outcomes = []
    for cond, correct in (("memcache", correct_mem), ("naive_rag", correct_rag)):
        outcomes.append(
            {
                "condition": cond,
                "answer": "x",
                "correct": correct,
                "judge_error": "unparseable" if correct is None and not error else None,
                "context_tokens": 100,
                "latency_seconds": 2.0,
                "tiers_used": ["L2"] if cond == "memcache" else [],
                "warnings": [],
                "error": None,
            }
        )
    return {
        "question_id": qid,
        "ability": ability,
        "question_type": ability,
        "question": "q",
        "gold_answer": "a",
        "seeded_sessions": 3,
        "outcomes": [] if error else outcomes,
        "error": error,
    }


def test_summarize_accuracy_per_ability():
    rows = [
        _row("q1", "multi-session", True, False),
        _row("q2", "multi-session", False, False),
        _row("q3", "abstention", True, True),
    ]
    s = summarize(rows)
    ms = s["by_ability"]["multi-session"]
    assert ms["memcache"]["accuracy"] == 0.5
    assert ms["memcache"]["judged"] == 2
    assert s["overall"]["memcache"]["accuracy"] == 2 / 3
    assert s["overall"]["naive_rag"]["accuracy"] == 1 / 3


def test_summarize_excludes_unjudged_from_accuracy():
    rows = [_row("q1", "multi-session", True, None)]
    s = summarize(rows)
    assert s["overall"]["naive_rag"]["judged"] == 0
    assert s["overall"]["naive_rag"]["judge_errors"] == 1


def test_render_markdown_contains_caveat_and_failures():
    rows = [
        _row("q1", "multi-session", True, False),
        _row("q9", "abstention", None, None, error="RuntimeError: boom"),
    ]
    md = render_markdown(rows, "LongMemEval, test")
    assert "not comparable to the paper's leaderboard" in md
    assert "q9" in md and "RuntimeError: boom" in md
    assert "memcache" in md and "naive_rag" in md
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_longmemeval_report.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `evals/longmemeval/report.py`**

```python
"""Aggregation and Markdown rendering for a LongMemEval run.

Accuracy is over judged outcomes only; judge errors and condition errors
are counted separately and surfaced, never folded into incorrect. The
report carries the comparability caveat required by the design spec.
"""

from __future__ import annotations

from evals.longmemeval.dataset import ABILITIES

CONDITIONS = ("memcache", "naive_rag")

CAVEAT = (
    "Scores are from a 50-question stratified sample answered and judged "
    "by a local qwen3:14b model, so absolute numbers are not comparable "
    "to the paper's leaderboard (frontier answerers, full 500 questions). "
    "The relative comparison between conditions is the measurement. "
    "full_transcript is omitted because a LongMemEval_S haystack is "
    "roughly 115k tokens, beyond reasonable local answering; no_memory is "
    "omitted because the comparison of interest is between retrieval "
    "systems. Third-party memory systems can be added later as further "
    "conditions under this same answerer and judge."
)


def summarize(rows: list[dict]) -> dict:
    def bucket() -> dict:
        return {
            c: {
                "judged": 0,
                "correct": 0,
                "judge_errors": 0,
                "errors": 0,
                "tokens": [],
                "latencies": [],
            }
            for c in CONDITIONS
        }

    by_ability = {a: bucket() for a in ABILITIES}
    failed_questions = []
    for row in rows:
        if row.get("error"):
            failed_questions.append((row["question_id"], row["error"]))
            continue
        for outcome in row["outcomes"]:
            stats = by_ability[row["ability"]].get(outcome["condition"])
            if stats is None:
                continue
            if outcome.get("error"):
                stats["errors"] += 1
                continue
            stats["tokens"].append(outcome["context_tokens"])
            stats["latencies"].append(outcome["latency_seconds"])
            if outcome["correct"] is None:
                stats["judge_errors"] += 1
            else:
                stats["judged"] += 1
                stats["correct"] += int(outcome["correct"])

    def finalize(stats: dict) -> dict:
        judged = stats["judged"]
        return {
            "judged": judged,
            "accuracy": stats["correct"] / judged if judged else None,
            "judge_errors": stats["judge_errors"],
            "errors": stats["errors"],
            "mean_context_tokens": (
                sum(stats["tokens"]) / len(stats["tokens"]) if stats["tokens"] else None
            ),
            "mean_latency_seconds": (
                sum(stats["latencies"]) / len(stats["latencies"])
                if stats["latencies"]
                else None
            ),
        }

    finalized = {
        a: {c: finalize(s) for c, s in buckets.items()}
        for a, buckets in by_ability.items()
    }
    overall = {}
    for c in CONDITIONS:
        merged = {
            "judged": sum(by_ability[a][c]["judged"] for a in ABILITIES),
            "correct": sum(by_ability[a][c]["correct"] for a in ABILITIES),
            "judge_errors": sum(by_ability[a][c]["judge_errors"] for a in ABILITIES),
            "errors": sum(by_ability[a][c]["errors"] for a in ABILITIES),
            "tokens": [t for a in ABILITIES for t in by_ability[a][c]["tokens"]],
            "latencies": [
                v for a in ABILITIES for v in by_ability[a][c]["latencies"]
            ],
        }
        overall[c] = finalize(merged)
    return {
        "by_ability": finalized,
        "overall": overall,
        "failed_questions": failed_questions,
        "n_questions": len(rows),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.0f}%"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def render_markdown(rows: list[dict], title: str) -> str:
    s = summarize(rows)
    lines = [f"# {title}", "", CAVEAT, ""]
    lines.append("## Accuracy by ability")
    lines.append("")
    lines.append("| Ability | " + " | ".join(CONDITIONS) + " |")
    lines.append("|---|" + "---|" * len(CONDITIONS))
    for a in ABILITIES:
        cells = [
            f"{_pct(s['by_ability'][a][c]['accuracy'])} "
            f"(n={s['by_ability'][a][c]['judged']})"
            for c in CONDITIONS
        ]
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    cells = [
        f"{_pct(s['overall'][c]['accuracy'])} (n={s['overall'][c]['judged']})"
        for c in CONDITIONS
    ]
    lines.append("| **overall** | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Cost")
    lines.append("")
    lines.append("| Condition | mean context tokens | mean answer latency (s) |")
    lines.append("|---|---|---|")
    for c in CONDITIONS:
        o = s["overall"][c]
        latency = o["mean_latency_seconds"]
        lines.append(
            f"| {c} | {_num(o['mean_context_tokens'])} | "
            f"{'n/a' if latency is None else f'{latency:.1f}'} |"
        )
    lines.append("")
    judge_errors = sum(s["overall"][c]["judge_errors"] for c in CONDITIONS)
    cond_errors = sum(s["overall"][c]["errors"] for c in CONDITIONS)
    if judge_errors or cond_errors or s["failed_questions"]:
        lines.append("## Failures")
        lines.append("")
        if judge_errors:
            lines.append(f"- Judge errors (excluded from accuracy): {judge_errors}")
        if cond_errors:
            lines.append(f"- Condition errors: {cond_errors}")
        for qid, err in s["failed_questions"]:
            lines.append(f"- {qid}: {err}")
        lines.append("")
    return "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_longmemeval_report.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add evals/longmemeval/report.py tests/test_longmemeval_report.py
git commit -m "feat(evals): LongMemEval aggregation and report rendering"
```

---

### Task 8: CLI entry point

**Files:**
- Create: `scripts/run_longmemeval.py`
- Test: manual smoke in Task 9 (the CLI is orchestration glue over tested parts)

**Interfaces:**
- Consumes: everything above, plus `preflight` and `utcnow_stamp` from `evals.runner` and the `_fresh_path` pattern from `scripts/run_eval.py` (extended to reserve stems on `.jsonl` too).

- [ ] **Step 1: Implement `scripts/run_longmemeval.py`**

```python
"""Run the LongMemEval benchmark and write a dated report.

Usage (stack + Ollama with qwen3:14b required):

    .venv/bin/python scripts/run_longmemeval.py                  # 10 per ability
    .venv/bin/python scripts/run_longmemeval.py --smoke          # 2 questions
    .venv/bin/python scripts/run_longmemeval.py --resume evals/results/longmemeval-2026-09-21.jsonl

Design: docs/superpowers/specs/2026-09-20-longmemeval-benchmark-design.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402

from evals.longmemeval.adapter import adapt  # noqa: E402
from evals.longmemeval.dataset import ABILITIES, load_dataset, stratified_sample  # noqa: E402
from evals.longmemeval.report import render_markdown, summarize  # noqa: E402
from evals.longmemeval.runner import ANSWER_MODEL, run_benchmark  # noqa: E402
from evals.longmemeval.judge import JUDGE_MODEL  # noqa: E402
from evals.runner import preflight, utcnow_stamp  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-type", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--types", nargs="*", default=None,
                        help=f"ability filter, from {ABILITIES}")
    parser.add_argument("--out-dir", default="evals/results")
    parser.add_argument("--smoke", action="store_true",
                        help="run only the first 2 sampled questions")
    parser.add_argument("--resume", default=None,
                        help="existing .jsonl checkpoint to continue")
    args = parser.parse_args()

    problems = preflight()
    if problems:
        print("The benchmark needs the full stack. Unhealthy dependencies:")
        for p in problems:
            print(f"  - {p}")
        print("\nRemediation:")
        print("  docker compose up -d redis postgres neo4j")
        print("  ollama pull qwen2.5:3b && ollama pull qwen3:14b")
        return 1
    missing = _missing_models({ANSWER_MODEL, JUDGE_MODEL})
    if missing:
        print(f"Missing Ollama models: {missing}. Run: ollama pull qwen3:14b")
        return 1

    instances = load_dataset()
    sample = stratified_sample(instances, args.per_type, args.seed, args.types)
    questions = [adapt(i) for i in sample]
    if args.smoke:
        questions = questions[:2]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        checkpoint = Path(args.resume)
        stem = checkpoint.stem
    else:
        base = f"longmemeval-{utcnow_stamp()}"
        stem = _fresh_stem(out_dir, base)
        checkpoint = out_dir / f"{stem}.jsonl"
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"

    total = len(questions)

    def progress(index: int, question) -> None:
        print(f"[{index + 1}/{total}] {question.question_id} "
              f"({question.ability}, {len(question.sessions)} sessions)")

    interrupted = False
    rows: list[dict] = []
    try:
        rows = run_benchmark(questions, checkpoint, progress_cb=progress)
    except KeyboardInterrupt:
        from evals.longmemeval.runner import load_checkpoint

        interrupted = True
        rows = load_checkpoint(checkpoint)
    finally:
        if rows:
            suffix = " (interrupted, partial)" if interrupted else ""
            title = f"LongMemEval_S, {utcnow_stamp()}{suffix}"
            md_path.write_text(render_markdown(rows, title))
            json_path.write_text(json.dumps(
                {"summary": summarize(rows), "results": rows}, indent=2
            ))
    print(f"\nReport: {md_path}\nRaw results: {json_path}\nCheckpoint: {checkpoint}")
    if interrupted:
        print(f"Interrupted after {len(rows)}/{total} questions; resume with:")
        print(f"  .venv/bin/python scripts/run_longmemeval.py --resume {checkpoint}")
    failed = sum(1 for r in rows if r.get("error"))
    if failed:
        print(f"WARNING: {failed} failed question(s), see the report.")
    return 130 if interrupted else 0


def _missing_models(wanted: set[str]) -> set[str]:
    from app.config import settings

    try:
        resp = httpx.get(
            settings.ollama_base_url.rstrip("/") + "/api/tags", timeout=10
        )
        resp.raise_for_status()
        have = {m["name"] for m in resp.json().get("models", [])}
    except Exception as exc:
        return {f"(could not list models: {exc})"}
    return {w for w in wanted if w not in have and f"{w}:latest" not in have}


def _fresh_stem(out_dir: Path, base: str) -> str:
    """A stem is taken if ANY of md/json/jsonl exists (crash orphans jsonl)."""

    def taken(stem: str) -> bool:
        return any(
            (out_dir / f"{stem}.{e}").exists() for e in ("md", "json", "jsonl")
        )

    stem, n = base, 2
    while taken(stem):
        stem = f"{base}-{n}"
        n += 1
    return stem


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Syntax and import check**

Run: `.venv/bin/python -c "import scripts.run_longmemeval"`
Expected: no error (the module only defines functions at import time).

- [ ] **Step 3: Commit**

```bash
git add scripts/run_longmemeval.py
git commit -m "feat(evals): LongMemEval CLI with resume and preflight"
```

---

### Task 9: Integration verification

**Files:**
- Test: `tests/test_longmemeval_integration.py` (marked to require the stack)

**Interfaces:**
- Consumes: the full stack (Redis, Postgres, Neo4j, Ollama) via `frontend.demo_runtime.bootstrap`.

- [ ] **Step 1: Write the occurred_at integration test**

Follow the marker convention used by existing stack-dependent tests in
`tests/` (inspect how `tests/agentic/` or similar gate on the stack; reuse
that marker or skip mechanism):

```python
"""occurred_at plumbing against the live stack."""

import time
from datetime import UTC, datetime

import pytest

from evals.runner import EVAL_USER_PREFIX, preflight, reset_prefix_data


@pytest.mark.skipif(bool(preflight()), reason="full stack required")
def test_ingest_occurred_at_lands_on_episode():
    from frontend import demo_runtime as rt

    handle = rt.bootstrap()
    reset_prefix_data(alias_names=())
    user_id = f"{EVAL_USER_PREFIX}occurred-at-test"
    when = datetime(2023, 5, 20, 2, 21, tzinfo=UTC)
    resp = handle.client.post(
        "/memory/ingest",
        headers=handle.auth,
        json={
            "session_id": f"{user_id}-s000",
            "user_id": user_id,
            "messages": [
                {"role": "user", "content": "I adopted a cat named Miso."},
                {"role": "assistant", "content": "Congratulations on Miso!"},
            ],
            "occurred_at": when.isoformat(),
        },
    )
    assert resp.status_code == 202, resp.text

    from app.api import services as api_services

    deadline = time.monotonic() + 120
    row = None
    while time.monotonic() < deadline and row is None:
        with api_services.get_postgres_engine().connect() as conn:
            row = conn.exec_driver_sql(
                "SELECT start_time, end_time FROM episodes WHERE session_id = %s",
                (f"{user_id}-s000",),
            ).fetchone()
        if row is None:
            time.sleep(1)
    assert row is not None, "episode never appeared"
    assert row[0] == when and row[1] == when
```

- [ ] **Step 2: Run it against the live stack**

Run: `docker compose up -d redis postgres neo4j` (if not already running), then
`.venv/bin/python -m pytest tests/test_longmemeval_integration.py -v`
Expected: PASS (or SKIP with the stack down; a skip means bring the stack up
and rerun, not proceed).

- [ ] **Step 3: Smoke the full pipeline**

Run: `.venv/bin/python scripts/run_longmemeval.py --smoke`
Expected: dataset downloads on first use; 2 questions seed, answer, judge;
`evals/results/longmemeval-<date>.md`, `.json`, and `.jsonl` appear; the
markdown has both conditions with judged outcomes.

- [ ] **Step 4: Verify resume**

Interrupt a fresh `--smoke` run (Ctrl-C after question 1 completes), then:
`.venv/bin/python scripts/run_longmemeval.py --smoke --resume evals/results/longmemeval-<date>-2.jsonl`
Expected: question 1 is skipped, question 2 runs, the report covers both.

- [ ] **Step 5: Commit**

```bash
git add tests/test_longmemeval_integration.py
git commit -m "test(evals): LongMemEval integration coverage for occurred_at and smoke"
```

---

### Task 10: Full 50-question run

- [ ] **Step 1: Launch**

Run: `.venv/bin/python scripts/run_longmemeval.py` (background, multi-hour).

- [ ] **Step 2: On completion, review the report**

Check `evals/results/longmemeval-<date>.md`: judged counts near 50 per
condition, failure footer empty or explained, caveat present.

- [ ] **Step 3: Commit results**

```bash
git add evals/results/longmemeval-*.md evals/results/longmemeval-*.json evals/results/longmemeval-*.jsonl
git commit -m "docs: LongMemEval stage results, memcache vs naive RAG"
```
