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
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from evals.conditions import MemcacheCondition, NaiveRagCondition, RunRecord
from evals.longmemeval.adapter import LongMemEvalQuestion
from evals.longmemeval.ingest_cache import cached_ollama
from evals.longmemeval.judge import JudgeParseError, judge_answer
from evals.runner import EVAL_USER_PREFIX, _eval_embedder, reset_prefix_data
from evals.scenarios import EvalProbe, EvalSession, PlacedSession
from evals.scoring import count_tokens

logger = logging.getLogger(__name__)

ANSWER_MODEL = os.environ.get("LONGMEMEVAL_ANSWER_MODEL", "qwen3:14b")

#: Times a session is ingested before its question is failed.
SEED_ATTEMPTS = 3


class SeedingError(RuntimeError):
    """A session never became an episode, so the memory under test is partial."""


class OllamaUnavailableError(RuntimeError):
    """Ollama stopped answering, so every remaining question would fail too."""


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
    #: The context text this condition actually built and answered from, so
    #: a failure can be inspected after the fact.
    context: str = ""
    #: Count of `built.sources` by their "type" key; empty for conditions
    #: that carry no sources (naive_rag, full_transcript, no_memory).
    source_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class QuestionResult:
    question_id: str
    ability: str
    question_type: str
    question: str
    gold_answer: str
    seeded_sessions: int
    outcomes: tuple[ConditionOutcome, ...]
    #: Total `episode_facts` rows stored for this question's user after
    #: seeding. Read best-effort from Postgres; 0 when the read failed.
    facts_stored: int = 0
    #: Dataset session id of each answer session mapped to that session's
    #: stored facts in ordinal order. Read best-effort from Postgres; empty
    #: when the read failed.
    evidence_facts: dict[str, list[str]] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def is_complete(row: dict) -> bool:
    """Whether every condition ran, so resuming need not repeat the question.

    A judge error still counts: the answer was measured and only the verdict
    could not be parsed, which a retry at temperature 0 would reproduce.
    """
    outcomes = row.get("outcomes") or []
    return (
        not row.get("error")
        and bool(outcomes)
        and not any(o.get("error") for o in outcomes)
    )


def ollama_is_up() -> bool:
    from app.config import settings

    try:
        url = settings.ollama_base_url.rstrip("/") + "/api/tags"
        return httpx.get(url, timeout=10).status_code == 200
    except httpx.HTTPError:
        return False


def load_checkpoint(checkpoint_path: Path) -> list[dict]:
    """The latest row per question, in first-seen order.

    A retried question is appended again rather than rewritten in place, so
    the last row wins. A torn final line (crash mid-write) is dropped.
    """
    if not checkpoint_path.exists():
        return []
    rows: dict[str, dict] = {}
    with open(checkpoint_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Dropping torn checkpoint line")
                continue
            rows[row["question_id"]] = row
    return list(rows.values())


def _append_checkpoint(checkpoint_path: Path, result: QuestionResult) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    existing = checkpoint_path.read_bytes() if checkpoint_path.exists() else b""
    with open(checkpoint_path, "a") as f:
        if existing and not existing.endswith(b"\n"):
            f.write("\n")  # keep a torn line from swallowing this row
        f.write(json.dumps(result.to_dict()) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_benchmark(
    questions: list[LongMemEvalQuestion],
    checkpoint_path: Path,
    answer_model: str = ANSWER_MODEL,
    judge_model: str | None = None,
    progress_cb=None,
    ingest_cache: Path | None = None,
) -> list[dict]:
    """All questions, resuming past completed ones. Returns the latest rows.

    Raises `OllamaUnavailableError` when a question fails and Ollama is no
    longer answering. The failed question is retried on resume.
    """
    done = {
        r["question_id"] for r in load_checkpoint(checkpoint_path) if is_complete(r)
    }
    for index, question in enumerate(questions):
        if question.question_id in done:
            continue
        if progress_cb:
            progress_cb(index, question)
        try:
            result = _run_question(
                question, index, answer_model, judge_model, ingest_cache
            )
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
        if not is_complete(result.to_dict()) and not ollama_is_up():
            raise OllamaUnavailableError(
                f"Ollama stopped answering during {question.question_id}"
            )
    return load_checkpoint(checkpoint_path)


def _run_question(
    question: LongMemEvalQuestion,
    index: int,
    answer_model: str,
    judge_model: str | None,
    ingest_cache: Path | None = None,
) -> QuestionResult:
    from app.config import settings
    from frontend import demo_runtime as rt

    handle = rt.bootstrap()
    user_id = f"{EVAL_USER_PREFIX}lme-{question.question_id}"
    reset_prefix_data(alias_names=())

    with cached_ollama(ingest_cache, settings.ollama_base_url):
        session_ids = _seed(handle, question, user_id)
    run = _build_run_record(question, user_id, session_ids)
    facts_stored, evidence_facts = _fetch_fact_diagnostics(question, user_id)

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

    probe = _build_probe(question)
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
        facts_stored=facts_stored,
        evidence_facts=evidence_facts,
    )


def _build_probe(question: LongMemEvalQuestion) -> EvalProbe:
    """The date goes to the answering model only; searching with it adds noise."""
    return EvalProbe(
        question=f"(Current date: {question.question_date})\n{question.question}",
        required_facts=(),
        retrieval_query=question.question,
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
        source_counts: dict[str, int] = {}
        for s in built.sources:
            source_type = s.get("type", "?")
            source_counts[source_type] = source_counts.get(source_type, 0) + 1
        return ConditionOutcome(
            condition=condition.name,
            answer=answer.text,
            correct=correct,
            judge_error=judge_error,
            context_tokens=count_tokens(built.context or ""),
            latency_seconds=round(answer.seconds, 2),
            tiers_used=tiers,
            warnings=built.warnings,
            context=built.context or "",
            source_counts=source_counts,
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
    """Ingest every haystack session, oldest first, with its real date.

    Ingest answers 202 even when it then skips the session (for example
    because summarization timed out), so storage is checked after each one.
    Scoring a partial memory would count an infrastructure failure as a wrong
    answer. A skipped session is retried before the next is sent, because
    profile values resolve to whichever was written last.
    """
    session_ids = []
    for i, sess in enumerate(question.sessions):
        sid = f"{user_id}-s{i:03d}"
        session_ids.append(sid)
        for _attempt in range(SEED_ATTEMPTS):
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
            if _has_episode(sid):
                break
            logger.warning("session %s stored no episode", sid)
        else:
            raise SeedingError(
                f"{sid} stored no episode after {SEED_ATTEMPTS} attempts"
            )
    return session_ids


def _has_episode(session_id: str) -> bool:
    from app.api import services as api_services

    with api_services.get_postgres_engine().connect() as conn:
        row = conn.exec_driver_sql(
            "SELECT 1 FROM episodes WHERE session_id = %s LIMIT 1", (session_id,)
        ).fetchone()
    return row is not None


def _evidence_session_map(
    question: LongMemEvalQuestion, user_id: str
) -> dict[str, str]:
    """Harness session id -> dataset session id, for answer sessions only.

    Pure: no I/O. Harness ids follow the same convention `_seed` uses to
    ingest each session, index i in the adapted, time-sorted
    `question.sessions` becomes `f"{user_id}-s{i:03d}"`, so this stays in
    step with what was actually seeded without re-deriving order elsewhere.
    """
    answer_ids = set(question.answer_session_ids)
    return {
        f"{user_id}-s{i:03d}": sess.session_id
        for i, sess in enumerate(question.sessions)
        if sess.session_id in answer_ids
    }


def _fetch_fact_diagnostics(
    question: LongMemEvalQuestion, user_id: str
) -> tuple[int, dict[str, list[str]]]:
    """Best-effort `episode_facts` read after seeding.

    Returns the total row count for this user, and each answer session's
    stored facts in ordinal order keyed by dataset session id. Postgres is
    diagnostic here, not load-bearing, so any failure is logged and the
    defaults are returned rather than failing the question.
    """
    try:
        from app.api import services as api_services

        engine = api_services.get_postgres_engine()
        evidence_facts: dict[str, list[str]] = {}
        with engine.connect() as conn:
            (count,) = conn.exec_driver_sql(
                "SELECT COUNT(*) FROM episode_facts WHERE user_id = %s", (user_id,)
            ).fetchone()
            for harness_id, dataset_id in _evidence_session_map(
                question, user_id
            ).items():
                rows = conn.exec_driver_sql(
                    "SELECT text FROM episode_facts WHERE session_id = %s "
                    "AND user_id = %s ORDER BY ordinal",
                    (harness_id, user_id),
                ).fetchall()
                evidence_facts[dataset_id] = [text for (text,) in rows]
        return int(count), evidence_facts
    except Exception:
        logger.exception("episode_facts read failed for %s", user_id)
        return 0, {}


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
