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
        facts_stored=facts_stored,
        evidence_facts=evidence_facts,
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
