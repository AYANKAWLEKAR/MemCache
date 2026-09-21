"""Checkpoint round-trip, resume skipping, and run record construction."""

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
