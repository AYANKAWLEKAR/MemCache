"""Checkpoint round-trip, resume skipping, and run record construction."""

import uuid
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest

from evals.longmemeval import runner
from evals.longmemeval.adapter import AdaptedSession, LongMemEvalQuestion
from evals.longmemeval.runner import (
    ConditionOutcome,
    QuestionResult,
    _append_checkpoint,
    _build_run_record,
    _evidence_session_map,
    _fetch_fact_diagnostics,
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


def test_condition_outcome_and_question_result_new_fields_default_empty():
    outcome = ConditionOutcome(
        condition="memcache",
        answer="x",
        correct=True,
        judge_error=None,
        context_tokens=1,
        latency_seconds=0.1,
    )
    assert outcome.context == ""
    assert outcome.source_counts == {}
    result = QuestionResult(
        question_id="q1",
        ability="multi-session",
        question_type="multi-session",
        question="q",
        gold_answer="g",
        seeded_sessions=1,
        outcomes=(outcome,),
    )
    assert result.facts_stored == 0
    assert result.evidence_facts == {}


def test_checkpoint_round_trip_carries_context_and_evidence_facts(tmp_path):
    path = tmp_path / "run.jsonl"
    outcome = ConditionOutcome(
        condition="memcache",
        answer="a cat",
        correct=True,
        judge_error=None,
        context_tokens=10,
        latency_seconds=1.0,
        tiers_used=("L2",),
        warnings=(),
        error=None,
        context="fact: adopted a cat",
        source_counts={"fact": 2, "episode": 1},
    )
    result = QuestionResult(
        question_id="q1",
        ability="multi-session",
        question_type="multi-session",
        question="What did I adopt?",
        gold_answer="a cat",
        seeded_sessions=1,
        outcomes=(outcome,),
        facts_stored=3,
        evidence_facts={"sess_a": ["fact one", "fact two"]},
    )
    _append_checkpoint(path, result)
    rows = load_checkpoint(path)
    assert rows[0]["facts_stored"] == 3
    assert rows[0]["evidence_facts"] == {"sess_a": ["fact one", "fact two"]}
    assert rows[0]["outcomes"][0]["context"] == "fact: adopted a cat"
    assert rows[0]["outcomes"][0]["source_counts"] == {"fact": 2, "episode": 1}


def test_evidence_session_map_maps_only_answer_sessions_in_adapted_order():
    q = LongMemEvalQuestion(
        question_id="q1",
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
                messages=({"role": "user", "content": "x"},),
            ),
            AdaptedSession(
                session_id="sess_b",
                occurred_at=datetime(2023, 5, 25, tzinfo=UTC),
                messages=({"role": "user", "content": "y"},),
            ),
            AdaptedSession(
                session_id="sess_c",
                occurred_at=datetime(2023, 5, 28, tzinfo=UTC),
                messages=({"role": "user", "content": "z"},),
            ),
        ),
        answer_session_ids=("sess_a", "sess_c"),
    )
    mapping = _evidence_session_map(q, "demo-ui-eval-lme-q1")
    assert mapping == {
        "demo-ui-eval-lme-q1-s000": "sess_a",
        "demo-ui-eval-lme-q1-s002": "sess_c",
    }


def test_fetch_fact_diagnostics_is_best_effort_on_db_error(monkeypatch):
    from app.api import services as api_services

    def _boom():
        raise RuntimeError("no postgres here")

    monkeypatch.setattr(api_services, "get_postgres_engine", _boom)
    q = _question()
    facts_stored, evidence_facts = _fetch_fact_diagnostics(q, "demo-ui-eval-lme-q1")
    assert facts_stored == 0
    assert evidence_facts == {}


# ------------------------------------------------- resume, outages, seeding


def _errored_result(qid="q1"):
    return replace(
        _result(qid),
        outcomes=(replace(_result(qid).outcomes[0], correct=None, error="ConnectError: x"),),
    )


def test_resume_retries_questions_whose_conditions_errored(tmp_path, monkeypatch):
    path = tmp_path / "run.jsonl"
    _append_checkpoint(path, _result("q1"))
    _append_checkpoint(path, _errored_result("q2"))
    _append_checkpoint(path, replace(_result("q3"), outcomes=(), error="boom"))
    ran = []

    def fake_run(question, *_args, **_kwargs):
        ran.append(question.question_id)
        return _result(question.question_id)

    monkeypatch.setattr(runner, "_run_question", fake_run)
    rows = runner.run_benchmark([_question("q1"), _question("q2"), _question("q3")], path)

    assert ran == ["q2", "q3"]
    assert [r["question_id"] for r in rows] == ["q1", "q2", "q3"]
    assert all(runner.is_complete(r) for r in rows)
    assert load_checkpoint(path) == rows


def test_judge_error_counts_as_complete():
    """An unparseable verdict is a measurement; retrying it would loop forever."""
    row = _result().to_dict()
    row["outcomes"][0].update(correct=None, judge_error="unparseable verdict")
    assert runner.is_complete(row)


def test_benchmark_aborts_when_ollama_is_down(tmp_path, monkeypatch):
    path = tmp_path / "run.jsonl"
    ran = []

    def fake_run(question, *_args, **_kwargs):
        ran.append(question.question_id)
        return _errored_result(question.question_id)

    monkeypatch.setattr(runner, "_run_question", fake_run)
    monkeypatch.setattr(runner, "ollama_is_up", lambda: False)
    with pytest.raises(runner.OllamaUnavailableError):
        runner.run_benchmark([_question("q1"), _question("q2")], path)
    assert ran == ["q1"]


def test_benchmark_continues_past_a_failure_while_ollama_is_up(tmp_path, monkeypatch):
    def fake_run(question, *_args, **_kwargs):
        if question.question_id == "q1":
            raise RuntimeError("one bad question")
        return _result(question.question_id)

    monkeypatch.setattr(runner, "_run_question", fake_run)
    monkeypatch.setattr(runner, "ollama_is_up", lambda: True)
    rows = runner.run_benchmark([_question("q1"), _question("q2")], tmp_path / "r.jsonl")
    assert rows[0]["error"] == "RuntimeError: one bad question"
    assert runner.is_complete(rows[1])


class _FakeClient:
    """Accepts every ingest; stores no episode the first `skips[sid]` times."""

    def __init__(self, skips):
        self.skips = dict(skips)
        self.stored = set()
        self.posts = []

    def post(self, _url, headers, json):
        sid = json["session_id"]
        self.posts.append(sid)
        if self.skips.get(sid, 0) > 0:
            self.skips[sid] -= 1
        else:
            self.stored.add(sid)
        return SimpleNamespace(status_code=202, text="")


def _seed_with(monkeypatch, skips):
    client = _FakeClient(skips)
    monkeypatch.setattr(runner, "_has_episode", lambda sid: sid in client.stored)
    question = _question()
    question = replace(question, sessions=question.sessions * 2)
    handle = SimpleNamespace(client=client, auth={})
    return client, lambda: runner._seed(handle, question, "u")


def test_seed_retries_a_skipped_session_before_moving_on(monkeypatch):
    """Profile values resolve to the latest write, so order must stay oldest first."""
    client, seed = _seed_with(monkeypatch, {"u-s000": 1})
    assert seed() == ["u-s000", "u-s001"]
    assert client.posts == ["u-s000", "u-s000", "u-s001"]


def test_seed_fails_when_a_session_never_stores_an_episode(monkeypatch):
    client, seed = _seed_with(monkeypatch, {"u-s000": 99})
    with pytest.raises(runner.SeedingError, match="u-s000"):
        seed()
    assert "u-s001" not in client.posts


@pytest.mark.integration
def test_has_episode_reads_the_real_store():
    from app.api import services as api_services
    from app.db.postgres import session_scope
    from app.services.postgres_store import PostgresStore
    from tests.conftest import unit_embedding_384

    sid = f"has-episode-{uuid.uuid4().hex[:8]}"
    now = datetime.now(UTC)
    engine = api_services.get_postgres_engine()
    assert not runner._has_episode(sid)
    try:
        with session_scope(engine) as s:
            PostgresStore(s).insert_episode(
                session_id=sid, summary="x", embedding=unit_embedding_384(),
                start_time=now, end_time=now, metadata=None, user_id=sid,
            )
        assert runner._has_episode(sid)
    finally:
        with engine.begin() as conn:
            conn.exec_driver_sql("DELETE FROM episodes WHERE session_id = %s", (sid,))


def test_ollama_is_up_reflects_whether_it_answers(monkeypatch):
    monkeypatch.setattr(runner.httpx, "get", lambda *_a, **_k: SimpleNamespace(status_code=200))
    assert runner.ollama_is_up()

    def refuse(*_args, **_kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(runner.httpx, "get", refuse)
    assert not runner.ollama_is_up()


def test_resume_command_keeps_the_sampling_arguments():
    from scripts.run_longmemeval import resume_command

    command = resume_command(["--per-type", "20", "--resume", "old.jsonl"], "new.jsonl")
    assert command.endswith("run_longmemeval.py --per-type 20 --resume new.jsonl")
    assert "old.jsonl" not in resume_command(["--resume=old.jsonl", "--smoke"], "n.jsonl")


def test_probe_retrieves_with_the_bare_question_and_answers_with_the_date():
    probe = runner._build_probe(_question())
    assert probe.search_text == "What did I adopt?"
    assert probe.question == "(Current date: 2023/06/01 (Thu) 10:00)\nWhat did I adopt?"


def test_append_after_a_torn_line_keeps_the_new_row(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text('{"question_id": "q1", "trunc')
    _append_checkpoint(path, _result("q2"))
    assert [r["question_id"] for r in load_checkpoint(path)] == ["q2"]
