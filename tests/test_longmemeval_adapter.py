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


def test_adapt_carries_answer_session_ids():
    q = adapt(_instance())
    assert q.answer_session_ids == ("sess_a",)


def test_adapt_defaults_answer_session_ids_when_absent():
    inst = _instance()
    del inst["answer_session_ids"]
    assert adapt(inst).answer_session_ids == ()
