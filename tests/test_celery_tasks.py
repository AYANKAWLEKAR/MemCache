"""Celery ``process_conversation`` wiring (mocked resources)."""

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

from app.workers import tasks as worker_tasks


@pytest.fixture
def reset_worker_globals():
    """Isolate tests that touch module-level worker state."""
    worker_tasks._worker_engine = None
    worker_tasks._worker_neo4j = None
    worker_tasks._worker_nlp = None
    worker_tasks._worker_embedder = None
    yield
    worker_tasks._worker_engine = None
    worker_tasks._worker_neo4j = None
    worker_tasks._worker_nlp = None
    worker_tasks._worker_embedder = None


def test_process_conversation_skips_when_summarization_fails(reset_worker_globals):
    mock_engine = MagicMock()
    mock_neo = MagicMock()
    mock_nlp = MagicMock()
    mock_embedder = MagicMock()
    store_inst = MagicMock()
    store_inst.find_episode_id_by_celery_task.return_value = None

    with patch.object(worker_tasks, "_resources", return_value=(mock_engine, mock_neo, mock_nlp, mock_embedder)):
        with patch.object(worker_tasks, "session_scope") as ss:
            ss.return_value.__enter__.return_value = MagicMock()
            ss.return_value.__exit__.return_value = None
            with patch("app.workers.tasks.PostgresStore", return_value=store_inst):
                with patch.object(worker_tasks, "summarize_conversation_ollama", return_value=None):
                    from app.workers.tasks import process_conversation

                    r = process_conversation.apply(
                        args=("sess-1", [{"role": "user", "content": "x"}], {}),
                    ).get()
    assert r["status"] == "skipped"
    assert r["reason"] == "summarization_failed"


def test_process_conversation_inserts_and_writes_l3(reset_worker_globals):
    mock_engine = MagicMock()
    mock_neo = MagicMock()
    mock_nlp = MagicMock()
    mock_embedder = MagicMock()

    class _Vec:
        def tolist(self):
            return [0.1] * 384

    mock_embedder.encode.return_value = _Vec()

    doc = MagicMock()
    mock_nlp.return_value = doc
    doc.ents = []

    store_inst = MagicMock()
    store_inst.find_episode_id_by_celery_task.return_value = None
    store_inst.insert_episode.return_value = 42

    with patch.object(worker_tasks, "_resources", return_value=(mock_engine, mock_neo, mock_nlp, mock_embedder)):
        with patch.object(worker_tasks, "session_scope") as ss:
            ss.return_value.__enter__.return_value = MagicMock()
            ss.return_value.__exit__.return_value = None
            with patch("app.workers.tasks.PostgresStore", return_value=store_inst):
                with patch.object(worker_tasks, "summarize_conversation_ollama", return_value="A summary."):
                    with patch.object(worker_tasks, "extract_facts", return_value=[]), \
                            patch.object(worker_tasks, "_write_l3") as w3:
                        from app.workers.tasks import process_conversation

                        r = process_conversation.apply(
                            args=("sess-2", [{"role": "user", "content": "hello"}], {"src": "test"}),
                        ).get()

    assert r["status"] == "ok"
    assert r["episode_id"] == 42
    w3.assert_called_once()


# ------------------------------------------------------------ fact extraction


class _Vec:
    """Fake embedding vector: only `.tolist()` is exercised by tasks.py."""

    def __init__(self, value: float = 0.1):
        self._value = value

    def tolist(self):
        return [self._value] * 384


def _encode_str_or_list(value, normalize_embeddings=True):
    """Stand-in for ``SentenceTransformer.encode``: a string returns one
    vector (the summary call), a list of strings returns one vector per item
    (the facts call), matching how tasks.py calls the embedder for each."""
    if isinstance(value, str):
        return _Vec()
    return [_Vec() for _ in value]


def test_extract_facts_best_effort_uses_start_time_as_date_label():
    start = datetime(2024, 1, 15, 10, 0, tzinfo=UTC)
    with patch.object(worker_tasks, "extract_facts", return_value=["The user has a cat."]) as ef:
        out = worker_tasks._extract_facts_best_effort(
            [{"role": "user", "content": "I have a cat."}], start
        )
    assert out == ["The user has a cat."]
    ef.assert_called_once_with(
        [{"role": "user", "content": "I have a cat."}], date_label="2024-01-15"
    )


def test_extract_facts_best_effort_swallows_exceptions():
    start = datetime(2024, 1, 15, 10, 0, tzinfo=UTC)
    with patch.object(worker_tasks, "extract_facts", side_effect=RuntimeError("ollama down")):
        out = worker_tasks._extract_facts_best_effort(
            [{"role": "user", "content": "hi"}], start
        )
    assert out == []


def test_embed_facts_best_effort_returns_one_embedding_per_fact():
    mock_embedder = MagicMock()
    mock_embedder.encode.return_value = [_Vec(), _Vec()]

    facts, embeddings = worker_tasks._embed_facts_best_effort(mock_embedder, ["a", "b"])

    assert facts == ["a", "b"]
    assert len(embeddings) == 2
    assert all(len(e) == 384 for e in embeddings)
    mock_embedder.encode.assert_called_once_with(["a", "b"], normalize_embeddings=True)


def test_embed_facts_best_effort_clears_facts_on_exception():
    mock_embedder = MagicMock()
    mock_embedder.encode.side_effect = RuntimeError("embedding backend down")

    facts, embeddings = worker_tasks._embed_facts_best_effort(mock_embedder, ["a", "b"])

    assert facts == []
    assert embeddings == []


def test_embed_facts_best_effort_short_circuits_on_no_facts():
    mock_embedder = MagicMock()

    facts, embeddings = worker_tasks._embed_facts_best_effort(mock_embedder, [])

    assert facts == []
    assert embeddings == []
    mock_embedder.encode.assert_not_called()


def test_process_conversation_inserts_facts_and_sets_episode_facts(reset_worker_globals):
    """New-episode path: extracted facts reach ``insert_facts`` (matching
    embedding count, ``occurred_at == start_time``) and ``set_episode_facts``."""
    mock_engine = MagicMock()
    mock_neo = MagicMock()
    mock_nlp = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.encode.side_effect = _encode_str_or_list

    doc = MagicMock()
    mock_nlp.return_value = doc
    doc.ents = []

    store_inst = MagicMock()
    store_inst.find_episode_id_by_celery_task.return_value = None
    store_inst.insert_episode.return_value = 42

    neo_store_inst = MagicMock()

    expected_start = datetime(2024, 1, 15, 10, 0, tzinfo=UTC)

    with patch.object(worker_tasks, "_resources", return_value=(mock_engine, mock_neo, mock_nlp, mock_embedder)):
        with patch.object(worker_tasks, "session_scope") as ss:
            ss.return_value.__enter__.return_value = MagicMock()
            ss.return_value.__exit__.return_value = None
            with patch.object(worker_tasks, "PostgresStore", return_value=store_inst):
                with patch.object(worker_tasks, "Neo4jStore", return_value=neo_store_inst):
                    with patch.object(worker_tasks, "summarize_conversation_ollama", return_value="A summary."):
                        with patch.object(
                            worker_tasks,
                            "extract_facts",
                            return_value=["The user has a cat.", "The user lives in NYC."],
                        ) as ef:
                            from app.workers.tasks import process_conversation

                            r = process_conversation.apply(
                                args=(
                                    "sess-facts",
                                    [{"role": "user", "content": "I have a cat."}],
                                    {"occurred_at": "2024-01-15T10:00:00+00:00"},
                                ),
                            ).get()

    assert r["status"] == "ok"
    ef.assert_called_once()
    assert ef.call_args.kwargs["date_label"] == "2024-01-15"

    store_inst.insert_facts.assert_called_once()
    call = store_inst.insert_facts.call_args
    assert call.args[0] == 42
    assert call.kwargs["facts"] == ["The user has a cat.", "The user lives in NYC."]
    assert len(call.kwargs["embeddings"]) == len(call.kwargs["facts"])
    assert call.kwargs["occurred_at"] == expected_start

    neo_store_inst.set_episode_facts.assert_called_once_with(
        42, ["The user has a cat.", "The user lives in NYC."]
    )


def test_process_conversation_fact_extraction_failure_is_best_effort(reset_worker_globals):
    """``extract_facts`` raising must not fail the ingest, retry, or reach ``insert_facts``."""
    mock_engine = MagicMock()
    mock_neo = MagicMock()
    mock_nlp = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.encode.return_value = _Vec()

    store_inst = MagicMock()
    store_inst.find_episode_id_by_celery_task.return_value = None
    store_inst.insert_episode.return_value = 43

    with patch.object(worker_tasks, "_resources", return_value=(mock_engine, mock_neo, mock_nlp, mock_embedder)):
        with patch.object(worker_tasks, "session_scope") as ss:
            ss.return_value.__enter__.return_value = MagicMock()
            ss.return_value.__exit__.return_value = None
            with patch.object(worker_tasks, "PostgresStore", return_value=store_inst):
                with patch.object(worker_tasks, "_write_l3") as w3:
                    with patch.object(worker_tasks, "summarize_conversation_ollama", return_value="A summary."):
                        with patch.object(
                            worker_tasks, "extract_facts", side_effect=RuntimeError("ollama down")
                        ):
                            from app.workers.tasks import process_conversation

                            r = process_conversation.apply(
                                args=("sess-facts-fail", [{"role": "user", "content": "hi"}], {}),
                            ).get()

    assert r["status"] == "ok"
    store_inst.insert_facts.assert_not_called()
    assert w3.call_args.kwargs["facts"] == []


def test_process_conversation_fact_extraction_disabled_skips_extraction(reset_worker_globals, monkeypatch):
    """With ``fact_extraction_enabled=False``, ``extract_facts`` is never called."""
    monkeypatch.setattr(worker_tasks.settings, "fact_extraction_enabled", False)

    mock_engine = MagicMock()
    mock_neo = MagicMock()
    mock_nlp = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.encode.return_value = _Vec()

    store_inst = MagicMock()
    store_inst.find_episode_id_by_celery_task.return_value = None
    store_inst.insert_episode.return_value = 44

    with patch.object(worker_tasks, "_resources", return_value=(mock_engine, mock_neo, mock_nlp, mock_embedder)):
        with patch.object(worker_tasks, "session_scope") as ss:
            ss.return_value.__enter__.return_value = MagicMock()
            ss.return_value.__exit__.return_value = None
            with patch.object(worker_tasks, "PostgresStore", return_value=store_inst):
                with patch.object(worker_tasks, "_write_l3"):
                    with patch.object(worker_tasks, "summarize_conversation_ollama", return_value="A summary."):
                        with patch.object(worker_tasks, "extract_facts") as ef:
                            from app.workers.tasks import process_conversation

                            r = process_conversation.apply(
                                args=("sess-facts-disabled", [{"role": "user", "content": "hi"}], {}),
                            ).get()

    assert r["status"] == "ok"
    ef.assert_not_called()
    store_inst.insert_facts.assert_not_called()


def test_process_conversation_dedup_path_forwards_stored_facts(reset_worker_globals):
    """Dedup path: ``get_episode_facts`` is forwarded to ``_write_l3``;
    ``extract_facts`` is not called again."""
    mock_engine = MagicMock()
    mock_neo = MagicMock()
    mock_nlp = MagicMock()
    mock_embedder = MagicMock()

    row = MagicMock()
    row.summary = "A prior summary."

    store_inst = MagicMock()
    store_inst.find_episode_id_by_celery_task.return_value = 7
    store_inst.get_episode_by_id.return_value = row
    store_inst.get_episode_facts.return_value = ["The user has a cat."]

    with patch.object(worker_tasks, "_resources", return_value=(mock_engine, mock_neo, mock_nlp, mock_embedder)):
        with patch.object(worker_tasks, "session_scope") as ss:
            ss.return_value.__enter__.return_value = MagicMock()
            ss.return_value.__exit__.return_value = None
            with patch.object(worker_tasks, "PostgresStore", return_value=store_inst):
                with patch.object(worker_tasks, "_write_l3") as w3:
                    with patch.object(worker_tasks, "extract_facts") as ef:
                        from app.workers.tasks import process_conversation

                        r = process_conversation.apply(
                            args=("sess-dedup", [{"role": "user", "content": "hi"}], {}),
                            task_id="fixed-task-id",
                        ).get()

    assert r["status"] == "ok"
    assert r["deduped"] is True
    ef.assert_not_called()
    w3.assert_called_once()
    assert w3.call_args.kwargs["facts"] == ["The user has a cat."]


def test_l3_takes_decisions_and_preferences_from_user_turns_only(reset_worker_globals):
    """An assistant suggesting options is not the user deciding anything."""
    messages = [
        {"role": "user", "content": "We decided to use Rust. I prefer async standups."},
        {"role": "assistant", "content": "We decided to use Go. I prefer daily calls."},
    ]
    doc = MagicMock()
    doc.ents = []
    with patch.object(worker_tasks, "Neo4jStore") as store_cls:
        worker_tasks._write_l3(
            MagicMock(),
            session_id="s",
            episode_id=7,
            summary="x",
            messages=messages,
            nlp=MagicMock(return_value=doc),
        )
    store_cls.return_value.record_decisions_and_preferences.assert_called_once_with(
        7, ["use Rust"], ["async standups"]
    )
