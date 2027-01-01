"""Unit tests for retrieval orchestration and token-aware context assembly."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from app.services.neo4j_store import GraphEntityRow
from app.services.postgres_store import EpisodeSearchResult, FactSearchResult
from app.services.retrieval import RetrievalError, retrieve_context


@dataclass
class _FakeSessionScope:
    session: object

    def __enter__(self):
        return self.session

    def __exit__(self, exc_type, exc, tb):
        return False


def _patch_embedder(monkeypatch):
    class _Vec:
        def tolist(self):
            return [0.5] * 384

    class _Embedder:
        def encode(self, _text, normalize_embeddings=True):
            return _Vec()

    monkeypatch.setattr("app.services.retrieval.api_services.get_query_embedder", lambda: _Embedder())


def test_retrieve_context_returns_redis_only_when_l2_l3_empty(monkeypatch):
    _patch_embedder(monkeypatch)
    redis_store = MagicMock()
    redis_store.get_recent_messages.return_value = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    monkeypatch.setattr("app.services.retrieval.api_services.get_redis_store", lambda: redis_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_postgres_engine", lambda: object())
    monkeypatch.setattr("app.services.retrieval.session_scope", lambda _engine: _FakeSessionScope(object()))

    pg_store = MagicMock()
    pg_store.search_episodes.return_value = []
    pg_store.search_facts.return_value = []
    monkeypatch.setattr("app.services.retrieval.PostgresStore", lambda _session: pg_store)

    graph_store = MagicMock()
    graph_store.query_session_entities.return_value = []
    graph_store.query_decisions_preferences.return_value = {"decisions": [], "preferences": []}
    monkeypatch.setattr("app.services.retrieval.Neo4jStore", lambda _driver: graph_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_neo4j_driver", lambda: object())

    result = retrieve_context("sess-1", "hello")

    assert result["status"] == "ok"
    assert "Recent Conversation:" in result["context"]
    assert "user: hello" in result["context"]
    assert all(source["type"] == "recent_message" for source in result["sources"])
    assert all(source["tier"] == "L1" for source in result["sources"])


def test_retrieve_context_filters_episodes_by_similarity_threshold(monkeypatch):
    _patch_embedder(monkeypatch)
    # Pin the threshold rather than relying on the shipped default: the default is
    # calibrated to the embedding model and gets retuned, and this test is about
    # the filtering behaviour, not about whatever value ships today.
    monkeypatch.setattr(
        "app.services.retrieval.settings.retrieval_similarity_threshold", 0.5
    )
    redis_store = MagicMock()
    redis_store.get_recent_messages.return_value = [{"role": "user", "content": "What stack did John pick?"}]
    monkeypatch.setattr("app.services.retrieval.api_services.get_redis_store", lambda: redis_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_postgres_engine", lambda: object())
    monkeypatch.setattr("app.services.retrieval.session_scope", lambda _engine: _FakeSessionScope(object()))

    now = datetime.now(UTC)
    # distance = 1 - similarity, so 0.1 -> 0.9 (above 0.5) and 0.8 -> 0.2 (below).
    strong = EpisodeSearchResult(1, "sess-1", "John chose Python.", now, now, None, 0.1)
    weak = EpisodeSearchResult(2, "sess-1", "Weather discussion.", now, now, None, 0.8)
    pg_store = MagicMock()
    pg_store.search_episodes.return_value = [strong, weak]
    pg_store.search_facts.return_value = []
    monkeypatch.setattr("app.services.retrieval.PostgresStore", lambda _session: pg_store)

    graph_store = MagicMock()
    graph_store.query_session_entities.return_value = []
    graph_store.query_decisions_preferences.return_value = {"decisions": [], "preferences": []}
    monkeypatch.setattr("app.services.retrieval.Neo4jStore", lambda _driver: graph_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_neo4j_driver", lambda: object())

    result = retrieve_context("sess-1", "What stack did John pick?")

    assert "Relevant Past Episodes:" in result["context"]
    assert "Episode 1: John chose Python." in result["context"]
    assert "Weather discussion." not in result["context"]
    episode_sources = [source for source in result["sources"] if source["type"] == "episode"]
    assert episode_sources and all(source["tier"] == "L2" for source in episode_sources)


def test_retrieve_context_includes_graph_facts(monkeypatch):
    _patch_embedder(monkeypatch)
    redis_store = MagicMock()
    redis_store.get_recent_messages.return_value = [{"role": "user", "content": "Tell me about John at Acme."}]
    monkeypatch.setattr("app.services.retrieval.api_services.get_redis_store", lambda: redis_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_postgres_engine", lambda: object())
    monkeypatch.setattr("app.services.retrieval.session_scope", lambda _engine: _FakeSessionScope(object()))

    pg_store = MagicMock()
    pg_store.search_episodes.return_value = []
    pg_store.search_facts.return_value = []
    monkeypatch.setattr("app.services.retrieval.PostgresStore", lambda _session: pg_store)

    graph_store = MagicMock()
    graph_store.query_session_entities.return_value = [
        GraphEntityRow(name="john", display_name="John"),
        GraphEntityRow(name="acme corp", display_name="Acme Corp"),
    ]
    graph_store.query_decisions_preferences.return_value = {
        "decisions": ["Use Python for the backend service."],
        "preferences": ["Dark mode UI."],
    }
    graph_store.query_related_entities.side_effect = lambda name, max_hops=2, session_id=None: ["acme corp", "python"] if name == "john" else []
    monkeypatch.setattr("app.services.retrieval.Neo4jStore", lambda _driver: graph_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_neo4j_driver", lambda: object())

    result = retrieve_context("sess-1", "Tell me about John at Acme.")

    assert "Graph Facts:" in result["context"]
    assert "Session entity: John" in result["context"]
    assert "Related to John: acme corp, python" in result["context"]
    assert "Decision: Use Python for the backend service." in result["context"]
    assert "Preference: Dark mode UI." in result["context"]
    graph_sources = [source for source in result["sources"] if source["type"] != "recent_message"]
    assert graph_sources and all(source["tier"] in {"L2", "L3"} for source in graph_sources)


def test_retrieve_context_adds_warnings_for_degraded_backends(monkeypatch):
    _patch_embedder(monkeypatch)
    redis_store = MagicMock()
    redis_store.get_recent_messages.return_value = [{"role": "user", "content": "hello"}]
    monkeypatch.setattr("app.services.retrieval.api_services.get_redis_store", lambda: redis_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_postgres_engine", lambda: object())
    monkeypatch.setattr("app.services.retrieval.session_scope", lambda _engine: _FakeSessionScope(object()))

    def raise_pg(_session):
        raise RuntimeError("postgres down")

    monkeypatch.setattr("app.services.retrieval.PostgresStore", raise_pg)

    def raise_graph(_driver):
        raise RuntimeError("neo4j down")

    monkeypatch.setattr("app.services.retrieval.Neo4jStore", raise_graph)
    monkeypatch.setattr("app.services.retrieval.api_services.get_neo4j_driver", lambda: object())

    result = retrieve_context("sess-1", "hello")

    assert result["status"] == "degraded"
    assert any("PostgreSQL retrieval unavailable" in warning for warning in result["warnings"])
    assert any("Neo4j retrieval unavailable" in warning for warning in result["warnings"])


def test_retrieve_context_truncates_with_warning(monkeypatch):
    _patch_embedder(monkeypatch)
    redis_store = MagicMock()
    redis_store.get_recent_messages.return_value = [
        {"role": "user", "content": "This is a fairly long message about John and Acme Corp."},
        {"role": "assistant", "content": "Acknowledged and recorded."},
    ]
    monkeypatch.setattr("app.services.retrieval.api_services.get_redis_store", lambda: redis_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_postgres_engine", lambda: object())
    monkeypatch.setattr("app.services.retrieval.session_scope", lambda _engine: _FakeSessionScope(object()))

    pg_store = MagicMock()
    pg_store.search_episodes.return_value = []
    pg_store.search_facts.return_value = []
    monkeypatch.setattr("app.services.retrieval.PostgresStore", lambda _session: pg_store)

    graph_store = MagicMock()
    graph_store.query_session_entities.return_value = []
    graph_store.query_decisions_preferences.return_value = {"decisions": [], "preferences": []}
    monkeypatch.setattr("app.services.retrieval.Neo4jStore", lambda _driver: graph_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_neo4j_driver", lambda: object())

    result = retrieve_context("sess-1", "hello", max_tokens=12)

    assert result["context"]
    assert any("Context truncated" in warning or "Context reduced" in warning for warning in result["warnings"])


def test_retrieve_context_raises_when_redis_fails(monkeypatch):
    redis_store = MagicMock()
    redis_store.get_recent_messages.side_effect = RuntimeError("redis down")
    monkeypatch.setattr("app.services.retrieval.api_services.get_redis_store", lambda: redis_store)

    with pytest.raises(RetrievalError):
        retrieve_context("sess-1", "hello")


def test_relevant_facts_render_in_date_order_and_filter_below_threshold(monkeypatch):
    _patch_embedder(monkeypatch)
    # Pin the threshold rather than relying on the shipped default, same reasoning
    # as the episode similarity test above.
    monkeypatch.setattr(
        "app.services.retrieval.settings.retrieval_fact_similarity_threshold", 0.5
    )
    redis_store = MagicMock()
    redis_store.get_recent_messages.return_value = [{"role": "user", "content": "hello"}]
    monkeypatch.setattr("app.services.retrieval.api_services.get_redis_store", lambda: redis_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_postgres_engine", lambda: object())
    monkeypatch.setattr("app.services.retrieval.session_scope", lambda _engine: _FakeSessionScope(object()))

    pg_store = MagicMock()
    pg_store.search_episodes.return_value = []
    # distance = 1 - similarity: 0.1 -> 0.9, 0.2 -> 0.8 (both above the 0.5 pin),
    # 0.9 -> 0.1 (below it). Returned newest-first (by similarity), not by date,
    # so the test also proves the rendering re-sorts chronologically.
    newer = FactSearchResult(1, 10, "sess-1", None, "Adopted Postgres.", datetime(2024, 6, 1, tzinfo=UTC), 0.1)
    older = FactSearchResult(2, 11, "sess-1", None, "Started the project.", datetime(2024, 1, 1, tzinfo=UTC), 0.2)
    weak = FactSearchResult(3, 12, "sess-1", None, "Weather was nice.", datetime(2024, 3, 1, tzinfo=UTC), 0.9)
    pg_store.search_facts.return_value = [newer, older, weak]
    monkeypatch.setattr("app.services.retrieval.PostgresStore", lambda _session: pg_store)

    graph_store = MagicMock()
    graph_store.query_session_entities.return_value = []
    graph_store.query_decisions_preferences.return_value = {"decisions": [], "preferences": []}
    monkeypatch.setattr("app.services.retrieval.Neo4jStore", lambda _driver: graph_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_neo4j_driver", lambda: object())

    result = retrieve_context("sess-1", "hello")

    context = result["context"]
    assert "Relevant Facts:" in context
    assert "Weather was nice." not in context
    assert context.index("[2024-01-01] Started the project.") < context.index(
        "[2024-06-01] Adopted Postgres."
    )

    fact_sources = [source for source in result["sources"] if source["type"] == "fact"]
    assert len(fact_sources) == 2
    assert all(source["tier"] == "L2" for source in fact_sources)


def test_relevant_facts_section_ordered_after_profile_before_episodes(monkeypatch):
    _patch_embedder(monkeypatch)
    redis_store = MagicMock()
    redis_store.get_recent_messages.return_value = [{"role": "user", "content": "hello"}]
    monkeypatch.setattr("app.services.retrieval.api_services.get_redis_store", lambda: redis_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_postgres_engine", lambda: object())
    monkeypatch.setattr("app.services.retrieval.session_scope", lambda _engine: _FakeSessionScope(object()))

    now = datetime.now(UTC)
    strong = EpisodeSearchResult(1, "sess-1", "John chose Python.", now, now, None, 0.1)
    pg_store = MagicMock()
    pg_store.search_episodes.return_value = [strong]
    pg_store.search_facts.return_value = [
        FactSearchResult(1, 10, "sess-1", "user-1", "Likes hiking.", now, 0.1)
    ]
    monkeypatch.setattr("app.services.retrieval.PostgresStore", lambda _session: pg_store)

    # Profile, known-failures, and proactive-context internals are exercised by
    # their own tests; here only the merge order is under test, so they are
    # stubbed directly rather than re-mocking Neo4j/TaskStore/NER end to end.
    monkeypatch.setattr(
        "app.services.retrieval._format_profile_facts",
        lambda user_id, query_embedding: (
            ["User: Test User"],
            [{"type": "profile_identity", "tier": "L3", "details": {}}],
        ),
    )
    monkeypatch.setattr("app.services.retrieval._format_known_failures", lambda user_id: ([], []))
    monkeypatch.setattr(
        "app.services.retrieval._format_proactive_context", lambda **kwargs: ([], [])
    )

    result = retrieve_context("sess-1", "hello", user_id="user-1")

    context = result["context"]
    assert "User Profile:" in context
    assert "Relevant Facts:" in context
    assert "Relevant Past Episodes:" in context
    assert (
        context.index("User Profile:")
        < context.index("Relevant Facts:")
        < context.index("Relevant Past Episodes:")
    )


def test_relevant_facts_failure_degrades_but_keeps_episodes(monkeypatch):
    _patch_embedder(monkeypatch)
    redis_store = MagicMock()
    redis_store.get_recent_messages.return_value = [{"role": "user", "content": "hello"}]
    monkeypatch.setattr("app.services.retrieval.api_services.get_redis_store", lambda: redis_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_postgres_engine", lambda: object())
    monkeypatch.setattr("app.services.retrieval.session_scope", lambda _engine: _FakeSessionScope(object()))

    now = datetime.now(UTC)
    strong = EpisodeSearchResult(1, "sess-1", "John chose Python.", now, now, None, 0.1)
    pg_store = MagicMock()
    pg_store.search_episodes.return_value = [strong]
    pg_store.search_facts.side_effect = RuntimeError("episode_facts table missing")
    monkeypatch.setattr("app.services.retrieval.PostgresStore", lambda _session: pg_store)

    graph_store = MagicMock()
    graph_store.query_session_entities.return_value = []
    graph_store.query_decisions_preferences.return_value = {"decisions": [], "preferences": []}
    monkeypatch.setattr("app.services.retrieval.Neo4jStore", lambda _driver: graph_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_neo4j_driver", lambda: object())

    result = retrieve_context("sess-1", "hello")

    assert result["status"] == "degraded"
    assert any("Fact retrieval unavailable" in warning for warning in result["warnings"])
    assert "Episode 1: John chose Python." in result["context"]


def test_retrieval_max_facts_zero_never_calls_search_facts(monkeypatch):
    _patch_embedder(monkeypatch)
    monkeypatch.setattr("app.services.retrieval.settings.retrieval_max_facts", 0)
    redis_store = MagicMock()
    redis_store.get_recent_messages.return_value = [{"role": "user", "content": "hello"}]
    monkeypatch.setattr("app.services.retrieval.api_services.get_redis_store", lambda: redis_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_postgres_engine", lambda: object())
    monkeypatch.setattr("app.services.retrieval.session_scope", lambda _engine: _FakeSessionScope(object()))

    pg_store = MagicMock()
    pg_store.search_episodes.return_value = []
    monkeypatch.setattr("app.services.retrieval.PostgresStore", lambda _session: pg_store)

    graph_store = MagicMock()
    graph_store.query_session_entities.return_value = []
    graph_store.query_decisions_preferences.return_value = {"decisions": [], "preferences": []}
    monkeypatch.setattr("app.services.retrieval.Neo4jStore", lambda _driver: graph_store)
    monkeypatch.setattr("app.services.retrieval.api_services.get_neo4j_driver", lambda: object())

    result = retrieve_context("sess-1", "hello")

    pg_store.search_facts.assert_not_called()
    assert "Relevant Facts:" not in result["context"]
