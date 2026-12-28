"""Which lines make it into the context document, and how they are rendered."""

from __future__ import annotations

from datetime import UTC, datetime

from app.services import retrieval
from app.services.postgres_store import EpisodeSearchResult

AXES = {"database": 0, "postgres": 0, "music": 1, "food": 2}


class _Vectors(list):
    def tolist(self):
        return list(self)


class _TopicEmbedder:
    """Unit vectors by topic word, so similarity is 1 on topic and 0 off it."""

    def encode(self, texts, normalize_embeddings=True):
        def one(text):
            axis = next((a for word, a in AXES.items() if word in text.lower()), 3)
            return [1.0 if i == axis else 0.0 for i in range(4)]

        return _Vectors(one(t) for t in texts)


def _rank(monkeypatch, statements, *, query, limit):
    monkeypatch.setattr(
        retrieval.api_services, "get_query_embedder", lambda: _TopicEmbedder()
    )
    embedding = _TopicEmbedder().encode([query])[0]
    return retrieval._most_relevant(statements, embedding, limit=limit)


def test_most_relevant_prefers_statements_about_the_query(monkeypatch):
    statements = ["a food thing", "b music thing", "use Postgres"]
    assert _rank(monkeypatch, statements, query="which database?", limit=1) == ["use Postgres"]


def test_most_relevant_still_answers_a_generic_query(monkeypatch):
    """"What do you know about me?" resembles nothing, yet must not return nothing."""
    kept = _rank(monkeypatch, ["food", "music", "Postgres"], query="about me?", limit=2)
    assert len(kept) == 2


def test_most_relevant_without_an_embedding_keeps_the_first():
    assert retrieval._most_relevant(["a", "b", "c"], None, limit=2) == ["a", "b"]


def test_an_oversized_line_does_not_discard_the_lines_after_it():
    lines = ["short one", "long " * 400, "short two"]
    sources = [{"n": 1}, {"n": 2}, {"n": 3}]
    context, kept, truncated = retrieval._merge_sections(
        [("Facts", lines, sources)], max_tokens=50
    )
    assert context == "Facts:\nshort one\nshort two"
    assert kept == [{"n": 1}, {"n": 3}]
    assert truncated


def test_episode_lines_carry_their_date():
    when = datetime(2023, 5, 20, 2, 21, tzinfo=UTC)
    hit = EpisodeSearchResult(1, "s", "John chose Python.", when, when, None, 0.1)
    lines, _sources = retrieval._format_episode_hits([(hit, 0.9)])
    assert lines == ["[2023-05-20] Episode 1: John chose Python."]
