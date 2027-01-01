"""Which lines make it into the context document, and how they are rendered."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from sqlalchemy.dialects import postgresql

from app.services import retrieval
from app.services.postgres_store import EpisodeSearchResult, FactSearchResult, PostgresStore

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


# --- facts: which ones, how many, and what they may displace -----------------


def _fact(n: int, similarity: float, *, day: int = 1, text: str | None = None) -> FactSearchResult:
    when = datetime(2024, 3, day, tzinfo=UTC)
    return FactSearchResult(n, 10, "s", "u", text or f"Fact number {n}.", when, 1 - similarity)


class _FactStore:
    """Returns `facts` most similar first, as the database does, and keeps the call."""

    def __init__(self, facts, episodes=()):
        self.facts = sorted(facts, key=lambda f: f.distance)
        self.episodes = list(episodes)
        self.calls: list[dict] = []

    def search_episodes(self, *args, **kwargs):
        return self.episodes

    def search_facts(self, query_embedding, session_id, **kwargs):
        self.calls.append({"query_embedding": query_embedding, **kwargs})
        return self.facts[: kwargs["limit"]]


def _retrieve(monkeypatch, store, query="hello", *, failures=(), recent=(), **kwargs):
    """`retrieve_context` with every store replaced except the selection itself."""

    @contextmanager
    def scope(_engine):
        yield None

    redis = SimpleNamespace(get_recent_messages=lambda *a, **k: list(recent))
    for name, value in {
        "get_query_embedder": lambda: _TopicEmbedder(),
        "get_redis_store": lambda: redis,
        "get_postgres_engine": lambda: None,
    }.items():
        monkeypatch.setattr(retrieval.api_services, name, value)
    monkeypatch.setattr(retrieval, "session_scope", scope)
    monkeypatch.setattr(retrieval, "PostgresStore", lambda _session: store)
    monkeypatch.setattr(retrieval, "_embed_query", lambda text: [0.0, 0.0, 0.0, 1.0])
    monkeypatch.setattr(retrieval, "_format_profile_facts", lambda *a: ([], []))
    monkeypatch.setattr(
        retrieval, "_format_known_failures",
        lambda _user: (list(failures), [{"type": "tool_failure"} for _ in failures]),
    )
    monkeypatch.setattr(retrieval, "_format_proactive_context", lambda **_k: ([], []))
    return retrieval.retrieve_context("s", query, user_id="u", **kwargs)


def _cost(facts) -> int:
    """A limit that the facts section fills by itself."""
    lines, _sources = retrieval._format_fact_hits(facts)
    return retrieval._count_tokens("Relevant Facts:\n" + "\n".join(lines))


def _shown(result) -> list[int]:
    return [s["details"]["fact_id"] for s in result["sources"] if s["type"] == "fact"]


def test_unused_room_goes_to_more_facts(monkeypatch):
    """`retrieval_max_facts` does not cap the facts when nothing else needs the space."""
    store = _FactStore([_fact(n, 0.9 - n / 100) for n in range(40)])
    assert len(_shown(_retrieve(monkeypatch, store))) == 40


def test_a_full_context_keeps_the_most_similar_facts_not_the_oldest(monkeypatch):
    old_and_weak = [_fact(n, 0.3, day=1) for n in range(20)]
    new_and_strong = _fact(99, 0.9, day=20)
    result = _retrieve(monkeypatch, _FactStore([*old_and_weak, new_and_strong]), max_tokens=60)
    shown = _shown(result)
    assert 99 in shown
    assert len(shown) < 21


def test_facts_are_shown_in_date_order_however_they_were_chosen(monkeypatch):
    monkeypatch.setattr(retrieval.settings, "retrieval_max_facts", 2)
    facts = [_fact(1, 0.9, day=9), _fact(2, 0.8, day=5), _fact(3, 0.7, day=7), _fact(4, 0.6, day=5)]
    assert _shown(_retrieve(monkeypatch, _FactStore(facts))) == [2, 4, 3, 1]


def test_extra_facts_never_take_space_from_another_section(monkeypatch):
    when = datetime(2024, 3, 1, tzinfo=UTC)
    episode = EpisodeSearchResult(7, "s", "John chose Python. " * 8, when, when, "u", 0.1)
    store = _FactStore([_fact(n, 0.9) for n in range(60)], [episode])
    result = _retrieve(monkeypatch, store, failures=["Failed action: deploy"], max_tokens=300)
    assert "Failed action: deploy" in result["context"]
    assert "Episode 7:" in result["context"]
    assert 15 <= len(_shown(result)) < 60


def test_the_first_facts_come_before_failures_when_space_is_short(monkeypatch):
    facts = [_fact(n, 0.9) for n in range(15)]
    result = _retrieve(
        monkeypatch, _FactStore(facts), failures=["Failed action: deploy"], max_tokens=_cost(facts)
    )
    assert len(_shown(result)) == 15
    assert "Failed action: deploy" not in result["context"]


@pytest.mark.parametrize("fact", [
    _fact(1, 0.2),
    _fact(1, 0.9, text="The user is asking which SAT score to send."),
])
def test_weak_facts_and_questions_come_after_failures_when_space_is_short(monkeypatch, fact):
    result = _retrieve(
        monkeypatch, _FactStore([fact]), failures=["Failed action: deploy"], max_tokens=_cost([fact])
    )
    assert "Failed action: deploy" in result["context"]
    assert _shown(result) == []


def test_questions_do_not_move_less_similar_facts_ahead_of_an_episode(monkeypatch):
    """Room that questions give up goes to every section, not to the next facts."""
    when = datetime(2024, 3, 1, tzinfo=UTC)
    episode = EpisodeSearchResult(7, "s", "John chose Python. " * 8, when, when, "u", 0.1)
    questions = [_fact(n, 0.9, text="The user asked why.") for n in range(5)]
    said = [_fact(n, 0.8, text=f"The user said {'a lot ' * 8}{n}.") for n in range(5, 25)]
    store = _FactStore([*questions, *said], [episode])
    result = _retrieve(monkeypatch, store, max_tokens=_cost([*questions, *said[:10]]) + 60)
    assert "Episode 7:" in result["context"]
    assert result["warnings"] == []


def test_statements_ranked_below_many_questions_are_still_found(monkeypatch):
    questions = [_fact(n, 0.8, text=f"The user is asking about essay {n}.") for n in range(60)]
    said = [_fact(n, 0.7, text=f"The user scored {n} in a test.") for n in range(60, 80)]
    shown = _shown(_retrieve(monkeypatch, _FactStore([*questions, *said]), max_tokens=200))
    assert shown and min(shown) >= 60


def test_a_long_extra_fact_does_not_cost_the_shorter_ones_after_it(monkeypatch):
    monkeypatch.setattr(retrieval.settings, "retrieval_max_facts", 1)
    store = _FactStore([_fact(1, 0.9), _fact(2, 0.8, text="word " * 400), _fact(3, 0.7)])
    assert _shown(_retrieve(monkeypatch, store, max_tokens=60)) == [1, 3]


def test_a_weak_fact_does_not_replace_the_latest_conversation(monkeypatch):
    """When no recent message fits, one is returned anyway. An extra fact must not stop that."""
    recent = [{"role": "user", "content": "We were talking about the essay. " * 12}]
    store = _FactStore([_fact(1, 0.2)])
    result = _retrieve(monkeypatch, store, recent=recent, max_tokens=50)
    assert [source["type"] for source in result["sources"]] == ["recent_message"]
    assert result["status"] == "degraded"
    assert _shown(_retrieve(monkeypatch, store, max_tokens=50)) == [1]


def test_leaving_out_extra_facts_is_not_reported_as_truncation(monkeypatch):
    store = _FactStore([_fact(n, 0.9) for n in range(60)])
    result = _retrieve(monkeypatch, store, max_tokens=300)
    assert 15 <= len(_shown(result)) < 60
    assert result["warnings"] == []


def test_dropping_one_of_the_first_facts_is_reported_as_truncation(monkeypatch):
    store = _FactStore([_fact(n, 0.9) for n in range(15)])
    assert _retrieve(monkeypatch, store, max_tokens=60)["warnings"]


def test_weakly_similar_facts_use_spare_room_and_unrelated_ones_do_not(monkeypatch):
    store = _FactStore([_fact(1, 0.9), _fact(2, 0.2), _fact(3, 0.05)])
    assert _shown(_retrieve(monkeypatch, store)) == [1, 2]


def test_weakly_similar_facts_still_get_their_section_when_nothing_is_strong(monkeypatch):
    result = _retrieve(
        monkeypatch, _FactStore([_fact(1, 0.2)]), failures=["Failed action: deploy"]
    )
    assert result["context"].index("Relevant Facts:") < result["context"].index("Known Failures:")


def test_enough_facts_are_fetched_to_fill_a_large_limit(monkeypatch):
    store = _FactStore([_fact(n, 0.9) for n in range(600)])
    result = _retrieve(monkeypatch, store, max_tokens=6000)
    tokens = retrieval._count_tokens(result["context"])
    assert 5900 < tokens <= 6000


def test_each_line_of_a_request_is_searched_as_well_as_the_whole(monkeypatch):
    store = _FactStore([])
    _retrieve(monkeypatch, store, query="About food\n\n  and music  \nfor a database")
    (call,) = store.calls
    assert call["query_embedding"] == [0.0, 0.0, 0.0, 1.0]
    assert call["line_embeddings"] == _TopicEmbedder().encode(["food", "music", "database"])
    assert call["user_id"] == "u"


def test_a_one_line_request_is_searched_once(monkeypatch):
    store = _FactStore([])
    _retrieve(monkeypatch, store, query="\nabout food\n")
    (call,) = store.calls
    assert call["line_embeddings"] == []


def test_a_very_long_request_is_searched_in_a_limited_number_of_parts(monkeypatch):
    lines = [f"line {n}" for n in range(1000)]
    parts = retrieval._query_parts("\n".join(lines))
    assert len(parts) <= retrieval.MAX_QUERY_PARTS
    assert "\n".join(parts).splitlines() == lines


def test_the_context_never_exceeds_the_limit():
    """Lines are counted one by one, so their sum must not undercount the document."""
    samples = [
        "[2024-03-01] The user paid $1,249.99.", "ends in a word", "  indented", "trailing  ",
        "naïve café 東京 🎉", "two\nlines", "code: x = {'a': [1, 2]}\n", "...", "\t- item",
    ]
    for shift in range(len(samples)):
        lines = (samples[shift:] + samples[:shift]) * 6
        sections = [
            (title, lines, [{} for _ in lines]) for title in ("User Profile", "Relevant Facts")
        ]
        for limit in (30, 101, 250, 333):
            context, _sources, _cut = retrieval._merge_sections(sections, max_tokens=limit)
            assert retrieval._count_tokens(context) <= limit


def test_a_document_that_just_fits_is_returned_whole():
    sections = [
        (title, [f"{title} line {n}." for n in range(3)], [{}] * 3)
        for title in ("Recent Conversation", "User Profile", "Relevant Facts", "Known Failures",
                      "Relevant Past Episodes", "Proactive Context")
    ]
    whole, _sources, _cut = retrieval._merge_sections(sections, max_tokens=10_000)
    size = retrieval._count_tokens(whole)
    for limit in range(size, size + 12):
        assert retrieval._merge_sections(sections, max_tokens=limit)[::2] == (whole, False)
    smaller, _sources, cut = retrieval._merge_sections(sections, max_tokens=size - 1)
    assert cut and retrieval._count_tokens(smaller) < size


def test_line_endings_that_cost_more_before_a_section_break_stay_within_the_limit():
    """`"";` and one line break are a single token. With two line breaks they are three."""
    titles = ("Recent Conversation", "Relevant Facts", "Known Failures", "Relevant Past Episodes")
    for line in ('x ="";', ' ="";', "done\r"):
        for limit in range(10, 45):
            context, _sources, _cut = retrieval._merge_sections(
                [(title, [line], [{}]) for title in titles], max_tokens=limit
            )
            assert retrieval._count_tokens(context) <= limit


def test_text_that_looks_like_a_tokenizer_marker_is_counted_as_text():
    text = "<|endoftext|> " + "東京" * 300
    assert retrieval._count_tokens(text) > 300


def test_the_database_scores_a_fact_by_its_best_match():
    """CI has no database, so this reads the SQL. The store tests check the result."""
    statements = []

    class Session:
        def execute(self, statement):
            statements.append(str(statement.compile(dialect=postgresql.dialect())))
            return SimpleNamespace(mappings=lambda: [])

    PostgresStore(Session()).search_facts([0.0] * 384, "s", line_embeddings=[[0.0] * 384] * 2)
    selected = statements[0].split("FROM")[0]
    assert "least(" in selected
    assert selected.count("<=>") == 3


def test_questions_the_user_asked_wait_behind_what_they_said(monkeypatch):
    """Extraction also keeps questions. They are only worth room that is left over."""
    monkeypatch.setattr(retrieval.settings, "retrieval_max_facts", 1)
    question = _fact(1, 0.9, text="The user is asking which SAT score to send.")
    said = [_fact(2, 0.5, text="The user scored 1480."), _fact(3, 0.3, text="The user likes art.")]
    store = _FactStore([question, *said])
    assert _shown(_retrieve(monkeypatch, store)) == [1, 2, 3]
    assert _shown(_retrieve(monkeypatch, store, max_tokens=45)) == [2, 3]


@pytest.mark.parametrize("text", [
    "The user is asking about managing chronic sinusitis.",
    "The user is wondering if the two tanks need the same temperature.",
    "The user is curious about the Xbox Series X.",
    "The user is looking for advice on how to stay motivated.",
    "The user is seeking tips on a home recording studio.",
    "The user asked whether the essay is too long.",
    "The user wants to know how much to cut.",
    "User asks for recommendations on fish food.",
])
def test_recognises_a_question_stored_as_a_fact(text):
    assert retrieval._is_question(text)


@pytest.mark.parametrize("text", [
    "The user asked their landlord to fix the sink.",
    "The user asked for a raise in March.",
    "The user is looking for a new apartment in Queens.",
    "The user is seeking a part-time job.",
    "The user plans to ask their doctor about the colonoscopy.",
    "The user wants to study marine biology.",
    "Rachel asked for dinner on the second day serving BBQ.",
    "The user's sister is wondering about moving.",
    "The user is asking their landlord to fix the sink.",
    "The user is asking for a raise in March.",
    "The user is asking $450,000 for the house.",
    "The user was asked if she could lead the project.",
    "The user has been asked about moving to Denver by her boss.",
    "The user needs help getting out of bed since the surgery.",
    "The user needs information from HR before March 3.",
    "The user was curious as a child.",
])
def test_statements_about_the_users_life_are_not_questions(text):
    assert not retrieval._is_question(text)
