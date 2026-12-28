"""Regex and pure helpers for graph extraction."""

import pytest

from app.services.graph_extraction import extract_decisions_preferences_regex


def test_extract_decisions_preferences_regex():
    text = (
        "We decided to use PostgreSQL for storage. "
        "I prefer dark mode and love Python."
    )
    dec, pref = extract_decisions_preferences_regex(text)
    assert any("PostgreSQL" in d for d in dec)
    assert any("dark mode" in p.lower() for p in pref)


@pytest.mark.parametrize(
    "text",
    [
        "Can you suggest apps like Mint for budgeting?",
        "I'd like to know more about filmmaking.",
        "I would love to learn how to bake.",
        "I love the idea of theme nights!",
        "I like how you organized the list.",
        "I love that suggestion, thanks!",
        "Do you prefer tea or coffee?",
    ],
)
def test_requests_and_reactions_are_not_preferences(text):
    assert extract_decisions_preferences_regex(text)[1] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I prefer async standups.", "async standups"),
        ("I'd prefer to meet before noon.", "meet before noon"),
        ("I really love pasta.", "pasta"),
        ("We like short meetings.", "short meetings"),
        ("My manager prefers email.", "email"),
        ("Prefers dark mode.", "dark mode"),
        ("I prefer dark mode, can you suggest a theme?", "dark mode"),
    ],
)
def test_stated_preferences_are_kept(text, expected):
    assert extract_decisions_preferences_regex(text)[1] == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "I picked up some milk at Walmart today.",
        "We'll have kids and seniors in the group.",
        "Do you think we will ever have space hotels?",
        "Should we go with what they decided to do next?",
        "Thanks, I'll use that.",
        "I'll go with your suggestion.",
        "I'll use these tips tomorrow.",
    ],
)
def test_errands_plans_and_questions_are_not_decisions(text):
    assert extract_decisions_preferences_regex(text)[0] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("chose ClickHouse for the database", "ClickHouse for the database"),
        ("We'll go with Postgres.", "Postgres"),
        ("We will use Kafka for events.", "Kafka for events"),
        ("I picked the blue one.", "the blue one"),
        ("We chose Postgres and I was wondering how to tune it?", "Postgres"),
        ("We chose Kafka for events, but how should I size it?", "Kafka for events"),
        ("I'm going with the Sony A7, any lens recommendations?", "the Sony A7"),
    ],
)
def test_stated_decisions_are_kept(text, expected):
    assert extract_decisions_preferences_regex(text)[0] == [expected]
