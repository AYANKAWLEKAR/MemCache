"""Judge prompt selection and verdict parsing."""

import pytest

from evals.longmemeval.judge import JudgeParseError, judge_prompt, parse_verdict


def test_prompt_selects_by_type():
    p = judge_prompt("multi-session", False, "Q", "A", "R")
    assert "contains the correct answer" in p
    assert "Question: Q" in p and "Correct Answer: A" in p and "Model Response: R" in p


def test_temporal_prompt_forgives_off_by_one():
    p = judge_prompt("temporal-reasoning", False, "Q", "A", "R")
    assert "off-by-one" in p


def test_knowledge_update_prompt():
    assert "updated answer" in judge_prompt("knowledge-update", False, "Q", "A", "R")


def test_preference_prompt_uses_rubric():
    assert "Rubric: A" in judge_prompt("single-session-preference", False, "Q", "A", "R")


def test_abstention_prompt_overrides_type():
    p = judge_prompt("multi-session", True, "Q", "A", "R")
    assert "unanswerable" in p


def test_unknown_type_raises():
    with pytest.raises(KeyError):
        judge_prompt("mystery-type", False, "Q", "A", "R")


def test_parse_verdict():
    assert parse_verdict("Yes") is True
    assert parse_verdict("yes, the response is correct") is True
    assert parse_verdict("No.") is False
    with pytest.raises(JudgeParseError):
        parse_verdict("The response is partially correct")
