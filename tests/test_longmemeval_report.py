"""Aggregation per ability per condition, and the report's required copy."""

from evals.longmemeval.report import render_markdown, summarize


def _row(qid, ability, correct_mem, correct_rag, error=None):
    outcomes = []
    for cond, correct in (("memcache", correct_mem), ("naive_rag", correct_rag)):
        outcomes.append(
            {
                "condition": cond,
                "answer": "x",
                "correct": correct,
                "judge_error": "unparseable" if correct is None and not error else None,
                "context_tokens": 100,
                "latency_seconds": 2.0,
                "tiers_used": ["L2"] if cond == "memcache" else [],
                "warnings": [],
                "error": None,
            }
        )
    return {
        "question_id": qid,
        "ability": ability,
        "question_type": ability,
        "question": "q",
        "gold_answer": "a",
        "seeded_sessions": 3,
        "outcomes": [] if error else outcomes,
        "error": error,
    }


def test_summarize_accuracy_per_ability():
    rows = [
        _row("q1", "multi-session", True, False),
        _row("q2", "multi-session", False, False),
        _row("q3", "abstention", True, True),
    ]
    s = summarize(rows)
    ms = s["by_ability"]["multi-session"]
    assert ms["memcache"]["accuracy"] == 0.5
    assert ms["memcache"]["judged"] == 2
    assert s["overall"]["memcache"]["accuracy"] == 2 / 3
    assert s["overall"]["naive_rag"]["accuracy"] == 1 / 3


def test_summarize_excludes_unjudged_from_accuracy():
    rows = [_row("q1", "multi-session", True, None)]
    s = summarize(rows)
    assert s["overall"]["naive_rag"]["judged"] == 0
    assert s["overall"]["naive_rag"]["judge_errors"] == 1


def test_render_markdown_contains_caveat_and_failures():
    rows = [
        _row("q1", "multi-session", True, False),
        _row("q9", "abstention", None, None, error="RuntimeError: boom"),
    ]
    md = render_markdown(rows, "LongMemEval, test")
    assert "not comparable to the paper's leaderboard" in md
    assert "q9" in md and "RuntimeError: boom" in md
    assert "memcache" in md and "naive_rag" in md


def test_summarize_and_render_accept_legacy_rows_without_new_fields():
    """A checkpoint row written before context/source_counts/facts_stored/
    evidence_facts existed must still summarize and render."""
    rows = [
        _row("q1", "multi-session", True, False),
        _row("q2", "abstention", True, True),
    ]
    assert rows
    assert "facts_stored" not in rows[0]
    assert "context" not in rows[0]["outcomes"][0]
    assert "source_counts" not in rows[0]["outcomes"][0]
    assert "evidence_facts" not in rows[0]
    s = summarize(rows)
    assert s["n_questions"] == len(rows)
    render_markdown(rows, "legacy check")


def test_report_states_how_many_questions_were_scored():
    incomplete = _row("q2", "abstention", True, True)
    incomplete["outcomes"][0].update(error="ConnectError: x", correct=None)
    md = render_markdown([_row("q1", "multi-session", True, False), incomplete], "t")
    assert "50-question" not in md
    assert "1 of 2 questions were scored for both conditions" in md


def test_paired_comparison_uses_only_questions_scored_for_both():
    rows = [_row(f"w{i}", "multi-session", True, False) for i in range(7)]
    rows += [_row("l", "multi-session", False, True), _row("tie", "abstention", True, True)]
    rows += [_row("unjudged", "abstention", True, None)]
    paired = summarize(rows)["paired"]
    assert (paired["n"], paired["memcache_only"], paired["naive_rag_only"]) == (9, 7, 1)
    # Exact two-sided McNemar: 2 * (C(8,0) + C(8,1)) / 2**8.
    assert paired["p_value"] == 18 / 256
    assert "p = 0.070" in render_markdown(rows, "t")


def test_paired_comparison_without_disagreement_has_p_of_one():
    assert summarize([_row("q", "abstention", True, True)])["paired"]["p_value"] == 1.0
