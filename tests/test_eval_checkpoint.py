"""The append-only results file shared by the long benchmarks."""

from evals.checkpoint import append_row, load_rows


def test_last_row_for_a_key_wins_in_first_seen_order(tmp_path):
    path = tmp_path / "deep" / "run.jsonl"
    for row in ({"id": "a", "n": 1}, {"id": "b", "n": 1}, {"id": "a", "n": 2}):
        append_row(path, row)
    assert load_rows(path, "id") == [{"id": "a", "n": 2}, {"id": "b", "n": 1}]


def test_torn_line_is_dropped_and_does_not_swallow_the_next_row(tmp_path):
    path = tmp_path / "run.jsonl"
    append_row(path, {"id": "a"})
    with open(path, "a") as f:
        f.write('{"id": "b", "tr')
    append_row(path, {"id": "c"})
    assert [r["id"] for r in load_rows(path, "id")] == ["a", "c"]


def test_missing_file_is_empty(tmp_path):
    assert load_rows(tmp_path / "none.jsonl", "id") == []
