"""Backdated ingestion: occurred_at flows from the API to the episode row."""

from datetime import UTC, datetime

from app.workers.tasks import _episode_times


def test_episode_times_uses_occurred_at():
    meta = {"occurred_at": "2023-05-20T02:21:00+00:00"}
    start, end = _episode_times(meta)
    assert start == end == datetime(2023, 5, 20, 2, 21, tzinfo=UTC)


def test_episode_times_defaults_to_now():
    before = datetime.now(UTC)
    start, end = _episode_times({})
    assert start == end
    assert start >= before


def test_episode_times_ignores_garbage():
    start, end = _episode_times({"occurred_at": "not-a-date"})
    assert start == end
    assert start.tzinfo is not None
