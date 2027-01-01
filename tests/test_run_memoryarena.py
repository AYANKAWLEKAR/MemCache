"""The benchmark command: what it refuses to start, and what it writes."""

from __future__ import annotations

from collections import namedtuple

import pytest

from agents.memory import FullHistory
from evals.memoryarena import dataset, runner
from scripts import run_memoryarena as cli
from tests.memoryarena_fixtures import TRIP, write_data

Usage = namedtuple("Usage", "total used free")


@pytest.fixture
def ready(monkeypatch, tmp_path):
    """Everything healthy, one invented trip, and an in-memory MemCache."""
    trips = dataset.load_trips(write_data(tmp_path / "data", [TRIP]))
    monkeypatch.setattr(cli, "ensure_data", lambda folder: None)
    monkeypatch.setattr(cli, "load_trips", lambda folder: trips)
    monkeypatch.setattr(cli, "service_problems", lambda: [])
    monkeypatch.setattr(cli, "names_in_use", lambda names, ignore_prefix: {})
    monkeypatch.setattr(cli, "reset_prefix_data", lambda names: resets.append(names))
    monkeypatch.setattr(cli, "memcache_memory", lambda **options: FullHistory())
    monkeypatch.setattr(cli, "minilm", lambda texts: [[1.0] + [0.0] * 383 for _ in texts])
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: Usage(1, 0, 50 * 2**30))
    resets: list[tuple[str, ...]] = []
    return ["--out-dir", str(tmp_path / "out"), "--per-length", "1"], resets


def test_recall_check_writes_a_report_without_a_model(ready, tmp_path, capsys):
    args, resets = ready
    assert cli.main(args) == 0
    report = next((tmp_path / "out").glob("memoryarena-*.md")).read_text()
    assert "recall check, no model" in report
    assert all(name in report for name in ("memcache", "vector_search", "full_history"))
    # Names are cleared before each trip, because a name belongs to one user.
    assert resets == [("olga", "ravi", "mei")]


def test_claude_without_a_limit_is_refused(ready, capsys):
    args, _ = ready
    assert cli.main([*args, "--model", "claude-opus-5-6"]) == 2
    assert "--max-usd" in capsys.readouterr().out


def test_a_name_owned_by_a_real_user_is_refused(ready, monkeypatch, capsys):
    args, resets = ready
    monkeypatch.setattr(cli, "names_in_use", lambda names, ignore_prefix: {"olga": "u-1"})
    assert cli.main(args) == 1
    assert "olga" in capsys.readouterr().out
    assert resets == []


def test_a_nearly_full_disk_is_refused(ready, monkeypatch, capsys):
    args, resets = ready
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: Usage(1, 1, 2**29))
    assert cli.main(args) == 1
    assert "disk" in capsys.readouterr().out
    assert resets == []


def test_an_unhealthy_stack_is_refused(ready, monkeypatch, capsys):
    args, _ = ready
    monkeypatch.setattr(cli, "service_problems", lambda: ["postgres: refused"])
    assert cli.main(args) == 1
    assert "postgres: refused" in capsys.readouterr().out


def test_agents_can_be_chosen_and_memcache_needs_no_stack_when_left_out(
        ready, monkeypatch, tmp_path):
    args, resets = ready
    monkeypatch.setattr(cli, "service_problems", lambda: ["down"])
    assert cli.main([*args, "--agents", "no_memory", "full_history"]) == 0
    assert "memcache" not in next(
        (tmp_path / "out").glob("*.jsonl")).read_text()
    assert resets == []


def test_the_budget_reaches_both_memories_and_the_report(ready, monkeypatch, tmp_path):
    args, _ = ready
    budgets = []
    monkeypatch.setattr(cli, "memcache_memory",
                        lambda **options: budgets.append(options["max_tokens"]) or FullHistory())
    assert cli.main([*args, "--recall-tokens", "40"]) == 0
    assert budgets == [40]
    out = tmp_path / "out"
    assert "at most 40 tokens" in next(out.glob("*.md")).read_text()
    rows = runner.load_results(next(out.glob("*.jsonl")))
    vector = next(r for r in rows if r["agent"] == "vector_search")
    assert all(t["recalled_tokens"] <= 40 for t in vector["travellers"])


def test_resuming_with_another_budget_is_refused(ready, tmp_path):
    args, _ = ready
    cli.main([*args, "--recall-tokens", "40"])
    path = next((tmp_path / "out").glob("*.jsonl"))
    with pytest.raises(ValueError, match="different settings"):
        cli.main([*args, "--resume", str(path)])
