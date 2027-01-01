"""Playing trips through the agents: carry-forward, resuming, failures and cost."""

from __future__ import annotations

import pytest

from agents.llm import ModelError, Reply, Usage
from agents.memory import FullHistory, MemoryUnavailable, NoMemory
from evals.memoryarena import dataset, report, runner, travel
from tests.memoryarena_fixtures import TRIP, write_data


@pytest.fixture
def trips(tmp_path):
    second = {**TRIP, "id": 8}
    return dataset.load_trips(write_data(tmp_path / "data", [TRIP, second]))


def plan_text(plan) -> str:
    days = sorted({d for d, _ in plan})
    return "\n".join(
        f"Day {d}:\n" + "\n".join(
            f"{s.capitalize()}: {plan[(d, s)]}" for s in dataset.SLOTS) for d in days)


class FakeModel:
    """Answers with the plan `choose` returns for the request it is shown."""

    name = "fake"

    def __init__(self, choose, cost=0.0, paid=False):
        self.choose, self.cost, self.paid = choose, cost, paid
        self.prompts: list[str] = []

    def reply(self, *, system, messages, tools=(), on_text=None):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        text = plan_text(self.choose(prompt))
        return Reply(text, {"role": "assistant", "content": text},
                     usage=Usage(100, 10, self.cost))

    def tool_messages(self, results):
        return []


def right(trips):
    def choose(prompt):
        return next(t.plan for t in trips[0].others if t.request in prompt)
    return choose


def play(trips, tmp_path, model=None, memories=None, **kwargs):
    memories = memories or {"no_memory": NoMemory, "full_history": FullHistory}
    return runner.run(
        trips, memories, tmp_path / "run.jsonl", model=model, **kwargs)


class TestRecallCheck:
    def test_measures_memory_without_a_model(self, trips, tmp_path):
        rows = {r["agent"]: r for r in play(trips[:1], tmp_path).rows}
        full, none = rows["full_history"], rows["no_memory"]
        # Mei's request depends on Ravi's dinner and on Olga's stay.
        assert [(t["needed"], t["found"]) for t in full["travellers"]] == [(0, 0), (2, 2)]
        assert [(t["needed"], t["found"]) for t in none["travellers"]] == [(0, 0), (2, 0)]
        assert [t["found_most"] for t in full["travellers"]] == [0, 2]
        assert full["travellers"][1]["changed"] is None
        assert full["model"] is None


class TestAgents:
    def test_right_answers_score_and_are_remembered(self, trips, tmp_path):
        model = FakeModel(right(trips))
        rows = play(trips[:1], tmp_path, model,
                    {"full_history": FullHistory}, catalogue=None).rows
        ravi, mei = rows[0]["travellers"]
        assert (ravi["changed_right"], mei["changed_right"]) == (1, 3)
        assert mei["passed"]
        assert "Ravi's day 1 dinner: Harbour Grill" in model.prompts[1]

    def test_a_wrong_answer_is_what_later_travellers_see(self, trips, tmp_path):
        model = FakeModel(lambda prompt: trips[0].first.plan)
        play(trips[:1], tmp_path, model, {"full_history": FullHistory})
        assert "Ravi's day 1 dinner: Noodle Yard" in model.prompts[1]
        assert "Harbour Grill" not in model.prompts[1]

    def test_gold_history_keeps_mistakes_from_spreading(self, trips, tmp_path):
        model = FakeModel(lambda prompt: trips[0].first.plan)
        play(trips[:1], tmp_path, model, {"full_history": FullHistory}, history="gold")
        assert "Ravi's day 1 dinner: Harbour Grill" in model.prompts[1]


class Broken(NoMemory):
    def recall(self, *args):
        raise MemoryUnavailable("store is down")


class TestFailures:
    def test_one_failing_agent_does_not_stop_the_others(self, trips, tmp_path):
        rows = play(trips[:1], tmp_path,
                    memories={"bad": Broken, "full_history": FullHistory}).rows
        by = {r["agent"]: r for r in rows}
        assert "store is down" in by["bad"]["error"]
        assert by["full_history"]["error"] is None

    def test_everything_failing_stops_the_run(self, trips, tmp_path):
        def broken(prompt):
            raise ModelError("Claude rejected the API key.")

        result = play(trips, tmp_path, FakeModel(broken))
        assert "API key" in result.stopped
        assert {r["trip"] for r in result.rows} == {"7"}

    def test_resume_repeats_only_what_failed(self, trips, tmp_path):
        play(trips[:1], tmp_path, memories={"bad": Broken, "full_history": FullHistory})
        started = []
        result = play(trips[:1], tmp_path,
                      memories={"bad": NoMemory, "full_history": FullHistory},
                      progress=lambda trip, agent: started.append(agent))
        assert started == ["bad"]
        assert all(r["error"] is None for r in result.rows)

    def test_resuming_with_other_settings_is_refused(self, trips, tmp_path):
        play(trips[:1], tmp_path)
        with pytest.raises(ValueError, match="different settings"):
            play(trips[:1], tmp_path, history="own", model=FakeModel(right(trips)))


class TestSpending:
    def test_paid_model_needs_a_limit(self, trips, tmp_path):
        with pytest.raises(ValueError, match="spending limit"):
            play(trips, tmp_path, FakeModel(right(trips), paid=True))

    def test_stops_before_a_trip_that_would_pass_the_limit(self, trips, tmp_path):
        # Each trip costs 2 agents x 2 travellers x $1.
        model = FakeModel(right(trips), cost=1.0, paid=True)
        result = play(trips, tmp_path, model, max_usd=6.0)
        assert result.spent == 4.0
        assert "limit" in result.stopped
        assert {r["trip"] for r in result.rows} == {"7"}

    def test_stops_inside_the_first_trip_when_it_has_to(self, trips, tmp_path):
        model = FakeModel(right(trips), cost=1.0, paid=True)
        result = play(trips, tmp_path, model, max_usd=1.0, workers=1)
        assert result.spent == 1.0
        assert any("spending limit" in (r["error"] or "") for r in result.rows)


def recall_row(trip, agent, travellers, budget=100) -> dict:
    """One finished recall-check row from (needed, found, found_most, tokens)."""
    fields = ("needed", "found", "found_most", "recalled_tokens")
    return {"key": f"{trip}/{agent}", "trip": str(trip), "days": 3, "agent": agent,
            "error": None, "model": None, "history": "gold", "recall_tokens": budget,
            "travellers": [dict(zip(fields, t, strict=True)) for t in travellers]}


class TestReport:
    def test_compares_only_trips_every_agent_finished(self, trips, tmp_path):
        play(trips[:1], tmp_path)
        play(trips[1:], tmp_path, memories={"no_memory": Broken, "full_history": FullHistory})
        rows = runner.load_results(tmp_path / "run.jsonl")
        summary = report.summarize(rows)
        assert summary["trips"] == 1
        assert summary["excluded"] == ["8"]
        assert summary["agents"]["full_history"]["recall"] == 1.0
        assert summary["agents"]["no_memory"]["recall"] == 0.0

    def test_scores_average_over_travellers_then_trips(self, trips, tmp_path):
        model = FakeModel(lambda p: right(trips)(p) if "I am Ravi" in p
                          else trips[0].first.plan)
        play(trips, tmp_path, model, {"full_history": FullHistory})
        agent = report.summarize(runner.load_results(tmp_path / "run.jsonl"))["agents"][
            "full_history"]
        assert agent["constraint"] == pytest.approx(0.5)   # Ravi 1/1, Mei 0/3
        assert agent["memory_slots"] == 0.0
        assert agent["own_slots"] == pytest.approx(0.5)    # Ravi 1/1, Mei 0/1
        assert agent["traveller_pass"] == pytest.approx(0.5)
        assert agent["trip_pass"] == 0.0

    def test_markdown_states_the_setup_and_its_limits(self, trips, tmp_path):
        play(trips, tmp_path)
        text = report.render(report.summarize(
            runner.load_results(tmp_path / "run.jsonl")), command="run it")
        assert "CC-BY-4.0" in text and "arXiv" in text
        assert "full_history" in text and "run it" in text
        assert "—" not in text and "–" not in text

    def test_recall_is_the_share_of_all_needed_choices(self):
        # Averaging travellers would give 75%: one needs 1 choice, the other 4.
        rows = [recall_row(1, "memcache", [(1, 1, 1, 90), (4, 2, 3, 90)])]
        agent = report.summarize(rows)["agents"]["memcache"]
        assert (agent["found"], agent["found_most"], agent["needed"]) == (3, 4, 5)
        assert agent["recall"] == pytest.approx(0.6)
        assert agent["recall_most"] == pytest.approx(0.8)

    def test_a_range_is_shown_only_when_the_scorer_is_unsure(self):
        rows = [recall_row(1, "memcache", [(5, 3, 4, 90)]),
                recall_row(1, "full_history", [(5, 5, 5, 90)])]
        text = report.render(report.summarize(rows), command="x")
        assert "| memcache | 60% to 80% (3 to 4 of 5) |" in text
        assert "| full_history | 100% (5 of 5) |" in text

    def test_few_trips_get_a_range_and_not_an_interval(self):
        rows = [r for t, ours in enumerate((1, 2, 3), 1) for r in (
            recall_row(t, "memcache", [(4, ours, ours, 90)]),
            recall_row(t, "vector_search", [(4, 4, 4, 90)]))]
        summary = report.summarize(rows)
        gap = summary["differences"]["vector_search"]
        assert (gap["low"], gap["high"], gap["interval"]) == (-0.75, -0.25, False)
        text = report.render(summary, command="x")
        assert "too few trips for a confidence interval" in text and "95%" not in text

    def test_ten_trips_get_an_interval(self):
        rows = [r for t in range(10) for r in (
            recall_row(t, "memcache", [(4, t % 3, t % 3, 90)]),
            recall_row(t, "vector_search", [(4, 4, 4, 90)]))]
        summary = report.summarize(rows)
        assert summary["differences"]["vector_search"]["interval"]
        assert "95% bootstrap interval" in report.render(summary, command="x")

    def test_histories_longer_than_the_budget_are_shown_apart(self):
        # With 100 tokens, the first history fits whole and the second does not.
        rows = [recall_row(1, "vector_search", [(2, 2, 2, 80), (4, 1, 1, 100)]),
                recall_row(1, "full_history", [(2, 2, 2, 80), (4, 4, 4, 400)])]
        summary = report.summarize(rows)
        assert summary["long_histories"] == {
            "travellers": 1, "with_needs": 2,
            "agents": {"vector_search": [1, 1, 4], "full_history": [4, 4, 4]}}
        text = report.render(summary, command="x")
        assert "vector_search 25% (1 of 4)" in text

    def test_without_full_history_the_long_histories_are_unknown(self):
        rows = [recall_row(1, "vector_search", [(2, 2, 2, 80)])]
        assert report.summarize(rows)["long_histories"] is None

    def test_a_recall_check_does_not_claim_that_agents_ran(self, trips, tmp_path):
        play(trips, tmp_path)
        text = report.render(report.summarize(
            runner.load_results(tmp_path / "run.jsonl")), command="x")
        assert "same LangGraph graph" not in text and "Published similarity" not in text
        assert "measures recall and not planning" in text
        model = FakeModel(right(trips))
        answered = runner.run(trips, {"full_history": FullHistory}, tmp_path / "m.jsonl",
                              model=model)
        text = report.render(report.summarize(answered.rows), command="x")
        assert "same LangGraph graph" in text
        assert "measures recall and not planning" not in text

    def test_nothing_finished_is_reported_as_such(self, trips, tmp_path):
        play(trips[:1], tmp_path, memories={"a": Broken})
        text = report.render(report.summarize(
            runner.load_results(tmp_path / "run.jsonl")), command="x")
        assert "No trip was completed by every agent" in text


def test_user_ids_stay_inside_the_eval_prefix(trips):
    assert runner.user_id(trips[0]).startswith("demo-ui-eval-")


def test_question_text_is_what_the_agent_was_asked(trips, tmp_path):
    model = FakeModel(right(trips))
    play(trips[:1], tmp_path, model, {"no_memory": NoMemory})
    assert model.prompts[0] == travel.question(trips[0], 0)
