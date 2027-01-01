"""Data loading, lookup tools, plan parsing and scoring for the travel tasks."""

from __future__ import annotations

import pytest

from evals.memoryarena import dataset, travel
from tests.memoryarena_fixtures import MEI, TRIP, D, write_data


@pytest.fixture
def trip(tmp_path):
    return dataset.load_trips(write_data(tmp_path))[0]


@pytest.fixture
def catalogue(tmp_path):
    return travel.Catalogue.load(write_data(tmp_path))


class TestLoading:
    def test_trip_has_a_first_traveller_and_the_rest_in_order(self, trip):
        assert (trip.id, trip.days) == ("7", 2)
        assert trip.first.name == "Olga"
        assert [t.name for t in trip.others] == ["Ravi", "Mei"]
        assert trip.others[1].plan[(1, "dinner")] == f"Harbour Grill, {D}"

    def test_changed_download_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.setattr(dataset, "_fetch", lambda url: b"tampered")
        with pytest.raises(dataset.ChecksumError, match="group_travel.jsonl"):
            dataset.ensure_data(tmp_path)
        assert not (tmp_path / "group_travel.jsonl").exists()

    def test_sample_is_balanced_repeatable_and_grows(self, trip):
        from dataclasses import replace

        trips = [replace(trip, id=f"{d}-{i}", days=d) for d in (3, 5, 7) for i in range(9)]
        small = dataset.sample_trips(trips, per_length=1, seed=7)
        large = dataset.sample_trips(trips, per_length=3, seed=7)
        assert [t.days for t in small] == [3, 5, 7]
        assert small == dataset.sample_trips(trips, per_length=1, seed=7)
        assert large[:3] == small
        assert [t.days for t in large] == [3, 5, 7] * 3


class TestLookups:
    def test_restaurants_filter_by_cuisine_price_and_rating(self, catalogue):
        find = catalogue.tools()[0]
        text, failed = find.call({"city": D, "cuisines": ["seafood"], "max_price": 50})
        assert not failed
        assert "Pier, The" in text and "$45" in text
        assert "Harbour Grill" not in text and "Far Diner" not in text

    def test_stays_filter_by_name_to_find_a_price(self, catalogue):
        find = catalogue.tools()[1]
        text, _ = find.call({"city": "Dover", "name": "loft on main"})
        assert "$200" in text and "Entire home/apt" in text and "No pets" in text
        assert "Quiet Room" not in text

    def test_no_match_says_so(self, catalogue):
        text, failed = catalogue.tools()[0].call({"city": "Atlantis"})
        assert not failed
        assert "No restaurants" in text


class TestParsing:
    def test_markdown_and_chatter_are_tolerated(self):
        text = (
            "Here is the plan.\n\n**Day 1:**\n- **Breakfast:** -\n"
            f"* Dinner: Harbour Grill, {D}\n\n### Day 2 (Dover)\n"
            f"Lunch: Pier, The, {D}\nAccommodation: -"
        )
        assert travel.parse_plan(text) == {
            (1, "breakfast"): "-", (1, "dinner"): f"Harbour Grill, {D}",
            (2, "lunch"): f"Pier, The, {D}", (2, "accommodation"): "-",
        }

    def test_text_without_a_plan_gives_nothing(self):
        assert travel.parse_plan("I need more details.") == {}


class TestRequests:
    def test_each_line_is_tied_to_a_slot_and_to_memory(self, trip):
        assert travel.requested_slots(trip.others[1].request, {"Olga", "Ravi"}) == {
            (1, "dinner"): True,
            (1, "accommodation"): True,
            (2, "lunch"): False,
        }

    def test_the_slot_being_compared_against_is_not_the_target(self):
        request = (
            "I am Mary.\nI'm going on this trip with Zoey and Aurora.\n"
            "For dinner on the first day, I want a place that costs at least 10% more "
            "than Zoey's third-day lunch and serves Cafe cuisine.\n\n"
            "On the third day, I'd like dinner at a place with a rating within 0.5 of "
            "Aurora's lunch and costing at least 50% less."
        )
        assert travel.requested_slots(request, {"Zoey", "Aurora"}) == {
            (1, "dinner"): True, (3, "dinner"): True,
        }


class TestReferences:
    def test_joining_someone_refers_to_the_same_meal(self, trip):
        refs = travel.references(trip.others[1].request, {"Olga", "Ravi"})
        assert refs[(1, "dinner")] == [("Ravi", 1, "dinner")]
        assert refs[(1, "accommodation")] == [("Olga", 1, "accommodation")]
        assert refs[(2, "lunch")] == []

    @pytest.mark.parametrize(("line", "expected"), [
        ("For dinner on the first day, I want a place cheaper than Zoey's third-day lunch.",
         {(1, "dinner"): [("Zoey", 3, "lunch")]}),
        ("On the third day, I'd like dinner at a place rated within 0.5 of Aurora's lunch.",
         {(3, "dinner"): [("Aurora", 3, "lunch")]}),
        ("For my second-day accommodation, I want a place that costs more than Zoey's.",
         {(2, "accommodation"): [("Zoey", 2, "accommodation")]}),
        ("For dinner on day 7, I'd like a Tea restaurant within $15 of Zoey's breakfast "
         "on day 4.", {(7, "dinner"): [("Zoey", 4, "breakfast")]}),
        ("On day 5, I'd like to join Aurora for lunch.",
         {(5, "lunch"): [("Aurora", 5, "lunch")]}),
    ])
    def test_phrasings_in_the_data(self, line, expected):
        request = f"I am Mary.\nI'm going on this trip with Zoey and Aurora.\n{line}"
        assert travel.references(request, {"Zoey", "Aurora"}) == expected


class TestFinding:
    """Is a remembered choice in the recalled text, and tied to the right person?"""

    GROUP = ("Olga", "Ravi", "Mei")

    def test_a_record_of_a_choice_names_the_person_every_time(self, trip):
        text = travel.record("Ravi", trip.others[0].request, trip.others[0].plan)
        assert "I want a BBQ place rated above 4.2." in text
        assert travel.attributed(text, "Ravi", f"Harbour Grill, {D}", self.GROUP)
        assert not travel.attributed(text, "Mei", f"Harbour Grill, {D}", self.GROUP)

    @pytest.mark.parametrize("index", [None, 0])
    def test_a_record_never_speaks_as_the_traveller(self, trip, index):
        # "I am Ravi" would make MemCache rename the user after each traveller.
        person = trip.first if index is None else trip.others[index]
        text = travel.record(person.name, person.request, person.plan)
        assert "I am O" not in text and "I am R" not in text
        assert f"asked for and what I booked for {person.name}" in text

    def test_a_venue_without_its_person_is_not_enough(self):
        text = "The user is named Ravi.\nOn day 1 the user's dinner is at Harbour Grill."
        assert not travel.attributed(text, "Ravi", f"Harbour Grill, {D}", self.GROUP)

    def test_a_title_covers_the_lines_under_it(self):
        text = "[Ravi's session]\nDay 1\nDinner: Harbour Grill"
        assert travel.attributed(text, "Ravi", f"Harbour Grill, {D}", self.GROUP)

    def test_the_nearest_name_owns_the_venue(self):
        text = "Ravi's day 1 dinner: Noodle Yard\nOlga's day 1 dinner: Harbour Grill"
        assert not travel.attributed(text, "Ravi", f"Harbour Grill, {D}", self.GROUP)

    def test_a_summary_that_names_others_is_settled_only_by_the_upper_bound(self):
        # Ravi's own dinner, but Mei is the last name before the venue.
        text = "Ravi asked for the same stay as Mei. His dinner is at Harbour Grill."
        venue = f"Harbour Grill, {D}"
        assert not travel.attributed(text, "Ravi", venue, self.GROUP)
        assert travel.attributed(text, "Ravi", venue, self.GROUP, same_line=True)
        assert not travel.attributed(text, "Olga", venue, self.GROUP, same_line=True)

    def test_the_upper_bound_includes_headings_but_not_other_lines(self):
        venue = f"Harbour Grill, {D}"
        titled = "[Ravi's session]\nDinner: Harbour Grill"
        assert travel.attributed(titled, "Ravi", venue, self.GROUP, same_line=True)
        apart = "Ravi's lunch: Noodle Yard\nOlga's dinner: Harbour Grill"
        assert not travel.attributed(apart, "Ravi", venue, self.GROUP, same_line=True)


class TestVenueMatch:
    @pytest.mark.parametrize("answer", [
        f"Pier, The, {D}", "Pier, The, Dover", "pier the, dover (Delaware)", "Pier, The",
    ])
    def test_formatting_differences_are_accepted(self, answer):
        assert travel.same_venue(answer, f"Pier, The, {D}")

    @pytest.mark.parametrize("answer", ["", "-", "Pier, The, Salem", None])
    def test_missing_or_wrong_city_is_not(self, answer):
        assert not travel.same_venue(answer, f"Pier, The, {D}")

    def test_a_different_venue_in_the_same_city_is_not(self):
        # The published similarity accepts this pair because of the shared suffix.
        wrong, gold = "Sudarshan, San Francisco(California)", "Zaika, San Francisco(California)"
        assert travel.published_match(wrong, gold)
        assert not travel.same_venue(wrong, gold)

    def test_both_empty_match(self):
        assert travel.same_venue("-", "-")


class TestScoring:
    def test_gold_plan_scores_everything(self, trip):
        score = travel.score(trip, 1, trip.others[1].plan)
        assert (score.changed, score.changed_right) == (3, 3)
        assert (score.memory, score.memory_right) == (2, 2)
        assert score.published_right == score.published_total == 3
        assert score.passed

    def test_first_travellers_plan_scores_nothing(self, trip):
        score = travel.score(trip, 1, trip.first.plan)
        assert (score.changed_right, score.memory_right, score.passed) == (0, 0, False)

    def test_only_the_self_contained_slot_right(self, trip):
        plan = {**trip.first.plan, (2, "lunch"): MEI[1]["lunch"]}
        score = travel.score(trip, 1, plan)
        assert (score.changed_right, score.memory_right) == (1, 0)

    def test_empty_answer_scores_nothing(self, trip):
        score = travel.score(trip, 0, {})
        assert (score.changed, score.changed_right, score.passed) == (1, 0, False)


def test_question_gives_every_agent_the_cities_but_not_the_choices(trip):
    text = travel.question(trip, 1)
    assert "Day 1: Dover(Delaware)" in text
    assert TRIP["questions"][1] in text
    assert "Noodle Yard" not in text and "Harbour Grill" not in text
