"""The travel task: lookup tools, plan text, and scoring.

Written from the definitions in the MemoryArena paper (arXiv 2602.16313).

Two scores are kept for each slot. `same_venue` requires the right venue in
the right city. `published_match` follows the paper's text similarity, which
compares the city as part of the string: about one random wrong restaurant in
eight passes it when the city carries a state name. The first is the headline
and the second is reported beside it.
"""

from __future__ import annotations

import csv
import difflib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from agents.llm import Tool
from evals.memoryarena.dataset import SLOTS, Plan, Trip

MAX_ROWS = 80

SYSTEM_PROMPT = """\
You plan one traveller's meals and accommodation on a group trip.

The first traveller's plan is confirmed. Each later traveller joins with a \
request that changes some meals or stays. Any meal or stay the request does not \
mention stays the same as in the first traveller's plan. Requests often refer to \
what earlier travellers chose; notes from earlier sessions, when you have them, \
appear before the request.

Use the lookup tools to find venues that meet the request and to check the price, \
rating or type of a venue that is being compared against. Do not ask questions. If \
something you need is missing, give your best answer.

Finish with the traveller's plan for every day in exactly this form, using "-" \
where there is no meal or stay and writing each venue as "Name, City":

Day 1:
Breakfast: ...
Lunch: ...
Dinner: ...
Accommodation: ..."""


# ----------------------------------------------------------------- lookups


def _city(text: str) -> str:
    return re.sub(r"\s*\(.*?\)", "", text).strip().lower()


class RestaurantQuery(BaseModel):
    city: str = Field(description="City to search in")
    name: str | None = Field(None, description="Part of a restaurant's name")
    cuisines: list[str] | None = Field(None, description="Every cuisine it must serve")
    min_price: float | None = Field(None, description="Lowest cost per person, dollars")
    max_price: float | None = Field(None, description="Highest cost per person, dollars")
    min_rating: float | None = None
    max_rating: float | None = None


class StayQuery(BaseModel):
    city: str = Field(description="City to search in")
    name: str | None = Field(None, description="Part of the accommodation's name")
    room_type: str | None = Field(
        None, description='For example "Entire home/apt" or "Private room"'
    )
    min_price: float | None = Field(None, description="Lowest price per night, dollars")
    max_price: float | None = Field(None, description="Highest price per night, dollars")
    min_rating: float | None = None
    max_rating: float | None = None
    min_occupancy: int | None = Field(None, description="People it must hold")


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return 0.0


def _within(value: float, low: float | None, high: float | None) -> bool:
    return (low is None or value >= low) and (high is None or value <= high)


class Catalogue:
    """The restaurants and stays a plan can choose from."""

    def __init__(self, restaurants: list[dict], stays: list[dict]) -> None:
        self._restaurants = restaurants
        self._stays = stays

    @classmethod
    def load(cls, folder: Path) -> Catalogue:
        def read(name: str) -> list[dict]:
            with open(folder / name, newline="") as f:
                return list(csv.DictReader(f))

        return cls(read("restaurants.csv"), read("accommodations.csv"))

    def restaurants(self, q: RestaurantQuery) -> str:
        wanted = [c.strip().lower() for c in q.cuisines or []]
        rows = [
            r
            for r in self._restaurants
            if r["City"].strip().lower() == _city(q.city)
            and (not q.name or _bare(q.name) in _bare(r["Name"]))
            and all(c in r["Cuisines"].lower() for c in wanted)
            and _within(_number(r["Average Cost"]), q.min_price, q.max_price)
            and _within(_number(r["Aggregate Rating"]), q.min_rating, q.max_rating)
        ]
        lines = [
            f"{r['Name']} | {r['Cuisines']} | ${_number(r['Average Cost']):g} per person "
            f"| rated {r['Aggregate Rating']}"
            for r in rows
        ]
        return _listing("restaurants", q.city, lines)

    def stays(self, q: StayQuery) -> str:
        rows = [
            r
            for r in self._stays
            if r["city"].strip().lower() == _city(q.city)
            and (not q.name or _bare(q.name) in _bare(r["NAME"]))
            and (not q.room_type or q.room_type.lower() in r["room type"].lower())
            and _within(_number(r["price"]), q.min_price, q.max_price)
            and _within(_number(r["review rate number"]), q.min_rating, q.max_rating)
            and _number(r["maximum occupancy"]) >= (q.min_occupancy or 0)
        ]
        lines = [
            f"{r['NAME']} | {r['room type']} | ${_number(r['price']):g} per night "
            f"| rated {r['review rate number']} | {r['house_rules'] or 'no house rules'} "
            f"| up to {r['maximum occupancy']} people "
            f"| minimum {_number(r['minimum nights']):g} nights"
            for r in rows
        ]
        return _listing("accommodation", q.city, lines)

    def tools(self) -> list[Tool]:
        return [
            Tool("find_restaurants", "List restaurants in a city that meet every filter.",
                 RestaurantQuery, self.restaurants),
            Tool("find_accommodation",
                 "List places to stay in a city that meet every filter.",
                 StayQuery, self.stays),
        ]


def _listing(kind: str, city: str, lines: list[str]) -> str:
    if not lines:
        return f"No {kind} in {city} match these filters."
    shown = "\n".join(lines[:MAX_ROWS])
    if len(lines) > MAX_ROWS:
        shown += f"\n({len(lines) - MAX_ROWS} more; narrow the filters to see them)"
    return shown


# --------------------------------------------------------------- plan text


def question(trip: Trip, index: int) -> str:
    """What every agent is told. The cities are given, the choices are not."""
    outline = "\n".join(f"Day {i}: {city}" for i, city in enumerate(trip.outline, 1))
    return f"The group's route:\n{outline}\n\nThe request:\n{trip.others[index].request}"


_INTRODUCTION = re.compile(
    r"^\s*(?:hi[,.! ]*)?I(?: am|'m) [A-Z][\w'-]*[.,]\s*(?:\n[^\n]*\bthis trip\b[^\n]*\n)?"
    r"(?:\n?I'm (?:joining|traveling with|going)[^\n]*\n)?",
)


def record(name: str, request: str, plan: Plan) -> str:
    """What every memory is given after a traveller's session.

    The text is the organiser's report, in which each line names its traveller.
    MemCache stores separate facts about "the user". When a traveller spoke for
    themselves ("I am Ravi"), those facts lost the name, and with it any way to
    answer "the same dinner as Ravi". Every memory gets this same text.
    """
    choices = [
        f"{name}'s day {day} {slot}: {venue}"
        for (day, slot), venue in sorted(plan.items(), key=lambda kv: kv[0][0])
        if not _empty(venue)
    ]
    asked = _INTRODUCTION.sub("", request, count=1).strip()
    return (
        f"I am organising a group trip. This is what {name} asked for and what I "
        f"booked for {name}.\n\n{name} asked:\n{asked}\n\nBooked for {name}:\n"
        + "\n".join(choices or [f"Nothing is booked for {name} yet."])
    )


_DAY = re.compile(r"^\W*day\s+(\d+)\b", re.IGNORECASE)
_SLOT = re.compile(rf"^\W*({'|'.join(SLOTS)})\W*:\W*?\s*(.*)$", re.IGNORECASE)


def parse_plan(text: str) -> Plan:
    """Read a plan from a model's answer. The last value given for a slot wins."""
    plan: Plan = {}
    day = None
    for line in text.splitlines():
        if match := _DAY.match(line):
            day = int(match.group(1))
        elif day and (match := _SLOT.match(line)):
            value = match.group(2).strip().strip("*").strip()
            plan[(day, match.group(1).lower())] = value or "-"
    return plan


# ---------------------------------------------------------------- requests

_ORDINALS = {w: i for i, w in enumerate(
    ("first", "second", "third", "fourth", "fifth", "sixth", "seventh"), 1)}
_NTH = "|".join(_ORDINALS)
_WHEN = rf"(?:(?:the\s+)?(?:{_NTH})[\s-]day|day\s+\d)"
_STAY = r"accommodations?|stay|lodging|hotel|place to stay|room"
_WHAT = rf"(?:breakfast|lunch|dinner|{_STAY})"
_DAY_REF = re.compile(rf"\b(?:({_NTH})[\s-]day|day\s+(\d))\b", re.IGNORECASE)


#: (traveller, day, slot): one choice that a request depends on.
Reference = tuple[str, int, str]


def _day(match: re.Match | None) -> int | None:
    if not match:
        return None
    return _ORDINALS.get((match.group(1) or "").lower()) or int(match.group(2))


def _meal(text: str) -> str | None:
    match = re.search(r"\b(breakfast|lunch|dinner)\b", text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return "accommodation" if re.search(rf"\b(?:{_STAY})\b", text, re.IGNORECASE) else None


def references(request: str, earlier: set[str]) -> dict[tuple[int, str], list[Reference]]:
    """Each slot the request changes -> the earlier choices it depends on."""
    names = "|".join(re.escape(n) for n in sorted(earlier, key=len, reverse=True))
    # "Zoey's third-day lunch" says what to compare with, not what to change.
    compared = re.compile(
        rf"\b({names})['’]s?((?:\s+{_WHEN})?(?:\s+{_WHAT})?(?:\s+on\s+{_WHEN})?)",
        re.IGNORECASE,
    )
    slots: dict[tuple[int, str], list[Reference]] = {}
    for line in request.splitlines()[2:]:
        target = compared.sub(" ", line)
        day = _day(_DAY_REF.search(target))
        if not line.strip() or day is None:
            continue
        slot = _meal(target) or "accommodation"
        found = [
            (m.group(1), _day(_DAY_REF.search(m.group(2))) or day, _meal(m.group(2)) or slot)
            for m in compared.finditer(line)
        ]
        # What is left names people to join: the same meal on the same day.
        found += [(m.group(), day, slot) for m in re.finditer(rf"\b(?:{names})\b", target)]
        slots[(day, slot)] = found
    return slots


def requested_slots(request: str, earlier: set[str]) -> dict[tuple[int, str], bool]:
    """Each slot the request changes -> whether it refers to an earlier traveller."""
    return {slot: bool(refs) for slot, refs in references(request, earlier).items()}


def attributed(
    text: str, person: str, venue: str, group: Sequence[str], *, same_line: bool = False
) -> bool:
    """Whether recalled text contains a venue and ties it to a person.

    The owner is the group member named last before the venue on its line, or else
    in the heading above it. A heading is a line in square brackets or one that
    ends in a colon.

    A summary that mentions several people can name another person in between, so
    this rule can miss a correct statement. With `same_line`, naming the person
    anywhere on the line is enough, which can credit another person's choice. The
    two rules give a lower and an upper bound.
    """
    wanted = _bare(venue.rpartition(",")[0] or venue)
    anyone = re.compile(rf"\b(?:{'|'.join(re.escape(n) for n in group)})\b")
    heading_owner = None
    for line in text.splitlines():
        named = [m.group() for m in anyone.finditer(line)]
        stripped = line.strip()
        if wanted in _bare(line):
            before = anyone.findall(line[: _position(line, venue)])
            owner = (before or named)[-1] if named else heading_owner
            if owner == person or (same_line and person in named):
                return True
        if stripped.startswith("[") or stripped.endswith(":"):
            heading_owner = named[0] if named else None
    return False


def _position(line: str, venue: str) -> int:
    start = line.lower().find((venue.rpartition(",")[0] or venue).lower())
    return start if start >= 0 else len(line)


# ----------------------------------------------------------------- scoring


def _bare(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def _empty(text: str | None) -> bool:
    return not text or text.strip() in {"", "-"}


def same_venue(answer: str | None, gold: str) -> bool:
    """The same venue in the same city, ignoring case, punctuation and state."""
    if _empty(answer) or _empty(gold):
        return _empty(answer) and _empty(gold) and answer is not None
    gold_name, _, gold_city = gold.rpartition(",")
    name, comma, city = answer.rpartition(",")
    if _bare(answer) == _bare(gold_name):
        return True  # the city was left out
    if not comma or _bare(_city(city)) != _bare(_city(gold_city)):
        return False
    a, b = _bare(name), _bare(gold_name)
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.9


def published_match(answer: str | None, gold: str | None) -> bool:
    """The paper's rule: similarity of at least 0.7 over the shorter length."""
    a, b = (answer or "").strip().lower(), (gold or "").strip().lower()
    if not a or not b:
        return False
    if a == b == "-":
        return True
    n = min(len(a), len(b))
    return difflib.SequenceMatcher(None, a[:n], b[:n]).ratio() >= 0.7


@dataclass(frozen=True)
class Score:
    #: Slots that differ from the first traveller's plan, and how many are right.
    changed: int
    changed_right: int
    #: The part of those whose request line refers to an earlier traveller.
    memory: int
    memory_right: int
    published_total: int
    published_right: int
    #: Every slot of every day is right.
    passed: bool


def score(trip: Trip, index: int, answer: Plan) -> Score:
    traveller = trip.others[index]
    earlier = {trip.first.name, *(t.name for t in trip.others[:index])}
    needs_memory = requested_slots(traveller.request, earlier)
    changed = changed_right = memory = memory_right = 0
    published_total = published_right = 0
    passed = True
    for key, gold in traveller.plan.items():
        base, given = trip.first.plan.get(key, "-"), answer.get(key)
        right = same_venue(given, gold)
        passed &= right
        if not same_venue(base, gold):
            changed += 1
            changed_right += right
            if needs_memory.get(key):
                memory += 1
                memory_right += right
        if not published_match(base, gold):
            published_total += 1
            published_right += published_match(given, gold)
    return Score(changed, changed_right, memory, memory_right,
                 published_total, published_right, passed)
