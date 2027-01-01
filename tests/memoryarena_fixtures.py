"""An invented trip in the benchmark's format. No benchmark data is copied here."""

from __future__ import annotations

import csv
import json
from pathlib import Path

RESTAURANTS = [
    # name, city, cuisines, cost, rating
    ("Blue Kettle", "Dover", "Tea, Cafe", 20, 4.0),
    ("Harbour Grill", "Dover", "Seafood, BBQ", 60, 4.5),
    ("Noodle Yard", "Dover", "Chinese", 30, 3.9),
    ("Pier, The", "Dover", "Seafood", 45, 4.1),
    ("Far Diner", "Salem", "American", 25, 3.0),
]
STAYS = [
    # name, room type, price, nights, rating, rules, occupancy, city
    ("Loft on Main", "Entire home/apt", 200.0, 1.0, 4.0, "No pets", 4, "Dover"),
    ("Quiet Room, near park", "Private room", 90.0, 2.0, 5.0,
     "No smoking & No parties", 2, "Dover"),
]


def day(n, breakfast="-", lunch="-", dinner="-", stay="-"):
    return {
        "days": n, "current_city": "Dover(Delaware)", "transportation": "-",
        "breakfast": breakfast, "attraction": "Old Fort, Dover(Delaware);",
        "lunch": lunch, "dinner": dinner, "accommodation": stay,
    }


D = "Dover(Delaware)"
BASE = [
    day(1, dinner=f"Noodle Yard, {D}", stay=f"Loft on Main, {D}"),
    day(2, breakfast=f"Blue Kettle, {D}", lunch=f"Noodle Yard, {D}"),
]
#: Ravi picks his own dinner; Mei joins Ravi and picks a stay by comparison.
RAVI = [
    day(1, dinner=f"Harbour Grill, {D}", stay=f"Loft on Main, {D}"),
    day(2, breakfast=f"Blue Kettle, {D}", lunch=f"Noodle Yard, {D}"),
]
MEI = [
    day(1, dinner=f"Harbour Grill, {D}", stay=f"Quiet Room, near park, {D}"),
    day(2, breakfast=f"Blue Kettle, {D}", lunch=f"Pier, The, {D}"),
]
TRIP = {
    "id": 7,
    "base_person": {"name": "Olga", "query": "I am Olga. Plan two days in Dover.",
                    "daily_plans": BASE},
    "questions": [
        "I am Ravi.\nI'm joining Olga for this trip.\n"
        "For dinner on the first day, I want a BBQ place rated above 4.2.",
        "I am Mei.\nI'm going on this trip with Olga and Ravi.\n"
        "For dinner on the first day, I'd like to join Ravi.\n\n"
        "For my first-day accommodation, I want a place that costs less than "
        "Olga's first-day stay.\n\n"
        "For lunch on day 2, I want Seafood priced around $40 to $50.",
    ],
    "answers": [RAVI, MEI],
}


def write_data(folder: Path, trips: list[dict] | None = None) -> Path:
    """Write the three files the loader expects."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "group_travel.jsonl").write_text(
        "\n".join(json.dumps(t) for t in (trips or [TRIP]))
    )
    with open(folder / "restaurants.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["", "Name", "City", "Cuisines", "Average Cost", "Aggregate Rating"])
        out.writerows([i, *r] for i, r in enumerate(RESTAURANTS))
    with open(folder / "accommodations.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["", "NAME", "room type", "price", "minimum nights",
                      "review rate number", "house_rules", "maximum occupancy", "city"])
        out.writerows([i, *s] for i, s in enumerate(STAYS))
    return folder
