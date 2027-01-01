"""Download, verify and sample the MemoryArena group travel data.

The task file is from the MemoryArena dataset (CC-BY-4.0). The restaurant and
accommodation tables are from the authors' code repository, which states no
licence, so all three files are fetched on first use and never committed.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

_DATASET = (
    "https://huggingface.co/datasets/ZexueHe/memoryarena/resolve/"
    "da1a37c8b19280e18627ca01cf368195a5e1d92e/"
)
_TABLES = (
    "https://raw.githubusercontent.com/ZexueHe/MemoryArena/"
    "6cd9de14b71915e39ac742a20dc33785e14b6aab/"
    "env/env_systems/travel_planner_env/database/"
)
#: file name -> (address at a fixed revision, SHA-256)
FILES = {
    "group_travel.jsonl": (
        _DATASET + "group_travel_planner/data.jsonl",
        "2f955d444f6f3ad3c5da2064359ab19f8fc1f90621ff9d00723a450a009c3732",
    ),
    "restaurants.csv": (
        _TABLES + "restaurants/clean_restaurant_2022.csv",
        "a38ef00a3398b1ef78306a9b1851c491723d27899c6a1d4a3d6fe042929c0f26",
    ),
    "accommodations.csv": (
        _TABLES + "accommodations/clean_accommodations_2022.csv",
        "7e70cc8cb573e824267be47153a3cf7934c839f01c955fb523d18be405921d86",
    ),
}

#: The slots in which a traveller's plan can differ from the first traveller's.
#: Transportation and attractions never differ in this data.
SLOTS = ("breakfast", "lunch", "dinner", "accommodation")

#: (day number, slot name) -> "Venue, City" or "-"
Plan = dict[tuple[int, str], str]


class ChecksumError(RuntimeError):
    """A downloaded file is not the one this harness was written against."""


@dataclass(frozen=True)
class Traveller:
    name: str
    request: str
    plan: Plan


@dataclass(frozen=True)
class Trip:
    id: str
    days: int
    #: City text for each day, shared by the whole group.
    outline: tuple[str, ...]
    first: Traveller
    others: tuple[Traveller, ...]


def _fetch(url: str) -> bytes:
    import httpx

    resp = httpx.get(url, follow_redirects=True, timeout=120)
    resp.raise_for_status()
    return resp.content


def ensure_data(folder: Path = DATA_DIR) -> Path:
    """Fetch whatever is missing. A file with the wrong checksum is not kept."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, sha256) in FILES.items():
        target = folder / name
        if target.exists():
            continue
        content = _fetch(url)
        if hashlib.sha256(content).hexdigest() != sha256:
            raise ChecksumError(f"{name} from {url} does not match its checksum")
        partial = target.with_suffix(".partial")
        partial.write_bytes(content)
        partial.rename(target)
    return folder


def load_trips(folder: Path) -> list[Trip]:
    with open(folder / "group_travel.jsonl") as f:
        return [_trip(json.loads(line)) for line in f if line.strip()]


def _trip(row: dict) -> Trip:
    base = row["base_person"]
    return Trip(
        id=str(row["id"]),
        days=len(base["daily_plans"]),
        outline=tuple(d["current_city"] for d in base["daily_plans"]),
        first=Traveller(base["name"], base["query"], _plan(base["daily_plans"])),
        others=tuple(
            Traveller(_name(request), request, _plan(answer))
            for request, answer in zip(row["questions"], row["answers"], strict=True)
        ),
    )


def _name(request: str) -> str:
    match = re.match(r"I am ([^.\n]+)\.", request)
    if not match:
        raise ValueError(f"request does not start with a name: {request[:60]!r}")
    return match.group(1).strip()


def _plan(days: list[dict]) -> Plan:
    return {(d["days"], slot): (d[slot] or "-").strip() for d in days for slot in SLOTS}


def sample_trips(trips: list[Trip], per_length: int, seed: int) -> list[Trip]:
    """The same number of trips of each length, interleaved by length.

    A larger sample with the same seed starts with the smaller one, so a run
    can be extended without repeating finished trips.
    """
    by_length: dict[int, list[Trip]] = defaultdict(list)
    for trip in trips:
        by_length[trip.days].append(trip)
    for length, group in by_length.items():
        random.Random(f"{seed}-{length}").shuffle(group)
    return [
        by_length[length][i]
        for i in range(per_length)
        for length in sorted(by_length)
        if i < len(by_length[length])
    ]
