"""Summarise finished trips and write the comparison as Markdown."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable
from statistics import mean

RESAMPLES = 2_000

#: With fewer trips, resampling only returns the smallest and largest difference.
TRIPS_FOR_INTERVAL = 10


def _ratio(rows: list[dict], right: str, total: str) -> float | None:
    """Mean over travellers of right/total, ignoring travellers with no slots."""
    shares = [r[right] / r[total] for r in rows if r.get(total)]
    return mean(shares) if shares else None


def _pooled(rows: list[dict], right: str, total: str) -> float | None:
    """right/total over all travellers together."""
    whole = sum(r.get(total) or 0 for r in rows)
    return sum(r.get(right) or 0 for r in rows) / whole if whole else None


def _own_slots(rows: list[dict]) -> float | None:
    split = [
        {"right": r["changed_right"] - r["memory_right"], "total": r["changed"] - r["memory"]}
        for r in rows
        if r.get("changed") is not None
    ]
    return _ratio(split, "right", "total")


#: name -> one trip's value from its traveller rows
MEASURES: dict[str, Callable[[list[dict]], float | None]] = {
    "recall": lambda rows: _pooled(rows, "found", "needed"),
    "constraint": lambda rows: _ratio(rows, "changed_right", "changed"),
    "memory_slots": lambda rows: _ratio(rows, "memory_right", "memory"),
    "own_slots": _own_slots,
    "published": lambda rows: _ratio(rows, "published_right", "published_total"),
    "traveller_pass": lambda rows: _mean(rows, "passed"),
    "trip_pass": lambda rows: (
        None if rows[0].get("passed") is None else float(all(r["passed"] for r in rows))
    ),
    "recalled_tokens": lambda rows: _mean(rows, "recalled_tokens"),
    "input_tokens": lambda rows: _mean(rows, "input_tokens"),
    "output_tokens": lambda rows: _mean(rows, "output_tokens"),
    "cost_usd": lambda rows: _mean(rows, "cost_usd"),
    "seconds": lambda rows: _mean(rows, "seconds"),
}


def _mean(rows: list[dict], field: str) -> float | None:
    values = [float(r[field]) for r in rows if r.get(field) is not None]
    return mean(values) if values else None


def summarize(rows: list[dict]) -> dict:
    """One value per agent, for trips every agent finished.

    Recall is the share of all needed choices. The other measures average over
    travellers and then trips.
    """
    agents = list(dict.fromkeys(r["agent"] for r in rows))
    by_trip: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_trip[row["trip"]][row["agent"]] = row
    complete = {
        trip: by for trip, by in by_trip.items()
        if len(by) == len(agents) and all(r["error"] is None for r in by.values())
    }
    values = {
        agent: {
            name: [measure(by[agent]["travellers"]) for by in complete.values()]
            for name, measure in MEASURES.items()
        }
        for agent in agents
    }
    first = rows[0] if rows else {}
    headline = "memory_slots" if first.get("model") else "recall"
    return {
        "model": first.get("model"),
        "history": first.get("history"),
        "recall_tokens": first.get("recall_tokens"),
        "trips": len(complete),
        "lengths": sorted(next(iter(by.values()))["days"] for by in complete.values()),
        "travellers": sum(
            len(next(iter(by.values()))["travellers"]) for by in complete.values()),
        "excluded": [t for t in by_trip if t not in complete],
        "errors": {r["key"]: r["error"] for r in rows if r["error"]},
        "headline": headline,
        "agents": {
            agent: {name: _average(per_trip) for name, per_trip in measures.items()}
            | _recall([t for by in complete.values() for t in by[agent]["travellers"]])
            for agent, measures in values.items()
        },
        "long_histories": _long_histories(complete, agents, first.get("recall_tokens")),
        "differences": {
            agent: _paired_interval(values["memcache"][headline], values[agent][headline])
            for agent in agents
            if "memcache" in agents and agent != "memcache"
        },
    }


def _recall(travellers: list[dict]) -> dict:
    return {
        "recall": _pooled(travellers, "found", "needed"),
        "recall_most": _pooled(travellers, "found_most", "needed"),
        **{field: sum(t.get(field) or 0 for t in travellers)
           for field in ("found", "found_most", "needed")},
    }


def _long_histories(complete: dict, agents: list[str], budget: int | None) -> dict | None:
    """[found, found_most, needed] where the whole history exceeds the budget.

    A shorter history fits whole, so a memory with a budget has nothing to choose.
    """
    if "full_history" not in agents or not budget:
        return None
    totals = {agent: [0, 0, 0] for agent in agents}
    travellers = with_needs = 0
    for by in complete.values():
        for i, whole in enumerate(by["full_history"]["travellers"]):
            with_needs += bool(whole["needed"])
            if whole["recalled_tokens"] <= budget or not whole["needed"]:
                continue
            travellers += 1
            for agent in agents:
                row = by[agent]["travellers"][i]
                for k, field in enumerate(("found", "found_most", "needed")):
                    totals[agent][k] += row[field]
    return {"travellers": travellers, "with_needs": with_needs, "agents": totals}


def _average(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return mean(known) if known else None


def _paired_interval(ours: list, theirs: list) -> dict | None:
    """MemCache minus another agent on the same trips.

    `low` and `high` are a 95% interval, or with few trips the smallest and
    largest difference on one trip.
    """
    gaps = [a - b for a, b in zip(ours, theirs, strict=True) if None not in (a, b)]
    if len(gaps) < 2:
        return None
    low, high = min(gaps), max(gaps)
    if interval := len(gaps) >= TRIPS_FOR_INTERVAL:
        rng = random.Random(0)
        means = sorted(mean(rng.choices(gaps, k=len(gaps))) for _ in range(RESAMPLES))
        low, high = means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]
    return {"difference": mean(gaps), "low": low, "high": high, "trips": len(gaps),
            "interval": interval}


COLUMNS = [
    ("recall", "Needed choices recalled", "{:.0%}"),
    ("constraint", "Changed slots right", "{:.0%}"),
    ("memory_slots", "Slots that need memory", "{:.0%}"),
    ("own_slots", "Self-contained slots", "{:.0%}"),
    ("published", "Published similarity score", "{:.0%}"),
    ("traveller_pass", "Travellers fully right", "{:.0%}"),
    ("trip_pass", "Trips fully right", "{:.0%}"),
    ("recalled_tokens", "Recalled tokens", "{:,.0f}"),
    ("input_tokens", "Input tokens", "{:,.0f}"),
    ("cost_usd", "Cost per traveller", "${:.3f}"),
    ("seconds", "Seconds per traveller", "{:.0f}"),
]

RECALL_CHECK = """\
- This check sends each request directly to the four memories. No agent, answering \
model or lookup tool runs, so it measures recall and not planning.
"""

ANSWERED = """\
- Every agent is the same LangGraph graph with the same model, prompt and tools. \
Only the memory differs.
- A slot is right when the venue and city match. The published similarity score \
follows the paper and is more lenient: about one random wrong restaurant in eight \
passes it when the city carries a state name.
"""

NOTES = """\
- Vector search and MemCache each recall at most {recall_tokens} tokens. Vector search splits \
text into passages of up to 160 tokens, each titled with its traveller, because the \
embedding model reads 256.
- MemCache returns facts only above a minimum similarity and limits how many past \
episodes it returns, so it can stop below the token limit. A lower token count does not \
by itself mean that it is more efficient.
- MemCache searches its facts with the whole request and with each of its lines. Vector \
search uses the whole request only, as a simple agent would. It would also recall more \
if it searched line by line.
- "Needed choices recalled" is the share of earlier choices a request depends on that \
appear in the recalled text and are tied to the right person. It involves no model. \
Where two figures are given, a line names several travellers and the scorer cannot \
settle whose choice it is. The lower figure counts the choice only when the right \
person is the last one named before the venue, the higher one when that person is \
named anywhere on the line.
- These numbers are not comparable with the paper's table. Here the group's route is \
given to every agent, only restaurant and accommodation lookups are offered, and the \
stored text is an organiser's report that names the traveller on every line.
- Full history fits in the context window for these trips, so it is the expected \
ceiling. The question for the other memories is how close they come, and with how many \
tokens.
"""


def _share(found: int, most: int, needed: int) -> str:
    if not needed:
        return "n/a"
    if found == most:
        return f"{found / needed:.0%} ({found} of {needed})"
    return f"{found / needed:.0%} to {most / needed:.0%} ({found} to {most} of {needed})"


def render(summary: dict, *, command: str) -> str:
    kind = f"answered by {summary['model']}" if summary["model"] else "recall check, no model"
    lines = [f"# MemoryArena group travel ({kind})", ""]
    if not summary["trips"]:
        lines += ["No trip was completed by every agent.", ""]
    else:
        lengths = ", ".join(
            f"{summary['lengths'].count(n)} of {n} days"
            for n in sorted(set(summary["lengths"])))
        source = {"own": "the agent's own plans", "gold": "the correct plans"}
        lines += [
            f"{summary['trips']} trips ({lengths}), {summary['travellers']} travellers per "
            f"agent. Earlier sessions hold {source[summary['history']]}.", "",
        ]
        shown = [c for c in COLUMNS
                 if any(a[c[0]] is not None for a in summary["agents"].values())]
        lines += ["| Agent | " + " | ".join(title for _, title, _ in shown) + " |",
                  "|---|" + "---:|" * len(shown)]
        for agent, values in summary["agents"].items():
            cells = [
                _share(values["found"], values["found_most"], values["needed"])
                if key == "recall"
                else fmt.format(values[key]) if values[key] is not None else "n/a"
                for key, _, fmt in shown
            ]
            lines.append(f"| {agent} | " + " | ".join(cells) + " |")
        lines.append("")
        long = summary["long_histories"]
        if long and long["travellers"]:
            shares = ", ".join(f"{a} {_share(*n)}" for a, n in long["agents"].items())
            lines += [
                f"For {long['travellers']} of the {long['with_needs']} travellers who "
                "needed an earlier choice, the whole history was longer than the token "
                f"limit, so a memory had to select. Needed choices recalled there: "
                f"{shares}.", "",
            ]
        gaps = {a: g for a, g in summary["differences"].items() if g}
        if gaps:
            title = next(t for k, t, _ in COLUMNS if k == summary["headline"])
            kind = ("95% bootstrap interval" if all(g["interval"] for g in gaps.values())
                    else "mean with the smallest and largest difference on one trip; "
                         "there are too few trips for a confidence interval")
            if summary["headline"] == "recall":
                title += ", lower figure"
            lines += [f"MemCache compared on the same trips ({title.lower()}, "
                      f"percentage points, {kind}):", ""]
            lines += [
                f"- against {agent}: {100 * g['difference']:+.0f} "
                f"({100 * g['low']:+.0f} to {100 * g['high']:+.0f}, {g['trips']} trips)"
                for agent, g in gaps.items()
            ]
            lines.append("")
    if summary["errors"]:
        lines += ["## Unfinished", ""]
        lines += [f"- {key}: {error}" for key, error in summary["errors"].items()]
        lines.append("")
    lines += [
        "## How to read this", "",
        (ANSWERED if summary["model"] else RECALL_CHECK)
        + NOTES.format(recall_tokens=f"{summary['recall_tokens'] or 0:,}"),
        "Data: MemoryArena by He et al., arXiv 2602.16313, CC-BY-4.0.", "",
        f"Command: `{command}`", "",
    ]
    return "\n".join(lines)
