"""Play group trips through each agent and record what happened.

    remember(first traveller's bookings)
    for each later traveller:
        recall(request) -> think <-> lookups -> plan        (skipped without a model)
        score(plan), and check the recalled text
        remember(request + bookings)

Without a model this is the recall check: it costs nothing and asks only
whether the recalled text holds the earlier choices the request depends on.
With a model, `history="own"` stores the agent's own plans, so a mistake
carries forward as in the published benchmark. `history="gold"` stores the
right plans, which separates forgetting from planning.

A row is one agent on one trip. Rows are appended as they finish, so a stopped
run resumes. All agents play a trip before the next one starts.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agents.graph import Agent
from agents.llm import ChatModel
from agents.memory import RECALL_TOKENS, Memory, Session
from evals.checkpoint import append_row, load_rows
from evals.memoryarena import travel
from evals.memoryarena.dataset import Plan, Traveller, Trip

logger = logging.getLogger(__name__)

#: Inside the prefix that `evals.runner.reset_prefix_data` clears.
USER_PREFIX = "demo-ui-eval-arena-"

SCORE_FIELDS = tuple(travel.Score.__dataclass_fields__)


class SpendingLimitReached(RuntimeError):
    pass


@dataclass(frozen=True)
class RunResult:
    rows: list[dict]
    spent: float
    #: Why the run ended early, or None when it finished.
    stopped: str | None = None


class _Budget:
    def __init__(self, limit: float | None) -> None:
        self.limit = limit
        self.spent = 0.0
        self._lock = threading.Lock()

    def add(self, cost: float) -> None:
        with self._lock:
            self.spent += cost

    def check(self) -> None:
        if self.limit is not None and self.spent >= self.limit:
            raise SpendingLimitReached(f"the spending limit of ${self.limit:.2f} was reached")


def user_id(trip: Trip) -> str:
    return f"{USER_PREFIX}{trip.id}"


def load_results(path: Path) -> list[dict]:
    return load_rows(path, "key")


def run(
    trips: Sequence[Trip],
    memories: Mapping[str, Callable[[], Memory]],
    path: Path,
    *,
    model: ChatModel | None = None,
    catalogue: travel.Catalogue | None = None,
    history: str | None = None,
    max_usd: float | None = None,
    workers: int = 1,
    max_steps: int = 30,
    recall_tokens: int = RECALL_TOKENS,
    before_trip: Callable[[Trip], None] | None = None,
    progress: Callable[[Trip, str], None] | None = None,
) -> RunResult:
    history = history or ("own" if model else "gold")
    if model is None and history != "gold":
        raise ValueError("without a model there are no plans of its own to remember")
    if model is not None and model.paid and max_usd is None:
        raise ValueError("a paid model needs a spending limit (max_usd)")
    # `memories` applies the budget. It is recorded so that a file holds one setup.
    settings = {
        "model": model.name if model else None,
        "history": history,
        "recall_tokens": recall_tokens,
    }
    finished = set()
    for row in load_results(path):
        if {k: row[k] for k in settings} != settings:
            raise ValueError(f"{path} was written with different settings; use a new file")
        if row["error"] is None:
            finished.add(row["key"])

    budget = _Budget(max_usd)
    dearest = 0.0
    stopped = None
    for trip in trips:
        pending = [a for a in memories if f"{trip.id}/{a}" not in finished]
        if not pending:
            continue
        if max_usd is not None and dearest and budget.spent + dearest > max_usd:
            stopped = (
                f"another trip could pass the limit of ${max_usd:.2f} "
                f"(${budget.spent:.2f} spent, up to ${dearest:.2f} per trip)"
            )
            break
        if before_trip:
            before_trip(trip)
        before = budget.spent

        def play(agent: str, trip: Trip = trip) -> dict:
            if progress:
                progress(trip, agent)
            row = _play(trip, agent, memories[agent], model, catalogue, history,
                        budget, max_steps)
            return {**row, **settings}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(play, pending))
        for row in rows:
            append_row(path, row)
        dearest = max(dearest, budget.spent - before)
        errors = [r["error"] for r in rows if r["error"]]
        if len(errors) == len(rows):
            stopped = errors[0]
            break
    return RunResult(load_results(path), round(budget.spent, 6), stopped)


def _play(
    trip: Trip,
    name: str,
    make_memory: Callable[[], Memory],
    model: ChatModel | None,
    catalogue: travel.Catalogue | None,
    history: str,
    budget: _Budget,
    max_steps: int,
) -> dict:
    started = time.perf_counter()
    travellers: list[dict] = []
    error = None
    try:
        memory = make_memory()
        agent = model and Agent(
            memory, model, system=travel.SYSTEM_PROMPT,
            tools=catalogue.tools() if catalogue else (), max_steps=max_steps,
        )
        uid = user_id(trip)
        stored: dict[str, Plan] = {}
        group = [trip.first.name, *(t.name for t in trip.others)]

        def remember(n: int, person: Traveller, plan: Plan) -> int | None:
            stored[person.name] = plan
            text = travel.record(person.name, person.request, plan)
            return memory.remember(uid, Session(
                id=f"{uid}-s{n:03d}", title=f"{person.name}'s bookings",
                messages=[{"role": "user", "content": text}],
            ))

        remember(0, trip.first, trip.first.plan)
        for i, person in enumerate(trip.others):
            budget.check()
            ask = {"user_id": uid, "session_id": f"{uid}-q{i:03d}",
                   "question": travel.question(trip, i)}
            row: dict[str, Any] = {"name": person.name, **dict.fromkeys(SCORE_FIELDS)}
            if agent:
                answer = agent.run(**ask)
                budget.add(answer.usage.cost_usd)
                plan = travel.parse_plan(answer.text)
                recalled = answer.recalled
                row |= asdict(travel.score(trip, i, plan)) | asdict(answer.usage) | {
                    "seconds": round(answer.seconds, 2),
                    "steps": answer.steps,
                    "tool_calls": answer.tool_calls,
                    "truncated": answer.truncated,
                    "answer": answer.text,
                }
            else:
                plan = person.plan
                recalled = memory.recall(uid, ask["session_id"], ask["question"])
            needed = _needed(person, stored)
            row |= {
                "recalled_tokens": recalled.tokens,
                "recalled": recalled.text,
                "warnings": recalled.warnings,
                "needed": len(needed),
                "found": sum(
                    travel.attributed(recalled.text, who, venue, group)
                    for who, venue in needed
                ),
                "found_most": sum(
                    travel.attributed(recalled.text, who, venue, group, same_line=True)
                    for who, venue in needed
                ),
            }
            is_last = i == len(trip.others) - 1
            if not is_last:
                row["facts"] = remember(
                    i + 1, person, person.plan if history == "gold" else plan
                )
            travellers.append(row)
    except Exception as exc:
        logger.warning("trip %s, %s: %s", trip.id, name, exc)
        error = f"{type(exc).__name__}: {exc}"
    return {
        "key": f"{trip.id}/{name}",
        "trip": trip.id,
        "days": trip.days,
        "agent": name,
        "seconds": round(time.perf_counter() - started, 2),
        "travellers": travellers,
        "error": error,
    }


def _needed(person: Traveller, stored: dict[str, Plan]) -> set[tuple[str, str]]:
    """(who, venue) for each earlier choice the request depends on.

    An earlier traveller whose plan was left blank has no choice to find.
    """
    refs = travel.references(person.request, set(stored))
    needed = {
        (who, stored[who].get((day, slot), "-"))
        for group in refs.values()
        for who, day, slot in group
    }
    return {(who, venue) for who, venue in needed if venue != "-"}
