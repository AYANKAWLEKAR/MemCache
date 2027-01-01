"""Compare MemCache with naive agents on MemoryArena group travel.

Recall check. No answering model and no cost. MemCache still uses local Ollama
to store sessions:

    .venv/bin/python scripts/run_memoryarena.py --per-length 1

Full comparison. The LangGraph agents plan the trips and are scored:

    .venv/bin/python scripts/run_memoryarena.py --model claude-opus-5-6 \\
        --per-length 1 --max-usd 10
    .venv/bin/python scripts/run_memoryarena.py --model qwen3:14b --per-length 1

`--per-length 5` plays 5 trips each of 3, 5 and 7 days. A larger sample starts
with the smaller one, so `--resume FILE.jsonl` extends a finished run as well as
continuing a stopped one. The dataset (7 MB) is downloaded on first use.
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.llm import DEFAULT_EFFORT, default_model  # noqa: E402
from agents.memory import (  # noqa: E402
    RECALL_TOKENS,
    FullHistory,
    Memory,
    NoMemory,
    VectorSearch,
    minilm,
)
from agents.service import memcache_memory, names_in_use, service_problems  # noqa: E402
from evals.memoryarena import report, runner  # noqa: E402
from evals.memoryarena.dataset import (  # noqa: E402
    DATA_DIR,
    Trip,
    ensure_data,
    load_trips,
    sample_trips,
)
from evals.memoryarena.travel import Catalogue  # noqa: E402
from evals.runner import EVAL_USER_PREFIX, reset_prefix_data, utcnow_stamp  # noqa: E402

AGENTS = ("no_memory", "full_history", "vector_search", "memcache")
#: Docker's databases return input/output errors once the disk is full.
MIN_FREE_GB = 5


def memories(names: list[str], budget: int) -> dict[str, Callable[[], Memory]]:
    makers: dict[str, Callable[[], Memory]] = {
        "no_memory": NoMemory,
        "full_history": FullHistory,
        "vector_search": lambda: VectorSearch(embed=minilm, max_tokens=budget),
        # A session stored without facts would be measured as forgetting.
        "memcache": lambda: memcache_memory(require_facts=True, max_tokens=budget),
    }
    return {name: makers[name] for name in names}


def people(trip: Trip) -> tuple[str, ...]:
    return tuple(t.name.lower() for t in (trip.first, *trip.others))


def problems(trips: list[Trip]) -> list[str]:
    """Why MemCache cannot be measured now. Nothing has been changed yet."""
    free = shutil.disk_usage(Path.home()).free / 2**30
    if free < MIN_FREE_GB:
        return [f"only {free:.1f} GB of disk is free; {MIN_FREE_GB} GB is needed"]
    found = service_problems()
    if found:
        return [*found, "start it with: docker compose up -d redis postgres neo4j"]
    names = sorted({name for trip in trips for name in people(trip)})
    owned = names_in_use(names, ignore_prefix=EVAL_USER_PREFIX)
    return [
        f"the name {name!r} belongs to user {user!r}; a name has one owner, so the "
        "benchmark would not measure this trip correctly"
        for name, user in owned.items()
    ]


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="answering model; leave out for the recall check")
    parser.add_argument("--effort", default=DEFAULT_EFFORT, help="Claude only")
    parser.add_argument("--max-usd", type=float, help="required with a Claude model")
    parser.add_argument("--per-length", type=int, default=1, help="trips per trip length")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS))
    parser.add_argument("--history", choices=("own", "gold"),
                        help="what earlier sessions hold: the agent's plans or the right ones")
    parser.add_argument("--recall-tokens", type=int, default=RECALL_TOKENS,
                        help="budget for vector search and MemCache")
    parser.add_argument("--workers", type=int, help="agents playing a trip at once")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("evals/results"))
    return parser.parse_args(argv)


def fresh_path(folder: Path) -> Path:
    base, n = f"memoryarena-{utcnow_stamp()}", 1
    while True:
        path = folder / f"{base}{'' if n == 1 else f'-{n}'}.jsonl"
        if not any(path.with_suffix(s).exists() for s in (".jsonl", ".md", ".json")):
            return path
        n += 1


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = parse(argv)
    model = default_model(args.model, effort=args.effort) if args.model else None
    if model and model.paid and args.max_usd is None:
        print("A Claude run costs money. Set a limit with --max-usd.")
        return 2

    ensure_data(DATA_DIR)
    trips = sample_trips(load_trips(DATA_DIR), args.per_length, args.seed)
    with_memcache = "memcache" in args.agents
    found = problems(trips) if with_memcache else []
    if found:
        print("The benchmark cannot start:")
        for line in found:
            print(f"  - {line}")
        return 1

    path = args.resume or fresh_path(args.out_dir)
    print(f"{len(trips)} trips, {', '.join(args.agents)}. Results: {path}", flush=True)
    # A local model answers one request at a time.
    workers = args.workers or (len(args.agents) if model and model.paid else 1)
    result = runner.run(
        trips, memories(args.agents, args.recall_tokens), path,
        model=model,
        catalogue=Catalogue.load(DATA_DIR) if model else None,
        history=args.history,
        max_usd=args.max_usd,
        workers=workers,
        recall_tokens=args.recall_tokens,
        before_trip=(lambda trip: reset_prefix_data(people(trip))) if with_memcache else None,
        progress=lambda trip, agent: print(
            f"  trip {trip.id} ({trip.days} days): {agent}", flush=True),
    )

    summary = report.summarize(result.rows)
    command = shlex.join([".venv/bin/python", "scripts/run_memoryarena.py", *argv])
    text = report.render(summary, command=command)
    path.with_suffix(".md").write_text(text)
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"\n{text}\nSpent ${result.spent:.2f}. Report: {path.with_suffix('.md')}")
    if result.stopped:
        print(f"Stopped early: {result.stopped}")
        print(f"Continue with --resume {path}")
    return 1 if result.stopped or summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
