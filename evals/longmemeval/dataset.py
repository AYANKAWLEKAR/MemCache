"""LongMemEval_S download, caching, and deterministic stratified sampling.

The five reported abilities collapse the dataset's three single-session
question types into one bucket; abstention is flagged by the official
"_abs" question id convention, overriding the recorded type. Sampling
shuffles each ability's ids once under the seed and takes a prefix, so a
larger sample at the same seed is a superset of a smaller one and a
scale-up run reuses every completed question.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

DATASET_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned"
    "/resolve/main/longmemeval_s_cleaned.json"
)
DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET_PATH = DATA_DIR / "longmemeval_s_cleaned.json"

ABILITIES = (
    "single-session",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
    "abstention",
)


def ability(instance: dict) -> str:
    """The reported ability bucket for one benchmark instance."""
    if "_abs" in instance["question_id"]:
        return "abstention"
    qtype = instance["question_type"]
    if qtype.startswith("single-session"):
        return "single-session"
    return qtype


def load_dataset(path: Path | None = None) -> list[dict]:
    """Load (downloading and caching on first use) the S variant."""
    target = path or DATASET_PATH
    if not target.exists():
        _download(target)
    with open(target) as f:
        return json.load(f)


def _download(target: Path) -> None:
    import httpx

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    with httpx.stream(
        "GET", DATASET_URL, follow_redirects=True, timeout=600
    ) as resp:
        resp.raise_for_status()
        with open(partial, "wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
    partial.rename(target)


def stratified_sample(
    instances: list[dict],
    per_type: int,
    seed: int,
    types: list[str] | None = None,
) -> list[dict]:
    """`per_type` questions per ability, deterministic under `seed`."""
    unknown = sorted(set(types or ()) - set(ABILITIES))
    if unknown:
        raise ValueError(f"Unknown abilities: {unknown}; valid: {ABILITIES}")
    groups: dict[str, list[dict]] = {a: [] for a in ABILITIES}
    for inst in instances:
        groups[ability(inst)].append(inst)
    chosen: list[dict] = []
    for name in types or ABILITIES:
        pool = sorted(groups[name], key=lambda i: i["question_id"])
        random.Random(f"{seed}:{name}").shuffle(pool)
        if per_type > len(pool):
            raise ValueError(
                f"{name}: requested {per_type}, only {len(pool)} available"
            )
        chosen.extend(pool[:per_type])
    return chosen
