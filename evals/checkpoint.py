"""An append-only JSONL results file that survives a crash mid-write."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def load_rows(path: Path, key: str) -> list[dict]:
    """The latest row per key, in first-seen order.

    A retried item is appended again rather than rewritten in place, so the
    last row wins. A torn line (crash mid-write) is dropped.
    """
    if not path.exists():
        return []
    rows: dict[str, dict] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Dropping torn checkpoint line")
                continue
            rows[row[key]] = row
    return list(rows.values())


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_bytes() if path.exists() else b""
    with open(path, "a") as f:
        if existing and not existing.endswith(b"\n"):
            f.write("\n")  # keep a torn line from swallowing this row
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())
