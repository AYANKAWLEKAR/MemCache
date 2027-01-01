"""Disk cache for the Ollama calls made while a question is being seeded.

Seeding a question costs about four model calls per session, which dominates a
run. Replaying those replies lets a retrieval-only change be measured without
paying for them again, and keeps the seeded memory identical between runs.

The key covers the whole request (model, prompt, options), so changing any
ingest prompt or setting misses the cache by itself. Everything downstream of
the model still runs live: embedding, storage, and the graph writes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

_UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE
)


def _substitute(text: str, mapping: dict[str, str]) -> str:
    for old, new in mapping.items():
        text = text.replace(old, new)
    return text


@contextmanager
def cached_ollama(cache_dir: Path | None, base_url: str) -> Iterator[None]:
    """Replay Ollama generate calls made through `httpx.Client` in this block.

    Task prompts carry task ids, which are fresh UUIDs on every run. They are
    numbered in order of appearance for the key and the stored reply, then
    mapped back to the current run's ids on replay. Failed and empty replies
    are never stored. `cache_dir=None` disables the cache.
    """
    if cache_dir is None:
        yield
        return
    target = base_url.rstrip("/") + "/api/generate"
    real_post = httpx.Client.post

    def post(self, url, **kwargs):
        if str(url) != target or "json" not in kwargs:
            return real_post(self, url, **kwargs)
        request_text = json.dumps(kwargs["json"], sort_keys=True)
        ids = list(dict.fromkeys(_UUID_RE.findall(request_text)))
        to_slot = {uuid: f"<uuid-{i}>" for i, uuid in enumerate(ids)}
        key = hashlib.sha256(_substitute(request_text, to_slot).encode()).hexdigest()
        path = Path(cache_dir) / key[:2] / f"{key}.json"
        if path.exists():
            from_slot = {slot: uuid for uuid, slot in to_slot.items()}
            return httpx.Response(
                200,
                content=_substitute(path.read_text(), from_slot).encode(),
                headers={"Content-Type": "application/json"},
                request=httpx.Request("POST", target),
            )
        response = real_post(self, url, **kwargs)
        if response.status_code == 200 and (response.json().get("response") or "").strip():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(f".{os.getpid()}.tmp")
            partial.write_text(_substitute(json.dumps(response.json()), to_slot))
            partial.replace(path)
        return response

    httpx.Client.post = post
    try:
        yield
    finally:
        httpx.Client.post = real_post
