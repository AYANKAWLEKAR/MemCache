"""Per-session fact extraction via Ollama, over the user's turns only."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any

import httpx

from app.config import Settings
from app.config import settings as default_settings

logger = logging.getLogger(__name__)

INSTRUCTION = (
    "Above are the user's messages from one conversation dated {date}. Extract every "
    "specific fact the user states about themselves, their life, possessions, purchases, "
    "plans, people they know, preferences, numbers, amounts, dates, durations, names and "
    "places. Write each fact as one short standalone sentence in third person starting "
    "with 'The user', copying exact numbers, amounts, names and item names. Keep relative "
    "time phrases (like 'last month') exactly as written. Skip greetings, questions to "
    "the assistant, and generic requests for help that reveal no fact. Return JSON: "
    '{{"facts": ["...", ...]}}. Return {{"facts": []}} if there are none.'
)


class _Pairs(list):
    """A JSON object kept as (key, value) pairs, so repeated keys survive parsing."""


def build_extraction_prompt(messages: list[dict[str, Any]], date_label: str) -> str | None:
    turns = [
        str(m.get("content", "")).strip()
        for m in messages
        if str(m.get("role", "")) == "user"
    ]
    turns = [t for t in turns if t]
    if not turns:
        return None
    body = "\n".join(f"User: {t}" for t in turns)
    return f"{body}\n\n{INSTRUCTION.format(date=date_label)}"


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, _Pairs):
        for _key, value in node:
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


def parse_facts(raw: str, *, max_facts: int) -> list[str]:
    try:
        doc = json.loads(raw, object_pairs_hook=_Pairs)
    except (TypeError, ValueError):
        if raw.strip():
            logger.warning(
                "Fact extraction output was not valid JSON (length %d)", len(raw)
            )
        return []
    root: Any = doc
    if isinstance(doc, _Pairs):
        under_facts = [value for key, value in doc if key == "facts"]
        root = under_facts if under_facts else doc
    out: list[str] = []
    seen: set[str] = set()
    for text in _strings(root):
        text = text.replace("\x00", "")
        fact = " ".join(text.split())
        if len(fact) < 3:
            continue
        key = fact.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(fact)
        if len(out) >= max_facts:
            break
    return out


def extract_facts(
    messages: list[dict[str, Any]],
    *,
    date_label: str,
    settings: Settings | None = None,
) -> list[str]:
    cfg = settings or default_settings
    prompt = build_extraction_prompt(messages, date_label)
    if prompt is None:
        return []
    payload: dict[str, Any] = {
        "model": cfg.fact_extraction_model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "num_ctx": cfg.fact_extraction_num_ctx,
            "num_predict": cfg.fact_extraction_num_predict,
        },
    }
    if cfg.fact_extraction_think is not None:
        payload["think"] = cfg.fact_extraction_think
    headers = {"Content-Type": "application/json"}
    if (cfg.ollama_api_key or "").strip():
        headers["Authorization"] = f"Bearer {cfg.ollama_api_key.strip()}"
    url = cfg.ollama_base_url.rstrip("/") + "/api/generate"
    try:
        with httpx.Client(timeout=cfg.fact_extraction_timeout_seconds) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            body = resp.json()
            raw = body.get("response") or ""
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Fact extraction failed: %s", exc)
        return []
    if body.get("done_reason") == "length":
        logger.warning(
            "Fact extraction output truncated at num_predict for model %s",
            cfg.fact_extraction_model,
        )
    return parse_facts(raw, max_facts=cfg.fact_extraction_max_facts)
