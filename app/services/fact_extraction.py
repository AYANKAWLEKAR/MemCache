"""Per-session fact extraction via Ollama, over the user's turns only."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Iterator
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
    "the assistant, and generic requests for help that reveal no fact. Do not report "
    "the conversation's own date, time or timestamp as a fact. Return JSON: "
    '{{"facts": ["...", ...]}}. Return {{"facts": []}} if there are none.'
)


class _Pairs(list):
    """A JSON object kept as (key, value) pairs, so repeated keys survive parsing."""


# Matches a complete, well-formed JSON string literal (quotes included), so a
# truncated trailing literal with no closing quote is never matched.
_STRING_LITERAL_RE = re.compile(r'"(?:[^"\\]|\\.)*"')
# The instruction's own wording, which the model sometimes returns as a fact.
_PROMPT_ECHO_RE = re.compile(r"(?i)\bconversation dated\b")
_FACTS_KEY_RE = re.compile(r'"facts"\s*:')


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


def _normalize_facts(strings: Iterable[str], *, max_facts: int) -> list[str]:
    """Whitespace-normalize, strip NULs, dedup (case-insensitively) and cap facts."""
    out: list[str] = []
    seen: set[str] = set()
    for text in strings:
        text = text.replace("\x00", "")
        fact = " ".join(text.split())
        if len(fact) < 3 or _PROMPT_ECHO_RE.search(fact):
            continue
        key = fact.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(fact)
    if len(out) > max_facts:
        logger.warning(
            "Fact extraction dropped %d fact(s) beyond the maximum of %d",
            len(out) - max_facts,
            max_facts,
        )
    return out[:max_facts]


def _salvage_raw_facts(raw: str) -> list[str]:
    """Recover complete fact strings from JSON truncated mid-array.

    Finds the ``"facts"`` key, then pulls out every *complete* JSON string
    literal that follows it. An incomplete trailing literal (no closing
    quote, because generation was cut off) never matches and is dropped.
    Returns [] if there is no ``"facts"`` key.
    """
    key_match = _FACTS_KEY_RE.search(raw)
    if key_match is None:
        return []
    tail = raw[key_match.end():]
    facts: list[str] = []
    for literal_match in _STRING_LITERAL_RE.finditer(tail):
        try:
            facts.append(json.loads(literal_match.group(0)))
        except (TypeError, ValueError):
            continue
    return facts


def parse_facts(raw: str, *, max_facts: int) -> list[str]:
    try:
        doc = json.loads(raw, object_pairs_hook=_Pairs)
    except (TypeError, ValueError):
        if not raw.strip():
            return []
        out = _normalize_facts(_salvage_raw_facts(raw), max_facts=max_facts)
        if out:
            logger.warning(
                "Fact extraction output was not valid JSON (length %d); "
                "salvaged %d fact(s) from truncated output",
                len(raw),
                len(out),
            )
        else:
            logger.warning(
                "Fact extraction output was not valid JSON (length %d)", len(raw)
            )
        return out
    root: Any = doc
    if isinstance(doc, _Pairs):
        under_facts = [value for key, value in doc if key == "facts"]
        root = under_facts if under_facts else doc
    return _normalize_facts(_strings(root), max_facts=max_facts)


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
