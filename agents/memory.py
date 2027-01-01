"""Four ways for an agent to remember earlier sessions.

    NoMemory       nothing
    FullHistory    every past session, oldest first
    VectorSearch   the passages closest to the question, within a budget
    MemCache       this repository's service

`FullHistory` and `VectorSearch` keep their data in a LangGraph Store, which is
LangGraph's own long-term memory. `VectorSearch` and `MemCache` get the same
token budget, so they compete on what they choose to recall.

A memory failure raises `MemoryUnavailable`. It is never reported as "nothing
to recall", because that would count an outage as a wrong answer.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from langgraph.store.memory import InMemoryStore

from evals.scoring import count_tokens

#: The service's own default budget.
RECALL_TOKENS = 2_000
#: MiniLM reads at most 256 word pieces, which run slightly shorter than
#: cl100k tokens, and each passage also carries its session's title.
PASSAGE_TOKENS = 160
INGEST_ATTEMPTS = 3
#: More than any session count here. The store needs an explicit limit.
ALL = 100_000


class MemoryUnavailable(RuntimeError):
    """The memory could not store or recall. The message is fit to show a user."""


@dataclass(frozen=True)
class Session:
    id: str
    title: str
    messages: list[dict]
    occurred_at: datetime | None = None


@dataclass(frozen=True)
class Recalled:
    text: str = ""
    tokens: int = 0
    sources: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class Memory(Protocol):
    name: str

    def recall(self, user_id: str, session_id: str, query: str) -> Recalled: ...

    def remember(self, user_id: str, session: Session) -> int | None:
        """Store a finished session. Returns the number of facts, if counted."""

    def forget(self, user_id: str) -> None: ...


class NoMemory:
    name = "no_memory"

    def recall(self, user_id: str, session_id: str, query: str) -> Recalled:
        return Recalled()

    def remember(self, user_id: str, session: Session) -> None:
        return None

    def forget(self, user_id: str) -> None:
        return None


def _transcript(session: Session) -> str:
    turns = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in session.messages)
    return f"[{session.title}]\n{turns}\n"


class _StoreBacked:
    """Keeps one namespace per user in a LangGraph Store."""

    def __init__(self, store: InMemoryStore) -> None:
        self._store = store
        self._order = 0

    def _put(self, user_id: str, session_id: str, texts: list[str]) -> None:
        for i, text in enumerate(texts):
            self._order += 1
            self._store.put(
                (user_id,), f"{session_id}/{i:04d}", {"text": text, "order": self._order}
            )

    def _all(self, user_id: str) -> list[Any]:
        items = self._store.search((user_id,), limit=ALL)
        return sorted(items, key=lambda item: item.value["order"])

    def _drop(self, user_id: str, session_id: str | None = None) -> None:
        for item in self._all(user_id):
            if session_id is None or item.key.startswith(f"{session_id}/"):
                self._store.delete((user_id,), item.key)

    def forget(self, user_id: str) -> None:
        self._drop(user_id)


class FullHistory(_StoreBacked):
    name = "full_history"

    def __init__(self, max_tokens: int = 200_000) -> None:
        super().__init__(InMemoryStore())
        self.max_tokens = max_tokens

    def remember(self, user_id: str, session: Session) -> None:
        self._drop(user_id, session.id)
        self._put(user_id, session.id, [_transcript(session)])

    def recall(self, user_id: str, session_id: str, query: str) -> Recalled:
        texts = [item.value["text"] for item in self._all(user_id)]
        kept: list[str] = []
        for text in reversed(texts):
            if count_tokens("\n".join([text, *kept])) > self.max_tokens:
                break
            kept.insert(0, text)
        dropped = len(texts) - len(kept)
        text = "\n".join(kept)
        return Recalled(
            text, count_tokens(text),
            warnings=[f"left out the oldest {dropped} sessions to fit"] if dropped else [],
        )


def minilm(texts: list[str]) -> list[list[float]]:
    """The embedding model MemCache uses, as a separate instance.

    Sharing the service's own instance across threads caused a deadlock; see
    `evals.runner._eval_embedder`.
    """
    from evals.runner import _eval_embedder

    vectors = _eval_embedder().encode(texts, normalize_embeddings=True)
    return [[float(x) for x in v] for v in vectors]


class VectorSearch(_StoreBacked):
    name = "vector_search"

    def __init__(
        self,
        embed: Callable[[list[str]], list[list[float]]] = minilm,
        dims: int = 384,
        max_tokens: int = RECALL_TOKENS,
    ) -> None:
        super().__init__(
            InMemoryStore(index={"embed": embed, "dims": dims, "fields": ["text"]})
        )
        self.max_tokens = max_tokens

    def remember(self, user_id: str, session: Session) -> None:
        self._drop(user_id, session.id)
        self._put(user_id, session.id, [
            f"[{session.title}] {m['role'].capitalize()}: {passage}"
            for m in session.messages
            for passage in _passages(m["content"])
        ])

    def recall(self, user_id: str, session_id: str, query: str) -> Recalled:
        ranked = self._store.search((user_id,), query=query, limit=ALL)
        chosen: list[Any] = []
        used = 0
        for item in ranked:
            size = count_tokens(item.value["text"] + "\n")
            if used + size <= self.max_tokens:
                chosen.append(item)
                used += size
        chosen.sort(key=lambda item: item.value["order"])
        text = "\n".join(item.value["text"] for item in chosen)
        return Recalled(
            text, count_tokens(text),
            sources=[{"text": i.value["text"], "score": i.score} for i in chosen],
        )


def _passages(text: str) -> list[str]:
    """Split on line breaks into pieces the embedding model can read whole."""
    pieces: list[str] = []
    current = ""
    for line in _lines(text):
        joined = f"{current}\n{line}" if current else line
        if current and count_tokens(joined) > PASSAGE_TOKENS:
            pieces.append(current)
            joined = line
        current = joined
    return [*pieces, current] if current else pieces


def _lines(text: str) -> list[str]:
    """Lines, with any over-long line broken at word boundaries."""
    out: list[str] = []
    for line in text.splitlines():
        words, current = line.split(), ""
        if count_tokens(line) <= PASSAGE_TOKENS:
            out.append(line)
            continue
        for word in words:
            joined = f"{current} {word}".strip()
            if current and count_tokens(joined) > PASSAGE_TOKENS:
                out.append(current)
                joined = word
            current = joined
        out.append(current)
    return [line for line in out if line.strip()]


class MemCacheMemory:
    name = "memcache"

    def __init__(
        self,
        client: Any,
        headers: dict[str, str],
        *,
        fact_count: Callable[[str], int | None],
        forget: Callable[[str], None] | None = None,
        max_tokens: int = RECALL_TOKENS,
        require_facts: bool = False,
        pause: float = 2.0,
    ) -> None:
        """`fact_count` gives a session's stored facts, or None if not stored."""
        self._client = client
        self._headers = headers
        self._fact_count = fact_count
        self._forget = forget
        self.max_tokens = max_tokens
        self.require_facts = require_facts
        self._pause = pause

    def _send(self, method: str, path: str, body: dict) -> Any:
        import httpx

        try:
            resp = self._client.request(method, path, headers=self._headers, json=body)
        except httpx.HTTPError as exc:
            raise MemoryUnavailable(f"MemCache did not respond: {exc}") from exc
        if resp.status_code >= 400:
            raise MemoryUnavailable(
                f"MemCache returned {resp.status_code}: {resp.text[:200]}"
            )
        return resp.json()

    def recall(self, user_id: str, session_id: str, query: str) -> Recalled:
        body = self._send("POST", "/memory/retrieve", {
            "session_id": session_id,
            "user_id": user_id,
            "query": query,
            "max_tokens": self.max_tokens,
        })
        return Recalled(
            body["context"], count_tokens(body["context"]),
            sources=body.get("sources", []), warnings=body.get("warnings", []),
        )

    def remember(self, user_id: str, session: Session) -> int:
        """Send a session and confirm that it was stored.

        The service accepts a session before processing it and stores nothing
        when summarization fails, so acceptance alone proves nothing.
        """
        facts = self._fact_count(session.id)
        body = {
            "session_id": session.id,
            "user_id": user_id,
            "messages": session.messages,
        }
        if session.occurred_at:
            body["occurred_at"] = session.occurred_at.isoformat()
        for attempt in range(INGEST_ATTEMPTS):
            if facts is not None:
                break
            if attempt:
                time.sleep(self._pause)
            self._send("POST", "/memory/ingest", body)
            facts = self._fact_count(session.id)
        if facts is None:
            raise MemoryUnavailable(
                f"MemCache stored nothing for {session.id} after {INGEST_ATTEMPTS} attempts."
            )
        if self.require_facts and not facts:
            raise MemoryUnavailable(f"MemCache stored {session.id} with no facts.")
        return facts

    def set_name(self, user_id: str, name: str) -> None:
        """Say who the user is, rather than leave it to be inferred."""
        self._send("PATCH", f"/profile/{user_id}", {"display_name": name})

    def forget(self, user_id: str) -> None:
        if self._forget:
            self._forget(user_id)
