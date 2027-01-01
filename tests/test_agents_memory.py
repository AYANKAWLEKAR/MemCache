"""The four memories: what each keeps, returns, and does when it fails."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import httpx
import pytest

from agents import service
from agents.memory import (
    FullHistory,
    MemCacheMemory,
    MemoryUnavailable,
    NoMemory,
    Session,
    VectorSearch,
)
from agents.service import serialize
from app.config import settings

WORDS = ["essay", "robotics", "aid", "boston", "deadline", "sister", "chess", "gpa"]


def fake_embed(texts: list[str]) -> list[list[float]]:
    """One dimension per known word, so similarity is shared vocabulary."""
    return [[float(t.lower().count(w)) + 0.01 for w in WORDS] for t in texts]


def session(n: int, *turns: str, title: str = "") -> Session:
    roles = ("user", "assistant")
    return Session(
        id=f"s{n}", title=title or f"Session {n}",
        messages=[{"role": roles[i % 2], "content": t} for i, t in enumerate(turns)],
    )


class TestNoMemory:
    def test_forgets_everything(self):
        memory = NoMemory()
        memory.remember("u", session(1, "I run the robotics club"))
        assert memory.recall("u", "s2", "robotics").text == ""


class TestFullHistory:
    def test_returns_every_session_in_order(self):
        memory = FullHistory()
        for n in range(1, 13):
            memory.remember("u", session(n, f"fact {n}", "noted"))
        text = memory.recall("u", "now", "anything").text
        positions = [text.index(f"fact {n}\n") for n in range(1, 13)]
        assert positions == sorted(positions)

    def test_drops_the_oldest_when_over_budget_and_says_so(self):
        memory = FullHistory(max_tokens=60)
        for n in range(1, 6):
            memory.remember("u", session(n, f"fact {n} " + "word " * 20))
        recalled = memory.recall("u", "now", "q")
        assert "fact 5" in recalled.text and "fact 1" not in recalled.text
        assert recalled.tokens <= 60
        assert any("oldest" in w for w in recalled.warnings)


class TestVectorSearch:
    def test_returns_the_closest_passages_within_budget(self):
        memory = VectorSearch(embed=fake_embed, dims=len(WORDS), max_tokens=30)
        memory.remember("u", session(1, "I lead the robotics club", "Great"))
        memory.remember("u", session(2, "My sister likes chess", "Nice"))
        recalled = memory.recall("u", "now", "robotics essay")
        assert "robotics club" in recalled.text
        assert recalled.tokens <= 30

    def test_long_text_is_split_and_every_piece_keeps_its_title(self):
        # The embedding model reads 256 tokens. An unsplit plan would be ranked
        # by its opening lines only.
        memory = VectorSearch(embed=fake_embed, dims=len(WORDS), max_tokens=250)
        body = "\n".join(["filler line about nothing much"] * 60 + ["chess on day 7"])
        memory.remember("u", session(1, body, title="Bart's plan"))
        text = memory.recall("u", "now", "chess").text
        assert "chess on day 7" in text
        assert "Bart's plan" in text

    def test_passages_are_shown_oldest_first(self):
        memory = VectorSearch(embed=fake_embed, dims=len(WORDS))
        memory.remember("u", session(1, "chess"))
        memory.remember("u", session(2, "chess chess chess"))
        text = memory.recall("u", "now", "chess").text
        assert text.index("Session 1") < text.index("Session 2")


@pytest.mark.parametrize("make", [
    FullHistory, lambda: VectorSearch(embed=fake_embed, dims=len(WORDS)),
])
class TestStoreBacked:
    def test_users_never_see_each_other(self, make):
        memory = make()
        memory.remember("ann", session(1, "my gpa is 3.9"))
        assert memory.recall("bob", "now", "gpa").text == ""

    def test_forget_removes_one_user_only(self, make):
        memory = make()
        memory.remember("ann", session(1, "my gpa is 3.9"))
        memory.remember("bob", session(1, "my gpa is 3.1"))
        memory.forget("ann")
        assert memory.recall("ann", "now", "gpa").text == ""
        assert "3.1" in memory.recall("bob", "now", "gpa").text

    def test_remembering_a_session_twice_keeps_one_copy(self, make):
        memory = make()
        for _ in range(2):
            memory.remember("ann", session(1, "my gpa is 3.9"))
        assert memory.recall("ann", "now", "gpa").text.count("3.9") == 1


class FakeService:
    """Stands in for the MemCache API and the count of stored facts."""

    def __init__(self, stored: list[int | None], recall=(200, None)) -> None:
        self.stored, self.recall_reply = stored, recall
        self.sent: list[tuple[str, dict]] = []
        self.client = httpx.Client(transport=httpx.MockTransport(self._handle),
                                   base_url="http://memcache.test")

    def _handle(self, request):
        self.sent.append((request.url.path, json.loads(request.content)))
        if request.url.path == "/memory/ingest":
            return httpx.Response(202, json={"status": "accepted"})
        status, body = self.recall_reply
        return httpx.Response(status, json=body or {
            "context": "The user leads robotics.", "status": "ok", "warnings": [],
            "sources": [{"tier": "L2", "type": "fact", "details": {}}]})

    def memory(self, **kwargs) -> MemCacheMemory:
        return MemCacheMemory(
            self.client, {"X-API-Key": "k"},
            fact_count=lambda sid: self.stored.pop(0), pause=0, **kwargs)

    def ingests(self) -> int:
        return sum(path == "/memory/ingest" for path, _ in self.sent)


class TestMemCache:
    def test_recall_sends_the_budget_and_returns_the_context(self):
        service = FakeService([])
        recalled = service.memory(max_tokens=900).recall("u", "s9", "clubs?")
        assert recalled.text == "The user leads robotics."
        assert service.sent[0] == ("/memory/retrieve", {
            "session_id": "s9", "user_id": "u", "query": "clubs?", "max_tokens": 900})

    def test_remember_passes_the_date_and_confirms_storage(self):
        # None: not stored yet. The first check looks for an earlier attempt.
        service = FakeService([None, 4])
        when = datetime(2026, 10, 1, tzinfo=UTC)
        s = Session("s1", "t", [{"role": "user", "content": "hi"}], occurred_at=when)
        assert service.memory().remember("u", s) == 4
        assert service.sent[0][1]["occurred_at"] == when.isoformat()

    def test_skipped_ingest_is_retried(self):
        # The service answers 202 even when it then stores nothing.
        service = FakeService([None, None, 3])
        assert service.memory().remember("u", session(1, "hi")) == 3
        assert service.ingests() == 2

    def test_never_stored_is_an_error(self):
        service = FakeService([None] * 4)
        with pytest.raises(MemoryUnavailable, match="s1"):
            service.memory().remember("u", session(1, "hi"))
        assert service.ingests() == 3

    def test_already_stored_session_is_not_sent_again(self):
        # Sending it twice would store a second episode.
        service = FakeService([5])
        assert service.memory().remember("u", session(1, "hi")) == 5
        assert service.ingests() == 0

    def test_no_facts_is_an_error_when_facts_are_required(self):
        service = FakeService([None, 0])
        with pytest.raises(MemoryUnavailable, match="no facts"):
            service.memory(require_facts=True).remember("u", session(1, "plan"))

    def test_service_failure_is_readable(self):
        service = FakeService([], recall=(503, {"detail": "down"}))
        with pytest.raises(MemoryUnavailable, match="503"):
            service.memory().recall("u", "s", "q")

    def test_degraded_recall_carries_its_warnings(self):
        service = FakeService([], recall=(200, {
            "context": "", "sources": [], "status": "degraded",
            "warnings": ["neo4j unavailable"]}))
        assert service.memory().recall("u", "s", "q").warnings == ["neo4j unavailable"]

    def test_set_name_updates_the_profile(self):
        service = FakeService([])
        service.memory().set_name("u-1", "Imani")
        assert service.sent == [("/profile/u-1", {"display_name": "Imani"})]


class TestOneEmbeddingAtATime:
    def test_two_models_never_run_together(self):
        running, most = [], []

        class Model:
            def encode(self, text, **options):
                running.append(1)
                most.append(len(running))
                time.sleep(0.01)
                running.pop()
                return [text, options]

        models = [Model(), Model()]
        serialize(*models)
        with ThreadPoolExecutor(4) as pool:
            out = list(pool.map(lambda i: models[i % 2].encode(i, normalize=True), range(12)))
        assert max(most) == 1
        assert out[3] == [3, {"normalize": True}]


class TestServiceProblems:
    @pytest.fixture
    def healthy(self, monkeypatch):
        health = {n: {"ok": True, "detail": "ok"} for n in ("redis", "postgres", "neo4j")}
        monkeypatch.setattr(service, "_health", lambda: health)
        monkeypatch.setattr(service, "_ollama_models",
                            lambda: {settings.ollama_model, settings.fact_extraction_model})
        return health

    def test_none_when_healthy(self, healthy):
        assert service.service_problems() == []

    def test_a_database_that_is_down_is_named(self, healthy):
        healthy["postgres"] = {"ok": False, "detail": "connection refused\nIs it running?"}
        assert service.service_problems() == ["postgres: connection refused"]

    def test_a_missing_model_says_how_to_get_it(self, healthy, monkeypatch):
        monkeypatch.setattr(service, "_ollama_models", lambda: {settings.ollama_model})
        assert service.service_problems() == [
            f"missing model, run: ollama pull {settings.fact_extraction_model}"]

    def test_ollama_down(self, healthy, monkeypatch):
        def down():
            raise httpx.ConnectError("refused")

        monkeypatch.setattr(service, "_ollama_models", down)
        assert "Ollama is not running" in service.service_problems()[0]
