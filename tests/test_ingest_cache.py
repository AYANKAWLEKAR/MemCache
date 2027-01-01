"""Replaying recorded Ollama responses while a benchmark question is seeded."""

import httpx
import pytest

from evals.longmemeval.ingest_cache import cached_ollama

URL = "http://localhost:11434/api/generate"
TASK_A = "11111111-1111-4111-8111-111111111111"
TASK_B = "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def ollama(monkeypatch):
    """Counts real posts; echoes the prompt so replays can be told apart."""
    calls = []

    def post(self, url, **kwargs):
        calls.append(url)
        body = {"response": f"echo {kwargs['json'].get('prompt')}", "n": len(calls)}
        status = 500 if kwargs["json"].get("prompt") == "fail" else 200
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", post)
    return calls


def _post(prompt, url=URL):
    with httpx.Client() as client:
        return client.post(url, json={"model": "m", "prompt": prompt})


def test_same_request_is_answered_from_disk_across_uses(tmp_path, ollama):
    with cached_ollama(tmp_path, "http://localhost:11434"):
        first = _post("a").json()
    with cached_ollama(tmp_path, "http://localhost:11434"):
        again = _post("a")
        again.raise_for_status()
    assert again.json() == first
    assert len(ollama) == 1


def test_changed_prompt_misses(tmp_path, ollama):
    with cached_ollama(tmp_path, "http://localhost:11434"):
        _post("a")
        _post("b")
    assert len(ollama) == 2


def test_failures_and_other_urls_are_never_cached(tmp_path, ollama):
    with cached_ollama(tmp_path, "http://localhost:11434"):
        for _ in range(2):
            _post("fail")
            _post("a", url="http://testserver/memory/ingest")
    assert len(ollama) == 4


def test_random_task_ids_do_not_defeat_the_cache(tmp_path, ollama):
    """Task ids are fresh UUIDs each run, so replies are mapped to the new ids."""
    with cached_ollama(tmp_path, "http://localhost:11434"):
        _post(f"task {TASK_A}")
        replay = _post(f"task {TASK_B}").json()
    assert len(ollama) == 1
    assert replay["response"] == f"echo task {TASK_B}"


def test_client_is_restored_afterwards(tmp_path, ollama):
    before = httpx.Client.post
    with cached_ollama(tmp_path, "http://localhost:11434"):
        assert httpx.Client.post is not before
    assert httpx.Client.post is before


def test_none_disables_caching(ollama):
    with cached_ollama(None, "http://localhost:11434"):
        _post("a")
        _post("a")
    assert len(ollama) == 2


def test_empty_replies_are_not_cached(tmp_path, monkeypatch):
    """A blank summary makes ingest skip the session; the retry must reach the model."""
    replies = iter(["", "a summary"])

    def post(self, url, **_kwargs):
        return httpx.Response(
            200, json={"response": next(replies)}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    with cached_ollama(tmp_path, "http://localhost:11434"):
        assert _post("a").json()["response"] == ""
        assert _post("a").json()["response"] == "a summary"
