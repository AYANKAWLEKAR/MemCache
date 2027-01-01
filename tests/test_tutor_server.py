"""The tutor's HTTP server: streaming, errors, and who may call it."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from agents.memory import FullHistory, MemoryUnavailable, NoMemory
from tests.test_tutor import EchoModel, SlowMemory
from tutor.server import create_app
from tutor.service import Tutor
from tutor.store import Store


@pytest.fixture
def tutor(tmp_path):
    tutor = Tutor(Store(tmp_path / "t.db"), SlowMemory(), EchoModel(),
                  naive={"no_memory": NoMemory(), "full_history": FullHistory()})
    yield tutor
    tutor.close()


@pytest.fixture
def client(tutor):
    return TestClient(create_app(tutor, problems=lambda: []), base_url="http://127.0.0.1:8502")


def start(client) -> tuple[str, str]:
    student = client.post("/api/students", json={"name": "Imani"}).json()["id"]
    return student, client.post(f"/api/students/{student}/sessions").json()["id"]


def test_page_and_assets_are_served(client):
    assert "<title>" in client.get("/").text
    for asset in ("/static/app.js", "/static/style.css"):
        assert client.get(asset).status_code == 200


def test_a_conversation_end_to_end(client, tutor):
    student, session = start(client)
    resp = client.post(f"/api/sessions/{session}/messages",
                       json={"text": "I play viola", "rival": "no_memory"})
    events = [json.loads(line) for line in resp.text.splitlines()]
    assert [e["type"] for e in events].count("done") == 2
    assert client.post(f"/api/sessions/{session}/end").status_code == 202
    tutor.wait_until_filed()
    state = client.get(f"/api/students/{student}").json()
    assert state["sessions"][0]["status"] == "filed"
    assert client.delete(f"/api/students/{student}").status_code == 204
    assert client.get("/api/status").json()["students"] == []


def test_status_names_the_model_the_rivals_and_the_problems(tutor):
    app = create_app(tutor, problems=lambda: ["postgres: refused"])
    status = TestClient(app, base_url="http://localhost:8502").get("/api/status").json()
    assert status["model"] == "echo" and status["paid"] is False
    assert status["rivals"] == ["no_memory", "full_history"]
    assert status["problems"] == ["postgres: refused"]
    assert len(status["questions"]) == 3


@pytest.mark.parametrize(("body", "code", "words"), [
    ({"text": "  ", "rival": "no_memory"}, 400, "Write a message"),
    ({"text": "hi", "rival": "psychic"}, 400, "no agent"),
])
def test_bad_messages_are_refused_before_streaming(client, body, code, words):
    _, session = start(client)
    resp = client.post(f"/api/sessions/{session}/messages", json=body)
    assert resp.status_code == code and words in resp.json()["detail"]


def test_missing_student_is_404(client):
    assert client.get("/api/students/nobody").status_code == 404


def test_memcache_down_is_503_with_the_reason(client, tutor):
    def down(*args):
        raise MemoryUnavailable("MemCache did not respond")

    tutor.memcache.set_name = down
    resp = client.post("/api/students", json={"name": "Imani"})
    assert resp.status_code == 503 and "did not respond" in resp.json()["detail"]
    assert tutor.students() == []


class TestWhoMayCall:
    """Any web page can send requests to this port, and a message costs money."""

    def test_another_site_is_refused(self, client):
        for origin in ("https://evil.example", "http://127.0.0.1:9999", "null"):
            resp = client.post("/api/students", json={"name": "x"}, headers={"Origin": origin})
            assert resp.status_code == 403

    def test_the_page_itself_is_allowed(self, client):
        resp = client.post("/api/students", json={"name": "x"},
                           headers={"Origin": "http://127.0.0.1:8502"})
        assert resp.status_code == 201

    def test_another_host_name_for_this_machine_is_refused(self, tutor):
        client = TestClient(create_app(tutor, problems=lambda: []),
                            base_url="http://evil.example:8502")
        assert client.get("/api/status").status_code == 400
