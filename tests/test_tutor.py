"""The tutor: two agents, one student, sessions that end and are filed."""

from __future__ import annotations

import threading

import pytest

from agents.llm import ModelError, Reply, Usage
from agents.memory import FullHistory, MemoryUnavailable, NoMemory
from tutor.service import Busy, Tutor
from tutor.store import Store


class EchoModel:
    """Answers with the student's last words and what it was shown."""

    name, paid = "echo", False

    def __init__(self) -> None:
        self.asked: list[list[dict]] = []
        self.fail_when = None
        self.gate: threading.Event | None = None

    def reply(self, *, system, messages, tools=(), on_text=None):
        self.asked.append(messages)
        if self.gate:
            assert self.gate.wait(5)
        if self.fail_when and self.fail_when(messages):
            raise ModelError("Claude's rate limit was reached.")
        text = f"heard {messages[-1]['content']!r}"
        if on_text:
            on_text(text)
        return Reply(text, {"role": "assistant", "content": text}, usage=Usage(10, 5, 0.25))

    def tool_messages(self, results):
        return []


class SlowMemory(FullHistory):
    """Stands in for MemCache: storing takes time and can fail."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()
        self.release.set()
        self.failures = 0
        self.names: dict[str, str] = {}

    def set_name(self, user_id, name):
        self.names[user_id] = name

    def remember(self, user_id, session):
        assert self.release.wait(5)
        if self.failures:
            self.failures -= 1
            raise MemoryUnavailable("MemCache stored nothing.")
        super().remember(user_id, session)
        return 7


@pytest.fixture
def parts(tmp_path):
    memory, model = SlowMemory(), EchoModel()

    def build(**kwargs) -> Tutor:
        return Tutor(Store(tmp_path / "tutor.db"), memory, model,
                     naive={"no_memory": NoMemory(), "full_history": FullHistory()}, **kwargs)

    return build, memory, model


@pytest.fixture
def tutor(parts):
    tutor = parts[0]()
    yield tutor
    parts[1].release.set()
    tutor.close()


def say(tutor, session_id, text, rival="no_memory"):
    return list(tutor.chat(session_id, text, rival=rival))


def finish(tutor, session_id):
    tutor.end_session(session_id)
    tutor.wait_until_filed()


class TestChat:
    def test_both_agents_answer_and_the_replies_are_kept(self, tutor):
        student = tutor.add_student("Imani")
        session = tutor.open_session(student["id"])
        events = say(tutor, session["id"], "I play the viola")
        done = {e["side"]: e for e in events if e["type"] == "done"}
        assert set(done) == {"memcache", "naive"}
        assert done["memcache"]["cost_usd"] == 0.25
        roles = [m["role"] for m in tutor.state(student["id"])["sessions"][0]["messages"]]
        assert roles[0] == "student" and sorted(roles[1:]) == ["memcache", "naive"]

    def test_each_agent_sees_only_its_own_replies(self, tutor, parts):
        session = tutor.open_session(tutor.add_student("Imani")["id"])
        say(tutor, session["id"], "one")
        parts[2].asked.clear()
        say(tutor, session["id"], "two")
        for messages in parts[2].asked:
            assert [m["role"] for m in messages] == ["user", "assistant", "user"]

    def test_the_next_session_starts_empty_and_only_memory_carries_over(self, tutor, parts):
        student = tutor.add_student("Imani")["id"]
        first = tutor.open_session(student)
        say(tutor, first["id"], "I play the viola")
        finish(tutor, first["id"])
        second = tutor.open_session(student)
        assert second["number"] == 2
        parts[2].asked.clear()
        say(tutor, second["id"], "what do I play?", rival="no_memory")
        prompts = [m[-1]["content"] for m in parts[2].asked]
        assert all(len(m) == 1 for m in parts[2].asked)
        assert sum("viola" in p for p in prompts) == 1

    def test_one_agent_failing_leaves_the_other_and_the_session_usable(self, tutor, parts):
        session = tutor.open_session(tutor.add_student("Imani")["id"])
        model = parts[2]
        seen = []
        model.fail_when = lambda messages: seen.append(1) or len(seen) == 1
        events = say(tutor, session["id"], "one")
        assert sorted(e["type"] for e in events if e["type"] in ("done", "error")) == [
            "done", "error"]
        assert "rate limit" in next(e for e in events if e["type"] == "error")["message"]
        model.fail_when = None
        assert len([e for e in say(tutor, session["id"], "two") if e["type"] == "done"]) == 2

    def test_a_second_message_waits_for_the_first(self, tutor, parts):
        session = tutor.open_session(tutor.add_student("Imani")["id"])
        parts[2].gate = threading.Event()
        stream = tutor.chat(session["id"], "one", rival="no_memory")
        next(stream)
        with pytest.raises(Busy):
            next(tutor.chat(session["id"], "two", rival="no_memory"))
        parts[2].gate.set()
        list(stream)

    def test_replies_are_kept_when_the_page_is_closed_midway(self, tutor, parts):
        student = tutor.add_student("Imani")["id"]
        session = tutor.open_session(student)
        parts[2].gate = threading.Event()
        stream = tutor.chat(session["id"], "one", rival="no_memory")
        next(stream)
        del stream  # the page is gone; nobody reads the rest
        parts[2].gate.set()
        tutor.wait_until_idle()
        assert len(tutor.state(student)["sessions"][0]["messages"]) == 3
        say(tutor, session["id"], "two")

    def test_ended_session_takes_no_more_messages(self, tutor):
        session = tutor.open_session(tutor.add_student("Imani")["id"])
        say(tutor, session["id"], "one")
        finish(tutor, session["id"])
        with pytest.raises(ValueError, match="ended"):
            say(tutor, session["id"], "two")

    def test_spending_limit(self, parts):
        parts[2].paid = True
        tutor = parts[0](max_usd=0.5)
        session = tutor.open_session(tutor.add_student("Imani")["id"])
        say(tutor, session["id"], "one")   # two replies at $0.25
        with pytest.raises(ValueError, match=r"\$0.50"):
            say(tutor, session["id"], "two")
        tutor.close()


class TestFiling:
    def test_states_go_from_open_to_filing_to_filed(self, tutor, parts):
        student = tutor.add_student("Imani")["id"]
        session = tutor.open_session(student)
        say(tutor, session["id"], "one")
        parts[1].release.clear()
        tutor.end_session(session["id"])
        assert tutor.state(student)["sessions"][0]["status"] == "filing"
        parts[1].release.set()
        tutor.wait_until_filed()
        filed = tutor.state(student)["sessions"][0]
        assert (filed["status"], filed["facts"]) == ("filed", 7)

    def test_a_failure_is_shown_and_can_be_retried(self, tutor, parts):
        student = tutor.add_student("Imani")["id"]
        session = tutor.open_session(student)
        say(tutor, session["id"], "one")
        parts[1].failures = 1
        finish(tutor, session["id"])
        failed = tutor.state(student)["sessions"][0]
        assert failed["status"] == "failed" and "stored nothing" in failed["error"]
        tutor.retry_filing(session["id"])
        tutor.wait_until_filed()
        assert tutor.state(student)["sessions"][0]["status"] == "filed"

    def test_an_empty_session_is_dropped(self, tutor):
        student = tutor.add_student("Imani")["id"]
        finish(tutor, tutor.open_session(student)["id"])
        assert tutor.state(student)["sessions"] == []

    def test_there_is_one_open_session_at_a_time(self, tutor):
        student = tutor.add_student("Imani")["id"]
        assert tutor.open_session(student)["id"] == tutor.open_session(student)["id"]


class TestRestart:
    def test_naive_memories_are_rebuilt_from_the_stored_transcripts(self, parts):
        build, _, model = parts
        tutor = build()
        student = tutor.add_student("Imani")["id"]
        first = tutor.open_session(student)
        say(tutor, first["id"], "I play the viola")
        finish(tutor, first["id"])
        tutor.close()
        again = build()
        model.asked.clear()
        say(again, again.open_session(student)["id"], "what do I play?", rival="full_history")
        assert all("viola" in m[-1]["content"] for m in model.asked)
        again.close()

    def test_filing_cut_off_by_a_restart_can_be_retried(self, parts):
        build, memory, _ = parts
        tutor = build()
        student = tutor.add_student("Imani")["id"]
        session = tutor.open_session(student)
        say(tutor, session["id"], "one")
        tutor.store.set_status(session["id"], "filing")
        tutor.close()
        again = build()
        stopped = again.state(student)["sessions"][0]
        assert stopped["status"] == "failed" and "stopped" in stopped["error"]
        again.retry_filing(session["id"])
        again.wait_until_filed()
        assert again.state(student)["sessions"][0]["status"] == "filed"
        again.close()


class TestStudents:
    def test_ids_have_a_fixed_length_so_none_begins_with_another(self, tutor):
        ids = [tutor.add_student(name)["id"] for name in ("Ann", "Anna")]
        assert len({len(i) for i in ids}) == 1
        assert all(i.startswith("demo-ui-tutor-") for i in ids)

    def test_the_name_is_given_to_memcache_directly(self, tutor, parts):
        student = tutor.add_student("  Imani ")
        assert parts[1].names == {student["id"]: "Imani"}

    @pytest.mark.parametrize("name", ["", "   ", "x" * 61])
    def test_a_name_is_required(self, tutor, name):
        with pytest.raises(ValueError):
            tutor.add_student(name)

    def test_delete_removes_the_student_everywhere(self, tutor, parts):
        student = tutor.add_student("Imani")["id"]
        session = tutor.open_session(student)
        say(tutor, session["id"], "I play the viola")
        finish(tutor, session["id"])
        tutor.delete_student(student)
        assert tutor.students() == []
        assert parts[1].recall(student, "x", "viola").text == ""
        assert tutor.naive["full_history"].recall(student, "x", "viola").text == ""

    def test_delete_waits_for_filing(self, tutor, parts):
        student = tutor.add_student("Imani")["id"]
        session = tutor.open_session(student)
        say(tutor, session["id"], "one")
        parts[1].release.clear()
        tutor.end_session(session["id"])
        with pytest.raises(Busy):
            tutor.delete_student(student)
        assert len(tutor.students()) == 1


class TestExample:
    def test_the_example_has_earlier_sessions_filed_in_order(self, tutor, parts):
        student = tutor.add_example()
        tutor.wait_until_filed()
        sessions = tutor.state(student["id"])["sessions"]
        assert [s["number"] for s in sessions] == [1, 2, 3]
        assert {s["status"] for s in sessions} == {"filed"}
        assert sessions[0]["started_at"] < sessions[1]["started_at"]
        text = parts[1].recall(student["id"], "x", "q").text
        assert text.index("[Session 1") < text.index("[Session 3")
