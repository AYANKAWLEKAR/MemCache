"""Run one conversation past two agents that differ only in their memory.

    student's message --+--> naive agent     --> reply, kept on the naive side
                        +--> MemCache agent  --> reply, kept on the MemCache side

    session ends --> naive memories store it at once
                 --> MemCache stores it in the background:
                     open --> filing --> filed (with a fact count)
                                  |
                                  +----> failed --> filing (retry)

Each side keeps its own replies, so neither agent reads the other's answers.
"""

from __future__ import annotations

import logging
import queue
import secrets
import threading
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import datetime
from typing import Any

from agents.graph import Agent
from agents.llm import ChatModel, ModelError
from agents.memory import Memory, MemoryUnavailable, Session
from tutor import prompts
from tutor.store import Store

logger = logging.getLogger(__name__)

USER_PREFIX = "demo-ui-tutor-"
SIDES = ("naive", "memcache")
MAX_MESSAGE = 8_000
MAX_NAME = 60


class Busy(RuntimeError):
    """Something is still running. The message says what to wait for."""


class Tutor:
    def __init__(
        self,
        store: Store,
        memcache: Any,
        model: ChatModel,
        *,
        naive: Mapping[str, Memory],
        max_usd: float = 5.0,
    ) -> None:
        self.store = store
        self.memcache = memcache
        self.model = model
        self.naive = dict(naive)
        self.max_usd = max_usd
        self.spent = 0.0
        self._lock = threading.Lock()
        self._replying: set[str] = set()
        self._replies: set[Future] = set()
        self._filings: set[Future] = set()
        self._reply_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="reply")
        # One at a time, so that sessions reach MemCache in order.
        self._filing_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="filing")

        store.fail_interrupted("The tutor stopped before this session was filed.")
        for student in store.students():
            for session in store.sessions(student["id"]):
                if session["status"] != "open":
                    self._remember_naive(session)

    def close(self) -> None:
        self._filing_pool.shutdown(wait=True, cancel_futures=True)
        self._reply_pool.shutdown(wait=True, cancel_futures=True)

    def wait_until_filed(self) -> None:
        wait(list(self._filings))

    def wait_until_idle(self) -> None:
        wait(list(self._replies))

    # ----------------------------------------------------------- students

    def add_student(self, name: str, *, example: bool = False) -> dict:
        name = " ".join(name.split())
        if not 0 < len(name) <= MAX_NAME:
            raise ValueError(f"Enter a first name of up to {MAX_NAME} characters.")
        # Random and of fixed length: no id is the beginning of another.
        student_id = f"{USER_PREFIX}{secrets.token_hex(8)}"
        self.memcache.set_name(student_id, name)
        return self.store.add_student(student_id, name, example)

    def students(self) -> list[dict]:
        return self.store.students()

    def state(self, student_id: str) -> dict:
        return {
            "student": self.store.student(student_id),
            "sessions": [
                {**s, "messages": self.store.messages(s["id"])}
                for s in self.store.sessions(student_id)
            ],
        }

    def add_example(self) -> dict:
        """The example student, with three past sessions sent for filing."""
        for student in self.store.students():
            if student["example"]:
                return student
        student = self.add_student(prompts.EXAMPLE_NAME, example=True)
        for started_at, turns in prompts.EXAMPLE_SESSIONS:
            session = self.store.add_session(student["id"], started_at)
            for said, answered in turns:
                self.store.add_message(session["id"], "student", said)
                for side in SIDES:
                    self.store.add_message(session["id"], side, answered)
            self.end_session(session["id"])
        return student

    def delete_student(self, student_id: str) -> None:
        self.store.student(student_id)
        with self._lock:
            sessions = self.store.sessions(student_id)
            if any(s["status"] == "filing" for s in sessions):
                raise Busy("MemCache is still filing a session. Delete when it finishes.")
            if any(s["id"] in self._replying for s in sessions):
                raise Busy("A reply is still being written. Delete when it finishes.")
        self.memcache.forget(student_id)
        for memory in self.naive.values():
            memory.forget(student_id)
        self.store.delete_student(student_id)

    # ----------------------------------------------------------- sessions

    def open_session(self, student_id: str) -> dict:
        self.store.student(student_id)
        with self._lock:
            for session in self.store.sessions(student_id):
                if session["status"] == "open":
                    return session
            return self.store.add_session(student_id, datetime.now().astimezone())

    def end_session(self, session_id: str) -> None:
        session = self.store.session(session_id)
        with self._lock:
            if session_id in self._replying:
                raise Busy("A reply is still being written. End the session after it.")
        if session["status"] != "open":
            raise ValueError("This session has already ended.")
        if not self.store.messages(session_id):
            self.store.delete_session(session_id)
            return
        self._remember_naive(session)
        self._start_filing(session_id)

    def retry_filing(self, session_id: str) -> None:
        if self.store.session(session_id)["status"] != "failed":
            raise ValueError("Only a session that failed to file can be filed again.")
        self._start_filing(session_id)

    def _start_filing(self, session_id: str) -> None:
        self.store.set_status(session_id, "filing")
        self._track(self._filings, self._filing_pool.submit(self._file, session_id))

    def _file(self, session_id: str) -> None:
        try:
            session = self.store.session(session_id)
            facts = self.memcache.remember(
                session["student_id"], self._transcript(session, "memcache"))
        except MemoryUnavailable as exc:
            self.store.set_status(session_id, "failed", error=str(exc))
        except Exception:
            logger.exception("filing %s failed", session_id)
            self.store.set_status(
                session_id, "failed", error="Filing stopped unexpectedly. See the server log.")
        else:
            self.store.set_status(session_id, "filed", facts=facts)

    def _remember_naive(self, session: dict) -> None:
        for memory in self.naive.values():
            memory.remember(session["student_id"], self._transcript(session, "naive"))

    def _transcript(self, session: dict, side: str) -> Session:
        started = datetime.fromisoformat(session["started_at"])
        return Session(
            id=session["id"],
            title=f"Session {session['number']}, {started.day} {started:%B %Y}",
            messages=self._history(session["id"], side),
            occurred_at=started,
        )

    def _history(self, session_id: str, side: str) -> list[dict]:
        """One side's conversation as plain text, without failed replies."""
        roles = {"student": "user", side: "assistant"}
        return [
            {"role": roles[m["role"]], "content": m["text"]}
            for m in self.store.messages(session_id)
            if m["role"] in roles and not m["error"]
        ]

    @staticmethod
    def _track(group: set[Future], future: Future) -> None:
        group.add(future)
        future.add_done_callback(group.discard)

    # --------------------------------------------------------------- chat

    def chat(self, session_id: str, text: str, *, rival: str) -> Iterator[dict]:
        """Ask both agents. Returns their events as they arrive.

        The replies are finished and stored even if nobody reads the events.
        """
        text = text.strip()
        session = self.store.session(session_id)
        if session["status"] != "open":
            raise ValueError("This session has ended. Start a new one to keep talking.")
        if not 0 < len(text) <= MAX_MESSAGE:
            raise ValueError(f"Write a message of up to {MAX_MESSAGE:,} characters.")
        if rival not in self.naive:
            raise ValueError(f"There is no agent called {rival!r}.")
        if self.model.paid and self.spent >= self.max_usd:
            raise ValueError(
                f"This run has reached its ${self.max_usd:.2f} limit. Restart the tutor "
                "with a higher --max-usd to continue.")
        with self._lock:
            if session_id in self._replying:
                raise Busy("Wait for both replies before you send the next message.")
            self._replying.add(session_id)

        events: queue.SimpleQueue = queue.SimpleQueue()
        try:
            histories = {side: self._history(session_id, side) for side in SIDES}
            self.store.add_message(session_id, "student", text)
        except Exception:
            self._replying.discard(session_id)
            raise
        waiting = set(SIDES)

        def answer(side: str) -> None:
            memory = self.memcache if side == "memcache" else self.naive[rival]
            try:
                self._answer(side, memory, session, histories[side], text, events)
            finally:
                with self._lock:
                    waiting.discard(side)
                    last = not waiting
                    if last:
                        self._replying.discard(session_id)
                if last:
                    events.put(None)

        for side in SIDES:
            self._track(self._replies, self._reply_pool.submit(answer, side))
        return iter(events.get, None)

    def _answer(self, side: str, memory: Memory, session: dict, history: list[dict],
                text: str, events: queue.SimpleQueue) -> None:
        agent = Agent(memory, self.model,
                      system=prompts.system_prompt(datetime.now().date()))
        details: dict[str, Any] = {"memory": memory.name}
        try:
            for event in agent.stream(user_id=session["student_id"], session_id=session["id"],
                                      question=text, history=history):
                if event["type"] == "text":
                    events.put({"side": side, "type": "text", "text": event["text"]})
                elif event["type"] == "recalled":
                    recalled = event["recalled"]
                    details |= {
                        "recalled": recalled.text,
                        "recalled_tokens": recalled.tokens,
                        "recall_seconds": round(event["seconds"], 2),
                        "warnings": recalled.warnings,
                    }
                    events.put({"side": side, "type": "recalled", **details})
                elif event["type"] == "done":
                    result = event["answer"]
            with self._lock:
                self.spent += result.usage.cost_usd
            details |= {
                "input_tokens": result.usage.input_tokens,
                "output_tokens": result.usage.output_tokens,
                "cost_usd": result.usage.cost_usd,
                "seconds": round(result.seconds, 1),
                "truncated": result.truncated,
            }
            self.store.add_message(session["id"], side, result.text, details)
            events.put({"side": side, "type": "done", "text": result.text, **details})
        except Exception as exc:
            if isinstance(exc, ModelError | MemoryUnavailable):
                message = str(exc)
            else:
                logger.exception("%s reply failed", side)
                message = "This reply stopped unexpectedly. See the server log."
            self.store.add_message(session["id"], side, "", details, error=message)
            events.put({"side": side, "type": "error", "message": message})
