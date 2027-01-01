"""The agent: a LangGraph graph with an interchangeable memory.

    START --> recall --> think --> END
                         ^   |
                         |   v
                          act        runs the tools the model asked for

Every agent uses this graph, the same model and the same prompts. The memory
passed in is the only difference between them.

Recalled notes go in the newest user message and are not kept afterwards. The
caller stores plain text turns and passes them back as `history`.
"""

from __future__ import annotations

import logging
import operator
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from agents.llm import ChatModel, Reply, Tool, ToolCall, Usage
from agents.memory import Memory, Recalled

logger = logging.getLogger(__name__)

LAST_STEP_NOTE = "\n\nNo more tool calls are available. Write your final answer now."


class State(TypedDict, total=False):
    user_id: str
    session_id: str
    question: str
    history: list[dict]
    recalled: Recalled
    recall_seconds: float
    messages: Annotated[list[dict], operator.add]
    usage: Annotated[Usage, operator.add]
    steps: Annotated[int, operator.add]
    tool_calls: Annotated[int, operator.add]
    reply: Reply


@dataclass(frozen=True)
class Answer:
    text: str
    recalled: Recalled
    recall_seconds: float
    seconds: float
    usage: Usage
    steps: int
    tool_calls: int
    #: The answer was cut off, by the token limit or by the step limit.
    truncated: bool


def with_notes(notes: str, question: str) -> str:
    if not notes.strip():
        return question
    return f"<notes_from_earlier_sessions>\n{notes}\n</notes_from_earlier_sessions>\n\n{question}"


class Agent:
    def __init__(
        self,
        memory: Memory,
        model: ChatModel,
        *,
        system: str,
        tools: Sequence[Tool] = (),
        max_steps: int = 30,
    ) -> None:
        self.memory = memory
        self.model = model
        self.system = system
        self.tools = {t.name: t for t in tools}
        self.max_steps = max_steps
        graph = StateGraph(State)
        graph.add_node("recall", self._recall)
        graph.add_node("think", self._think)
        graph.add_node("act", self._act)
        graph.add_edge(START, "recall")
        graph.add_edge("recall", "think")
        graph.add_conditional_edges("think", self._next, ["act", END])
        graph.add_edge("act", "think")
        self.graph = graph.compile()

    # ------------------------------------------------------------- nodes

    def _recall(self, state: State) -> dict:
        started = time.perf_counter()
        recalled = self.memory.recall(
            state["user_id"], state["session_id"], state["question"]
        )
        seconds = time.perf_counter() - started
        get_stream_writer()({"type": "recalled", "recalled": recalled, "seconds": seconds})
        newest = {"role": "user", "content": with_notes(recalled.text, state["question"])}
        return {
            "recalled": recalled,
            "recall_seconds": seconds,
            "messages": [*state["history"], newest],
        }

    def _think(self, state: State) -> dict:
        write = get_stream_writer()
        reply = self.model.reply(
            system=self.system,
            messages=state["messages"],
            tools=list(self.tools.values()),
            on_text=lambda text: write({"type": "text", "text": text}),
        )
        return {
            "reply": reply, "messages": [reply.message], "usage": reply.usage, "steps": 1,
        }

    def _next(self, state: State) -> str:
        wants_tools = bool(state["reply"].tool_calls)
        return "act" if wants_tools and state["steps"] < self.max_steps else END

    def _act(self, state: State) -> dict:
        write = get_stream_writer()
        results = []
        for call in state["reply"].tool_calls:
            write({"type": "tool", "name": call.name, "arguments": call.arguments})
            text, failed = self._run_tool(call)
            results.append((call, text, failed))
        if state["steps"] == self.max_steps - 1:
            call, text, failed = results[-1]
            results[-1] = (call, text + LAST_STEP_NOTE, failed)
        return {
            "messages": self.model.tool_messages(results), "tool_calls": len(results),
        }

    def _run_tool(self, call: ToolCall) -> tuple[str, bool]:
        tool = self.tools.get(call.name)
        if tool is None:
            return f"There is no tool named {call.name!r}.", True
        try:
            return tool.call(call.arguments)
        except Exception as exc:  # a broken tool is the model's problem to work around
            logger.exception("tool %s failed", call.name)
            return f"{call.name} failed: {exc}", True

    # --------------------------------------------------------------- use

    def stream(
        self,
        *,
        user_id: str,
        session_id: str,
        question: str,
        history: Sequence[dict] = (),
    ) -> Iterator[dict[str, Any]]:
        """Yield `recalled`, `text` and `tool` events, then `done` with the Answer."""
        started = time.perf_counter()
        state: State = {
            "user_id": user_id,
            "session_id": session_id,
            "question": question,
            "history": list(history),
            "messages": [],
            "usage": Usage(),
            "steps": 0,
            "tool_calls": 0,
        }
        final: dict[str, Any] = {}
        for chunk in self.graph.stream(
            state,
            config={"recursion_limit": 2 * self.max_steps + 5},
            stream_mode=["custom", "values"],
            version="v2",
        ):
            if chunk["type"] == "custom":
                yield chunk["data"]
            else:
                final = chunk["data"]
        reply: Reply = final["reply"]
        yield {
            "type": "done",
            "answer": Answer(
                text=reply.text,
                recalled=final["recalled"],
                recall_seconds=final["recall_seconds"],
                seconds=time.perf_counter() - started,
                usage=final["usage"],
                steps=final["steps"],
                tool_calls=final["tool_calls"],
                truncated=reply.truncated or bool(reply.tool_calls),
            ),
        }

    def run(self, **kwargs: Any) -> Answer:
        """Run to the end and return the answer."""
        *_, last = self.stream(**kwargs)
        return last["answer"]
