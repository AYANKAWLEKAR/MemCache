"""The LangGraph agent: recall, then think and use tools until there is an answer."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from agents.graph import Agent
from agents.llm import ModelError, Reply, Tool, ToolCall, Usage
from agents.memory import FullHistory, MemoryUnavailable, NoMemory, Recalled, Session


class ScriptedModel:
    """Plays back replies and records what it was asked."""

    name, paid = "scripted", False

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.asked: list[dict] = []

    def reply(self, *, system, messages, tools=(), on_text=None):
        self.asked.append({"system": system, "messages": list(messages),
                           "tools": [t.name for t in tools]})
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        for word in reply.text.split(" "):
            if on_text:
                on_text(word)
        return reply

    def tool_messages(self, results):
        return [{"role": "tool", "content": text, "failed": failed}
                for _call, text, failed in results]


def says(text: str, **kwargs) -> Reply:
    return Reply(text, {"role": "assistant", "content": text}, usage=Usage(10, 2, 0.5), **kwargs)


def calls(name: str, **arguments) -> Reply:
    return says("", tool_calls=[ToolCall("t1", name, arguments)])


class AddArgs(BaseModel):
    a: int
    b: int


ADD = Tool("add", "Add two numbers.", AddArgs, lambda x: str(x.a + x.b))


def run(agent: Agent, question="hi", **kwargs):
    return agent.run(user_id="u", session_id="s2", question=question, **kwargs)


class TestConversation:
    def test_answers_without_tools(self):
        answer = run(Agent(NoMemory(), ScriptedModel(says("hello there")), system="sys"))
        assert answer.text == "hello there"
        assert answer.usage == Usage(10, 2, 0.5)
        assert (answer.steps, answer.tool_calls) == (1, 0)

    def test_history_comes_before_the_question(self):
        model = ScriptedModel(says("ok"))
        history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        run(Agent(NoMemory(), model, system="sys"), "c", history=history)
        assert [m["content"] for m in model.asked[0]["messages"]] == ["a", "b", "c"]
        assert model.asked[0]["system"] == "sys"

    def test_recalled_notes_are_in_the_newest_message_only(self):
        memory = FullHistory()
        memory.remember("u", Session("s1", "Session 1",
                                     [{"role": "user", "content": "I play chess"}]))
        model = ScriptedModel(says("ok"))
        history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        answer = run(Agent(memory, model, system="sys"), "what do I play?", history=history)
        first, _, newest = model.asked[0]["messages"]
        assert "chess" in newest["content"] and "what do I play?" in newest["content"]
        assert "chess" not in first["content"] + model.asked[0]["system"]
        assert "chess" in answer.recalled.text

    def test_the_prompt_is_identical_for_two_agents_that_recall_nothing(self):
        one, two = ScriptedModel(says("ok")), ScriptedModel(says("ok"))
        run(Agent(NoMemory(), one, system="sys", tools=[ADD]))
        run(Agent(FullHistory(), two, system="sys", tools=[ADD]))
        assert one.asked == two.asked


class TestTools:
    def test_loop_runs_the_tool_and_adds_up_usage(self):
        model = ScriptedModel(calls("add", a=2, b=3), says("five"))
        answer = run(Agent(NoMemory(), model, system="s", tools=[ADD]))
        assert answer.text == "five"
        assert (answer.steps, answer.tool_calls) == (2, 1)
        assert answer.usage == Usage(20, 4, 1.0)
        assert model.asked[1]["messages"][-1] == {
            "role": "tool", "content": "5", "failed": False}
        # Earlier messages are resent exactly as they were.
        assert model.asked[1]["messages"][: 1] == model.asked[0]["messages"]

    @pytest.mark.parametrize(("reply", "expected"), [
        (calls("nope"), "no tool"),
        (calls("add", a="x"), "Invalid arguments"),
    ])
    def test_a_bad_call_is_explained_to_the_model(self, reply, expected):
        model = ScriptedModel(reply, says("sorry"))
        run(Agent(NoMemory(), model, system="s", tools=[ADD]))
        result = model.asked[1]["messages"][-1]
        assert result["failed"] and expected in result["content"]

    def test_a_crashing_tool_does_not_end_the_run(self):
        def crash(_args):
            raise RuntimeError("disk on fire")

        model = ScriptedModel(calls("add", a=1, b=1), says("done"))
        agent = Agent(NoMemory(), model, system="s", tools=[Tool("add", "", AddArgs, crash)])
        assert run(agent).text == "done"
        assert "disk on fire" in model.asked[1]["messages"][-1]["content"]

    def test_step_limit_asks_for_an_answer_then_stops(self):
        model = ScriptedModel(calls("add", a=1, b=1))
        answer = run(Agent(NoMemory(), model, system="s", tools=[ADD], max_steps=4))
        assert answer.steps == 4
        assert answer.truncated
        assert "final answer" in model.asked[3]["messages"][-1]["content"]
        # The tools stay in the request: removing them would invalidate history.
        assert model.asked[3]["tools"] == ["add"]

    def test_a_long_loop_is_not_cut_by_langgraphs_own_limit(self):
        model = ScriptedModel(*[calls("add", a=1, b=1)] * 29, says("done"))
        agent = Agent(NoMemory(), model, system="s", tools=[ADD], max_steps=30)
        assert run(agent).text == "done"


class TestEvents:
    def test_order_is_recall_then_text_then_done(self):
        agent = Agent(NoMemory(), ScriptedModel(says("one two")), system="s")
        events = list(agent.stream(user_id="u", session_id="s", question="q"))
        assert [e["type"] for e in events] == ["recalled", "text", "text", "done"]
        assert events[-1]["answer"].text == "one two"

    def test_tool_use_is_reported(self):
        model = ScriptedModel(calls("add", a=1, b=2), says("3"))
        agent = Agent(NoMemory(), model, system="s", tools=[ADD])
        tool = next(e for e in agent.stream(user_id="u", session_id="s", question="q")
                    if e["type"] == "tool")
        assert (tool["name"], tool["arguments"]) == ("add", {"a": 1, "b": 2})


class TestFailures:
    def test_model_error_reaches_the_caller(self):
        with pytest.raises(ModelError, match="declined"):
            run(Agent(NoMemory(), ScriptedModel(ModelError("declined")), system="s"))

    def test_memory_outage_is_not_treated_as_an_empty_memory(self):
        class Down(NoMemory):
            def recall(self, *args) -> Recalled:
                raise MemoryUnavailable("MemCache is down")

        model = ScriptedModel(says("made up"))
        with pytest.raises(MemoryUnavailable):
            run(Agent(Down(), model, system="s"))
        assert model.asked == []
