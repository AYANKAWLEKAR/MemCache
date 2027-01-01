"""The model layer: one interface over Claude and a local Ollama model.

The Claude tests run the real SDK against a fake HTTP transport, so they check
the request that would be sent and the parsing of a real event stream.
"""

from __future__ import annotations

import json

import anthropic
import httpx
import httpx2
import pytest
from pydantic import BaseModel, Field

from agents import llm
from agents.llm import (
    ClaudeModel,
    ModelError,
    OllamaModel,
    Tool,
    Usage,
    cost_usd,
)


class LookupArgs(BaseModel):
    city: str = Field(description="City name")


LOOKUP = Tool(
    name="lookup",
    description="Look up a city.",
    params=LookupArgs,
    run=lambda args: f"found {args.city}",
)


def _sse(events: list[dict]) -> bytes:
    return "".join(
        f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events
    ).encode()


def _stream(
    blocks: list[dict],
    stop_reason: str = "end_turn",
    model: str = "claude-opus-5-6",
    usage: dict | None = None,
) -> bytes:
    """A Messages API event stream carrying the given content blocks."""
    usage = usage or {"input_tokens": 100, "output_tokens": 20}
    events: list[dict] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1", "type": "message", "role": "assistant", "model": model,
                "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {**usage, "output_tokens": 1},
            },
        }
    ]
    for i, block in enumerate(blocks):
        if block["type"] == "text":
            events.append({"type": "content_block_start", "index": i,
                           "content_block": {"type": "text", "text": ""}})
            for piece in block["pieces"]:
                events.append({"type": "content_block_delta", "index": i,
                               "delta": {"type": "text_delta", "text": piece}})
        elif block["type"] == "thinking":
            events.append({"type": "content_block_start", "index": i,
                           "content_block": {"type": "thinking", "thinking": "",
                                             "signature": ""}})
            events.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "signature_delta", "signature": "sig-1"}})
        else:
            events.append({"type": "content_block_start", "index": i,
                           "content_block": {"type": "tool_use", "id": block["id"],
                                             "name": block["name"], "input": {}}})
            events.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "input_json_delta",
                                     "partial_json": block["json"]}})
        events.append({"type": "content_block_stop", "index": i})
    events.append({"type": "message_delta",
                   "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                   "usage": usage})
    events.append({"type": "message_stop"})
    return _sse(events)


def _claude(*bodies: bytes | tuple[int, dict]) -> tuple[ClaudeModel, list[dict]]:
    """A ClaudeModel whose API returns `bodies` in order, and its requests."""
    sent: list[dict] = []
    queue = list(bodies)

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append({**json.loads(request.content),
                     "_betas": request.headers.get("anthropic-beta", "")})
        body = queue.pop(0)
        if isinstance(body, tuple):
            return httpx2.Response(body[0], json=body[1])
        return httpx2.Response(200, content=body,
                               headers={"content-type": "text/event-stream"})

    client = anthropic.Anthropic(
        api_key="test-key", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return ClaudeModel(client=client), sent


ASK = [{"role": "user", "content": "hello"}]


class TestClaude:
    def test_streams_text_and_returns_the_whole_reply(self):
        model, _ = _claude(_stream([{"type": "text", "pieces": ["Hel", "lo."]}]))
        seen: list[str] = []
        reply = model.reply(system="s", messages=ASK, on_text=seen.append)
        assert seen == ["Hel", "lo."]
        assert reply.text == "Hello."
        assert reply.tool_calls == []
        assert not reply.truncated

    def test_request_uses_the_default_model_effort_and_refusal_fallback(self):
        model, sent = _claude(_stream([{"type": "text", "pieces": ["ok"]}]))
        model.reply(system="Be brief.", messages=ASK)
        body = sent[0]
        assert body["model"] == "claude-opus-5-6"
        assert body["output_config"] == {"effort": "medium"}
        assert body["fallbacks"] == "default"
        assert "server-side-fallback-2026-07-01" in body["_betas"]
        assert "Be brief." in json.dumps(body["system"])
        # Current models answer these with a 400.
        assert not {"temperature", "top_p", "top_k", "tool_choice"} & body.keys()

    def test_tool_call_is_validated_and_parsed(self):
        model, sent = _claude(_stream(
            [{"type": "tool_use", "id": "t1", "name": "lookup",
              "json": '{"city": "Boston"}'}], stop_reason="tool_use"))
        reply = model.reply(system="s", messages=ASK, tools=[LOOKUP])
        assert [(c.id, c.name, c.arguments) for c in reply.tool_calls] == [
            ("t1", "lookup", {"city": "Boston"})]
        tool = sent[0]["tools"][0]
        assert tool["eager_input_streaming"] is True
        assert tool["input_schema"]["required"] == ["city"]

    def test_tool_loop_echoes_thinking_unchanged(self):
        model, sent = _claude(
            _stream([{"type": "thinking"},
                     {"type": "tool_use", "id": "t1", "name": "lookup",
                      "json": '{"city": "Boston"}'}], stop_reason="tool_use"),
            _stream([{"type": "text", "pieces": ["done"]}]),
        )
        first = model.reply(system="s", messages=ASK, tools=[LOOKUP])
        follow_up = [*ASK, first.message,
                     *model.tool_messages([(first.tool_calls[0], "found Boston", False)])]
        model.reply(system="s", messages=follow_up, tools=[LOOKUP])
        assistant, result = sent[1]["messages"][1:]
        assert assistant["content"][0]["type"] == "thinking"
        assert assistant["content"][0]["signature"] == "sig-1"
        assert result["content"][0]["tool_use_id"] == "t1"
        assert result["content"][0]["content"] == "found Boston"

    def test_all_results_of_one_turn_go_back_in_one_message(self):
        model, _ = _claude()
        from agents.llm import ToolCall

        calls = [ToolCall("a", "lookup", {}), ToolCall("b", "lookup", {})]
        messages = model.tool_messages([(calls[0], "x", False), (calls[1], "bad", True)])
        assert len(messages) == 1
        assert [b["tool_use_id"] for b in messages[0]["content"]] == ["a", "b"]
        assert messages[0]["content"][1]["is_error"] is True

    def test_refusal_is_an_error_not_an_empty_answer(self):
        model, _ = _claude(_stream([], stop_reason="refusal"))
        with pytest.raises(ModelError, match="declined"):
            model.reply(system="s", messages=ASK)

    def test_answer_cut_off_by_the_limit_is_marked(self):
        model, _ = _claude(_stream([{"type": "text", "pieces": ["half"]}],
                                   stop_reason="max_tokens"))
        assert model.reply(system="s", messages=ASK).truncated

    def test_tool_call_cut_off_by_the_limit_never_runs(self):
        model, _ = _claude(_stream(
            [{"type": "tool_use", "id": "t", "name": "lookup", "json": '{"city": "Bos'}],
            stop_reason="max_tokens"))
        with pytest.raises(ModelError, match="cut off"):
            model.reply(system="s", messages=ASK, tools=[LOOKUP])

    @pytest.mark.parametrize(
        ("status", "kind", "expected"),
        [
            (401, "authentication_error", "API key"),
            (429, "rate_limit_error", "rate limit"),
            (529, "overloaded_error", "529"),
        ],
    )
    def test_api_errors_become_readable(self, status, kind, expected):
        model, _ = _claude((status, {"type": "error",
                                     "error": {"type": kind, "message": "nope"}}))
        with pytest.raises(ModelError, match=expected):
            model.reply(system="s", messages=ASK)

    def test_usage_includes_cached_tokens_and_cost(self):
        model, _ = _claude(_stream(
            [{"type": "text", "pieces": ["ok"]}],
            usage={"input_tokens": 1_000, "output_tokens": 500,
                   "cache_creation_input_tokens": 2_000,
                   "cache_read_input_tokens": 10_000}))
        usage = model.reply(system="s", messages=ASK).usage
        assert usage.input_tokens == 13_000
        assert usage.output_tokens == 500
        # 1,000 at $4, 2,000 at $5, 10,000 at $0.20, 500 at $20 per million.
        assert usage.cost_usd == pytest.approx(0.004 + 0.010 + 0.002 + 0.010)

    def test_unpriced_model_is_refused_up_front(self):
        # A spending limit cannot be kept for a model with no known price.
        with pytest.raises(ValueError, match="price"):
            ClaudeModel(model="claude-unknown", client=object())


class TestCredentials:
    """The key may be in the shell or in the project's `.env`."""

    @pytest.fixture(autouse=True)
    def no_real_credentials(self, monkeypatch, tmp_path):
        for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        monkeypatch.setattr(llm, "ENV_FILE", tmp_path / ".env")
        return tmp_path / ".env"

    def test_none_means_the_local_model(self):
        assert not llm.claude_credentials_present()
        assert isinstance(llm.default_model(), llm.OllamaModel)

    def test_key_in_the_env_file_is_used(self, no_real_credentials):
        no_real_credentials.write_text("ANTHROPIC_API_KEY=from-file\n")
        assert llm.claude_credentials_present()
        model = llm.default_model()
        assert isinstance(model, llm.ClaudeModel)
        assert model.client.api_key == "from-file"

    def test_the_shell_wins_over_the_file(self, no_real_credentials, monkeypatch):
        no_real_credentials.write_text("ANTHROPIC_API_KEY=from-file\n")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "from-shell")
        assert llm.ClaudeModel().client.api_key == "from-shell"

    def test_a_blank_key_counts_as_none(self, no_real_credentials):
        no_real_credentials.write_text("ANTHROPIC_API_KEY=\n")
        assert not llm.claude_credentials_present()


class TestCost:
    def test_haiku_costs_more_past_one_hundred_thousand_tokens(self):
        short = cost_usd("claude-haiku-5-5", fresh=100_000, output=0)
        long = cost_usd("claude-haiku-5-5", fresh=200_000, output=0)
        assert short == pytest.approx(0.01)
        assert long == pytest.approx(0.10)

    def test_unknown_served_model_is_priced_at_the_highest_rate(self):
        assert cost_usd("claude-surprise", fresh=1_000_000, output=0) >= 8.0


class TestUsage:
    def test_adds_up_over_a_tool_loop(self):
        total = Usage(10, 2, 0.5) + Usage(1, 1, 0.25)
        assert total == Usage(11, 3, 0.75)


def _ollama(*replies: list[dict] | int) -> tuple[OllamaModel, list[dict]]:
    sent: list[dict] = []
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        reply = queue.pop(0)
        if isinstance(reply, int):
            return httpx.Response(reply, text="model not found")
        return httpx.Response(200, content="\n".join(json.dumps(r) for r in reply))

    client = httpx.Client(transport=httpx.MockTransport(handler),
                          base_url="http://ollama.test")
    return OllamaModel(model="qwen3:14b", client=client), sent


class TestOllama:
    def test_streams_text_and_costs_nothing(self):
        model, sent = _ollama([
            {"message": {"content": "Hel"}, "done": False},
            {"message": {"content": "lo."}, "done": False},
            {"message": {"content": ""}, "done": True, "done_reason": "stop",
             "prompt_eval_count": 40, "eval_count": 5},
        ])
        seen: list[str] = []
        reply = model.reply(system="sys", messages=ASK, on_text=seen.append)
        assert seen == ["Hel", "lo."]
        assert reply.text == "Hello."
        assert reply.usage == Usage(40, 5, 0.0)
        assert sent[0]["messages"][0] == {"role": "system", "content": "sys"}
        assert sent[0]["think"] is False

    def test_tool_call_round_trip(self):
        model, sent = _ollama(
            [{"message": {"content": "", "tool_calls": [
                {"function": {"name": "lookup", "arguments": {"city": "Boston"}}}]},
              "done": True, "done_reason": "stop"}],
            [{"message": {"content": "done"}, "done": True, "done_reason": "stop"}],
        )
        first = model.reply(system="s", messages=ASK, tools=[LOOKUP])
        call = first.tool_calls[0]
        assert (call.name, call.arguments) == ("lookup", {"city": "Boston"})
        model.reply(system="s", tools=[LOOKUP], messages=[
            *ASK, first.message, *model.tool_messages([(call, "found Boston", False)])])
        assert sent[1]["messages"][2]["tool_calls"][0]["function"]["name"] == "lookup"
        assert sent[1]["messages"][3] == {
            "role": "tool", "tool_name": "lookup", "content": "found Boston"}

    def test_prompt_longer_than_the_window_is_refused(self):
        # Ollama drops the start of an over-long prompt without saying so, which
        # would silently turn the full-history agent into a short-memory agent.
        model, sent = _ollama([])
        model.num_ctx = 500
        with pytest.raises(ModelError, match="context window"):
            model.reply(system="s", messages=[{"role": "user", "content": "word " * 2_000}])
        assert sent == []

    def test_missing_model_is_readable(self):
        model, _ = _ollama(404)
        with pytest.raises(ModelError, match="ollama pull qwen3:14b"):
            model.reply(system="s", messages=ASK)

    def test_server_down_is_readable(self):
        def refuse(request):
            raise httpx.ConnectError("refused")

        client = httpx.Client(transport=httpx.MockTransport(refuse),
                              base_url="http://ollama.test")
        with pytest.raises(ModelError, match="Ollama is not running"):
            OllamaModel(client=client).reply(system="s", messages=ASK)
