"""One chat interface over Claude and a local Ollama model.

The agents, the benchmark and the tutor only ever see `ChatModel`. Each model
keeps its own message format for the turns it produced: `Reply.message` and
`tool_messages` go back to the same model unchanged. That matters for Claude,
which rejects a request whose earlier thinking blocks or messages were edited.

Between turns, callers keep plain text only. A history with every thinking
block removed is valid; a history with some of them edited is not.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ValidationError

DEFAULT_CLAUDE_MODEL = "claude-opus-5-6"
DEFAULT_EFFORT = "medium"
DEFAULT_OLLAMA_MODEL = "qwen3:14b"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

#: Attempts when the streamed tool input is not valid JSON.
MALFORMED_ATTEMPTS = 3


class ModelError(RuntimeError):
    """The model gave no usable answer. The message is fit to show a user."""


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cache_write: float
    cache_read: float


#: First-party API prices, checked December 2026.
PRICES = {
    "claude-opus-5-6": Price(4, 20, 5, 0.20),
    "claude-opus-5-5": Price(4, 20, 5, 0.20),
    "claude-opus-5": Price(5, 25, 6.25, 0.50),
    "claude-opus-4-8": Price(5, 25, 6.25, 0.50),
    "claude-sonnet-5-6": Price(2, 10, 2.5, 0.10),
    "claude-sonnet-5-5": Price(2, 10, 2.5, 0.10),
    "claude-sonnet-5": Price(2, 10, 2.5, 0.20),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.125, 0.01),
}
#: A model outside the table is charged at this rate, so that a spending limit
#: errs towards stopping early.
HIGHEST_PRICE = Price(10, 50, 12.5, 1)
HAIKU_LONG_PROMPT_TOKENS = 100_000


def cost_usd(
    model: str, *, fresh: int, output: int, cache_write: int = 0, cache_read: int = 0
) -> float:
    price = PRICES.get(model, HIGHEST_PRICE)
    cost = (
        fresh * price.input
        + output * price.output
        + cache_write * price.cache_write
        + cache_read * price.cache_read
    ) / 1_000_000
    prompt = fresh + cache_write + cache_read
    if model == "claude-haiku-5-5" and prompt > HAIKU_LONG_PROMPT_TOKENS:
        cost *= 5
    return cost


@dataclass(frozen=True)
class Usage:
    #: Every prompt token, cached or not.
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cost_usd + other.cost_usd,
        )


@dataclass(frozen=True)
class Tool:
    """A function the model may call. `params` validates what it sends."""

    name: str
    description: str
    params: type[BaseModel]
    run: Callable[[Any], str]

    def schema(self) -> dict:
        return self.params.model_json_schema()

    def call(self, arguments: dict) -> tuple[str, bool]:
        """Run the tool. Returns (text for the model, whether it failed)."""
        try:
            return self.run(self.params.model_validate(arguments)), False
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}"
                for e in exc.errors()
            )
            return f"Invalid arguments. {problems}", True


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict


#: (call, result text, failed)
ToolResult = tuple[ToolCall, str, bool]


@dataclass(frozen=True)
class Reply:
    text: str
    message: dict
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = Usage()
    truncated: bool = False


class ChatModel(Protocol):
    name: str
    #: Whether a call costs money.
    paid: bool

    def reply(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: Sequence[Tool] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> Reply: ...

    def tool_messages(self, results: Sequence[ToolResult]) -> list[dict]: ...


# ----------------------------------------------------------------- Claude


class ClaudeModel:
    paid = True

    def __init__(
        self,
        model: str = DEFAULT_CLAUDE_MODEL,
        *,
        effort: str = DEFAULT_EFFORT,
        max_tokens: int = 32_000,
        client: Any = None,
    ) -> None:
        if model not in PRICES:
            raise ValueError(
                f"no price is recorded for {model!r}, so its cost cannot be limited; "
                f"known models: {', '.join(sorted(PRICES))}"
            )
        self.name = model
        self.effort = effort
        self.max_tokens = max_tokens
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = _anthropic_client(max_retries=4)
        return self._client

    def reply(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: Sequence[Tool] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        request: dict[str, Any] = {
            "model": self.name,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
            "output_config": {"effort": self.effort},
            # A declined request is retried on another model by the API.
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
        if tools:
            request["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.schema(),
                    "eager_input_streaming": True,
                }
                for t in tools
            ]
            # Each step of a tool loop resends the whole prompt. A single call
            # would pay to write a cache that nothing reads.
            request["cache_control"] = {"type": "ephemeral"}
        message = self._stream(request, on_text)
        return self._parse(message)

    def _stream(self, request: dict, on_text: Callable[[str], None] | None) -> Any:
        import anthropic

        for _ in range(MALFORMED_ATTEMPTS):
            try:
                with self.client.beta.messages.stream(**request) as stream:
                    for text in stream.text_stream:
                        if on_text:
                            on_text(text)
                    return stream.get_final_message()
            except anthropic.AuthenticationError as exc:
                raise ModelError(
                    "Claude rejected the API key. Check ANTHROPIC_API_KEY."
                ) from exc
            except anthropic.RateLimitError as exc:
                raise ModelError(
                    "Claude's rate limit was reached. Wait a minute and try again."
                ) from exc
            except anthropic.APIStatusError as exc:
                raise ModelError(
                    f"Claude returned an error ({exc.status_code}): {exc.message}"
                ) from exc
            except anthropic.APIConnectionError as exc:
                raise ModelError("Could not reach the Claude API.") from exc
            except anthropic.AnthropicError as exc:
                raise ModelError(f"The Claude request failed: {exc}") from exc
            except ValueError:
                # The SDK could not parse a tool's input. Ask again.
                continue
        raise ModelError("Claude sent malformed tool input several times in a row.")

    def _parse(self, message: Any) -> Reply:
        blocks = message.content
        calls = [
            ToolCall(b.id, b.name, dict(b.input or {}))
            for b in blocks
            if b.type == "tool_use"
        ]
        reason = message.stop_reason
        if reason == "refusal":
            raise ModelError("Claude declined to answer this request.")
        if reason == "max_tokens" and calls:
            raise ModelError("Claude's tool call was cut off by the token limit.")
        if reason not in {"end_turn", "stop_sequence", "tool_use", "max_tokens"}:
            raise ModelError(f"Claude stopped early ({reason}).")
        return Reply(
            text="".join(b.text for b in blocks if b.type == "text"),
            message={"role": "assistant", "content": blocks},
            tool_calls=calls,
            usage=self._usage(message),
            truncated=reason == "max_tokens",
        )

    def _usage(self, message: Any) -> Usage:
        """Tokens and cost, counting a declined attempt and its fallback."""
        entries = [
            e for e in (message.usage.iterations or []) if hasattr(e, "input_tokens")
        ] or [message.usage]
        total = Usage()
        for entry in entries:
            write = entry.cache_creation_input_tokens or 0
            read = entry.cache_read_input_tokens or 0
            total += Usage(
                entry.input_tokens + write + read,
                entry.output_tokens,
                cost_usd(
                    getattr(entry, "model", None) or message.model,
                    fresh=entry.input_tokens,
                    output=entry.output_tokens,
                    cache_write=write,
                    cache_read=read,
                ),
            )
        return total

    def tool_messages(self, results: Sequence[ToolResult]) -> list[dict]:
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": text,
                        "is_error": failed,
                    }
                    for call, text, failed in results
                ],
            }
        ]


def _anthropic_client(**options: Any) -> Any:
    """A client using the key in the shell, in `.env`, or a CLI sign-in."""
    import anthropic
    from dotenv import dotenv_values

    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        key = (dotenv_values(ENV_FILE).get("ANTHROPIC_API_KEY") or "").strip()
        if key:
            options["api_key"] = key
    return anthropic.Anthropic(**options)


def claude_credentials_present() -> bool:
    """Whether a key or a sign-in would be found. Sends no request."""
    import anthropic

    try:
        client = _anthropic_client()
    except anthropic.AnthropicError:
        return False
    return bool(client.api_key or client.auth_token or client.credentials)


# ----------------------------------------------------------------- Ollama


class OllamaModel:
    """A local model, for running everything without a key."""

    paid = False

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        *,
        num_ctx: int = 16_384,
        max_tokens: int = 2_048,
        timeout: float = 300,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = model
        self.num_ctx = num_ctx
        self.max_tokens = max_tokens
        self._client = client or httpx.Client(
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            timeout=timeout,
        )

    def reply(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: Sequence[Tool] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        specs = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.schema(),
                },
            }
            for t in tools
        ]
        prompt = [{"role": "system", "content": system}, *messages]
        self._check_window(prompt, specs)
        request = {
            "model": self.name,
            "messages": prompt,
            "stream": True,
            "think": False,
            "options": {"num_ctx": self.num_ctx, "num_predict": self.max_tokens},
        }
        if specs:
            request["tools"] = specs

        text, raw_calls, final = "", [], {}
        try:
            with self._client.stream("POST", "/api/chat", json=request) as resp:
                if resp.status_code == 404:
                    raise ModelError(
                        f"Ollama does not have {self.name}. Run: ollama pull {self.name}"
                    )
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    final = json.loads(line)
                    if final.get("error"):
                        raise ModelError(f"Ollama failed: {final['error']}")
                    message = final.get("message", {})
                    if piece := message.get("content"):
                        text += piece
                        if on_text:
                            on_text(piece)
                    raw_calls += message.get("tool_calls") or []
        except httpx.ConnectError as exc:
            raise ModelError("Ollama is not running. Start it with: ollama serve") from exc
        except httpx.HTTPError as exc:
            raise ModelError(f"The Ollama request failed: {type(exc).__name__}") from exc

        return Reply(
            text=text.strip(),
            message={
                "role": "assistant",
                "content": text,
                **({"tool_calls": raw_calls} if raw_calls else {}),
            },
            tool_calls=[
                ToolCall(
                    f"call-{len(messages)}-{i}",
                    c["function"]["name"],
                    dict(c["function"].get("arguments") or {}),
                )
                for i, c in enumerate(raw_calls)
            ],
            usage=Usage(final.get("prompt_eval_count", 0), final.get("eval_count", 0)),
            truncated=final.get("done_reason") == "length",
        )

    def _check_window(self, prompt: list[dict], specs: list[dict]) -> None:
        from evals.scoring import count_tokens

        size = count_tokens(json.dumps([prompt, specs]))
        if size + self.max_tokens > self.num_ctx:
            raise ModelError(
                f"The prompt needs about {size:,} tokens, which does not fit the "
                f"local model's context window of {self.num_ctx:,}."
            )

    def tool_messages(self, results: Sequence[ToolResult]) -> list[dict]:
        return [
            {"role": "tool", "tool_name": call.name, "content": text}
            for call, text, _failed in results
        ]


def default_model(name: str | None = None, *, effort: str = DEFAULT_EFFORT) -> ChatModel:
    """Claude when a credential is present, otherwise the local model.

    A name starting with "claude" always means Claude, so that asking for it
    without a key fails with a clear message instead of quietly switching.
    """
    if name:
        if name.startswith("claude"):
            return ClaudeModel(name, effort=effort)
        return OllamaModel(name)
    if claude_credentials_present():
        return ClaudeModel(effort=effort)
    return OllamaModel()
