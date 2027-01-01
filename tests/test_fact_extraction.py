"""Per-session fact extraction via Ollama (mocked HTTP)."""

import json
import logging
from unittest.mock import MagicMock, patch

import httpx

from app.config import Settings
from app.services.fact_extraction import (
    INSTRUCTION,
    build_extraction_prompt,
    extract_facts,
    parse_facts,
)


def test_build_extraction_prompt_keeps_user_turns_only():
    """User turns included, assistant turns excluded."""
    messages = [
        {"role": "user", "content": "Tell me a fact."},
        {"role": "assistant", "content": "Here is a fact."},
        {"role": "user", "content": "I have a cat."},
    ]
    prompt = build_extraction_prompt(messages, "2023-05-20")
    assert prompt is not None
    assert "I have a cat." in prompt
    assert "Tell me a fact." in prompt
    assert "Here is a fact." not in prompt


def test_build_extraction_prompt_drops_empty_turns():
    """Empty user turns are omitted."""
    messages = [
        {"role": "user", "content": ""},
        {"role": "user", "content": "   "},
        {"role": "user", "content": "I live in NYC."},
    ]
    prompt = build_extraction_prompt(messages, "2023-05-20")
    assert prompt is not None
    assert "I live in NYC." in prompt
    # Empty content should not appear as "User: " in the prompt
    assert prompt.count("User:") == 1


def test_build_extraction_prompt_returns_none_for_no_user_turns():
    """No user turns returns None."""
    messages = [
        {"role": "assistant", "content": "Hello"},
    ]
    prompt = build_extraction_prompt(messages, "2023-05-20")
    assert prompt is None


def test_build_extraction_prompt_contains_date_label():
    """Prompt contains the provided date label."""
    messages = [{"role": "user", "content": "I have a dog."}]
    prompt = build_extraction_prompt(messages, "2023-05-20")
    assert prompt is not None
    assert "dated 2023-05-20" in prompt


def test_build_extraction_prompt_ends_with_instruction():
    """Prompt ends with the extraction instruction."""
    messages = [{"role": "user", "content": "I have a dog."}]
    date_label = "2023-05-20"
    prompt = build_extraction_prompt(messages, date_label)
    assert prompt is not None
    assert prompt.endswith(INSTRUCTION.format(date=date_label))


def test_build_extraction_prompt_skips_session_date_pseudo_facts():
    """Prompt instructs the model not to report the conversation's own date/time as a fact."""
    messages = [
        {
            "role": "user",
            "content": "[Session date: 2023/05/21 (Sun) 04:23]\nI have a dog.",
        }
    ]
    prompt = build_extraction_prompt(messages, "2023-05-20")
    assert prompt is not None
    assert (
        "Do not report the conversation's own date, time or timestamp as a fact."
        in prompt
    )


def test_instruction_places_date_skip_sentence_right_after_skip_greetings():
    """The new sentence sits immediately after the 'Skip greetings' sentence, rest unchanged."""
    marker = "Skip greetings, questions to the assistant, and generic requests for help that reveal no fact."
    assert marker in INSTRUCTION
    idx = INSTRUCTION.index(marker) + len(marker)
    remainder = INSTRUCTION[idx:].lstrip()
    assert remainder.startswith(
        "Do not report the conversation's own date, time or timestamp as a fact."
    )


def test_parse_facts_basic():
    """Basic fact extraction from JSON."""
    raw = '{"facts": ["The user spent $800 on a handbag.", "The user has a cat."]}'
    facts = parse_facts(raw, max_facts=40)
    assert len(facts) == 2
    assert facts[0] == "The user spent $800 on a handbag."
    assert facts[1] == "The user has a cat."


def test_parse_facts_repeated_keys_both_returned():
    """Repeated keys in JSON objects preserve both values."""
    raw = '{"facts": [{"user": "The user owns an Instant Pot.", "user": "The user bought an Air Fryer."}]}'
    facts = parse_facts(raw, max_facts=40)
    assert len(facts) == 2
    assert "The user owns an Instant Pot." in facts
    assert "The user bought an Air Fryer." in facts


def test_parse_facts_whitespace_normalized():
    """Whitespace is normalized (multiple spaces become single space)."""
    raw = '{"facts": ["The  user   has    a   cat."]}'
    facts = parse_facts(raw, max_facts=40)
    assert facts[0] == "The user has a cat."


def test_parse_facts_duplicates_removed_case_insensitively():
    """Duplicate facts (case-insensitive) are removed."""
    raw = '{"facts": ["The user has a cat.", "the user has a cat.", "The user has a DOG."]}'
    facts = parse_facts(raw, max_facts=40)
    # First occurrence is kept, duplicates removed
    assert len(facts) == 2
    assert facts[0] == "The user has a cat."
    assert facts[1] == "The user has a DOG."


def test_parse_facts_drops_short_strings():
    """Strings shorter than 3 characters are dropped."""
    raw = '{"facts": ["a", "ab", "The user has a cat."]}'
    facts = parse_facts(raw, max_facts=40)
    assert len(facts) == 1
    assert facts[0] == "The user has a cat."


def test_parse_facts_max_facts_enforced():
    """max_facts limit is enforced."""
    raw = '{"facts": ["Fact 1", "Fact 2", "Fact 3", "Fact 4", "Fact 5"]}'
    facts = parse_facts(raw, max_facts=2)
    assert len(facts) == 2


def test_parse_facts_malformed_json_returns_empty():
    """Malformed JSON returns empty list."""
    raw = '{"facts": [invalid json]}'
    facts = parse_facts(raw, max_facts=40)
    assert facts == []


def test_parse_facts_empty_string_returns_empty():
    """Empty string returns empty list."""
    raw = ""
    facts = parse_facts(raw, max_facts=40)
    assert facts == []


def test_parse_facts_empty_object_returns_empty():
    """Empty JSON object returns empty list."""
    raw = "{}"
    facts = parse_facts(raw, max_facts=40)
    assert facts == []


def test_extract_facts_success():
    """extract_facts sends correct payload and returns parsed facts."""
    cfg = Settings(
        fact_extraction_model="qwen2.5:3b",
        fact_extraction_think=None,
        fact_extraction_num_ctx=8192,
        fact_extraction_num_predict=512,
        fact_extraction_timeout_seconds=120.0,
        fact_extraction_max_facts=40,
        ollama_base_url="http://ollama:11434",
        ollama_api_key="",
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "response": '{"facts": ["The user has a cat."]}'
    }
    mock_resp.raise_for_status = MagicMock()

    with patch("app.services.fact_extraction.httpx.Client") as client_cls:
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.post.return_value = mock_resp
        client_cls.return_value = inst

        out = extract_facts(
            [{"role": "user", "content": "I have a cat."}],
            date_label="2023-05-20",
            settings=cfg,
        )

    assert out == ["The user has a cat."]


def test_extract_facts_format_json():
    """extract_facts sends format: json in payload."""
    cfg = Settings(
        fact_extraction_model="qwen2.5:3b",
        fact_extraction_think=None,
        fact_extraction_num_ctx=8192,
        fact_extraction_num_predict=512,
        fact_extraction_timeout_seconds=120.0,
        fact_extraction_max_facts=40,
        ollama_base_url="http://ollama:11434",
        ollama_api_key="",
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": '{"facts": []}'}
    mock_resp.raise_for_status = MagicMock()

    with patch("app.services.fact_extraction.httpx.Client") as client_cls:
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.post.return_value = mock_resp
        client_cls.return_value = inst

        extract_facts(
            [{"role": "user", "content": "test"}],
            date_label="2023-05-20",
            settings=cfg,
        )

    call_kw = inst.post.call_args
    assert call_kw[1]["json"]["format"] == "json"


def test_extract_facts_temperature_zero():
    """extract_facts sends temperature: 0 in options."""
    cfg = Settings(
        fact_extraction_model="qwen2.5:3b",
        fact_extraction_think=None,
        fact_extraction_num_ctx=8192,
        fact_extraction_num_predict=512,
        fact_extraction_timeout_seconds=120.0,
        fact_extraction_max_facts=40,
        ollama_base_url="http://ollama:11434",
        ollama_api_key="",
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": '{"facts": []}'}
    mock_resp.raise_for_status = MagicMock()

    with patch("app.services.fact_extraction.httpx.Client") as client_cls:
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.post.return_value = mock_resp
        client_cls.return_value = inst

        extract_facts(
            [{"role": "user", "content": "test"}],
            date_label="2023-05-20",
            settings=cfg,
        )

    call_kw = inst.post.call_args
    assert call_kw[1]["json"]["options"]["temperature"] == 0


def test_extract_facts_num_ctx_num_predict_from_settings():
    """extract_facts sends num_ctx and num_predict from settings."""
    cfg = Settings(
        fact_extraction_model="qwen2.5:3b",
        fact_extraction_think=None,
        fact_extraction_num_ctx=16384,
        fact_extraction_num_predict=1024,
        fact_extraction_timeout_seconds=120.0,
        fact_extraction_max_facts=40,
        ollama_base_url="http://ollama:11434",
        ollama_api_key="",
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": '{"facts": []}'}
    mock_resp.raise_for_status = MagicMock()

    with patch("app.services.fact_extraction.httpx.Client") as client_cls:
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.post.return_value = mock_resp
        client_cls.return_value = inst

        extract_facts(
            [{"role": "user", "content": "test"}],
            date_label="2023-05-20",
            settings=cfg,
        )

    call_kw = inst.post.call_args
    assert call_kw[1]["json"]["options"]["num_ctx"] == 16384
    assert call_kw[1]["json"]["options"]["num_predict"] == 1024


def test_extract_facts_think_included_when_false():
    """extract_facts includes think: False only when fact_extraction_think=False."""
    cfg = Settings(
        fact_extraction_model="qwen2.5:3b",
        fact_extraction_think=False,
        fact_extraction_num_ctx=8192,
        fact_extraction_num_predict=512,
        fact_extraction_timeout_seconds=120.0,
        fact_extraction_max_facts=40,
        ollama_base_url="http://ollama:11434",
        ollama_api_key="",
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": '{"facts": []}'}
    mock_resp.raise_for_status = MagicMock()

    with patch("app.services.fact_extraction.httpx.Client") as client_cls:
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.post.return_value = mock_resp
        client_cls.return_value = inst

        extract_facts(
            [{"role": "user", "content": "test"}],
            date_label="2023-05-20",
            settings=cfg,
        )

    call_kw = inst.post.call_args
    assert call_kw[1]["json"]["think"] is False


def test_extract_facts_think_omitted_when_none():
    """extract_facts omits think key when fact_extraction_think=None."""
    cfg = Settings(
        fact_extraction_model="qwen2.5:3b",
        fact_extraction_think=None,
        fact_extraction_num_ctx=8192,
        fact_extraction_num_predict=512,
        fact_extraction_timeout_seconds=120.0,
        fact_extraction_max_facts=40,
        ollama_base_url="http://ollama:11434",
        ollama_api_key="",
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": '{"facts": []}'}
    mock_resp.raise_for_status = MagicMock()

    with patch("app.services.fact_extraction.httpx.Client") as client_cls:
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.post.return_value = mock_resp
        client_cls.return_value = inst

        extract_facts(
            [{"role": "user", "content": "test"}],
            date_label="2023-05-20",
            settings=cfg,
        )

    call_kw = inst.post.call_args
    assert "think" not in call_kw[1]["json"]


def test_extract_facts_http_error_returns_empty():
    """extract_facts returns [] on httpx.HTTPError."""
    cfg = Settings(
        fact_extraction_model="qwen2.5:3b",
        fact_extraction_think=None,
        fact_extraction_num_ctx=8192,
        fact_extraction_num_predict=512,
        fact_extraction_timeout_seconds=120.0,
        fact_extraction_max_facts=40,
        ollama_base_url="http://ollama:11434",
        ollama_api_key="",
    )
    with patch("app.services.fact_extraction.httpx.Client") as client_cls:
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.post.side_effect = httpx.ConnectError(
            "no server", request=MagicMock()
        )
        client_cls.return_value = inst

        out = extract_facts(
            [{"role": "user", "content": "test"}],
            date_label="2023-05-20",
            settings=cfg,
        )

    assert out == []


def test_extract_facts_non_json_response_returns_empty():
    """extract_facts returns [] on non-JSON response body."""
    cfg = Settings(
        fact_extraction_model="qwen2.5:3b",
        fact_extraction_think=None,
        fact_extraction_num_ctx=8192,
        fact_extraction_num_predict=512,
        fact_extraction_timeout_seconds=120.0,
        fact_extraction_max_facts=40,
        ollama_base_url="http://ollama:11434",
        ollama_api_key="",
    )
    mock_resp = MagicMock()
    mock_resp.json.side_effect = ValueError("Invalid JSON")
    mock_resp.raise_for_status = MagicMock()

    with patch("app.services.fact_extraction.httpx.Client") as client_cls:
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.post.return_value = mock_resp
        client_cls.return_value = inst

        out = extract_facts(
            [{"role": "user", "content": "test"}],
            date_label="2023-05-20",
            settings=cfg,
        )

    assert out == []


def test_extract_facts_logs_warning_when_truncated(caplog):
    """extract_facts logs a warning naming the model when done_reason is 'length'."""
    cfg = Settings(
        fact_extraction_model="qwen3:14b",
        fact_extraction_think=None,
        fact_extraction_num_ctx=8192,
        fact_extraction_num_predict=512,
        fact_extraction_timeout_seconds=120.0,
        fact_extraction_max_facts=40,
        ollama_base_url="http://ollama:11434",
        ollama_api_key="",
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "response": '{"facts": ["The user has a cat."]}',
        "done_reason": "length",
    }
    mock_resp.raise_for_status = MagicMock()

    with patch("app.services.fact_extraction.httpx.Client") as client_cls:
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.post.return_value = mock_resp
        client_cls.return_value = inst

        with caplog.at_level(logging.WARNING, logger="app.services.fact_extraction"):
            out = extract_facts(
                [{"role": "user", "content": "test"}],
                date_label="2023-05-20",
                settings=cfg,
            )

    assert out == ["The user has a cat."]
    assert "qwen3:14b" in caplog.text
    assert "num_predict" in caplog.text


def test_extract_facts_no_warning_when_not_truncated(caplog):
    """extract_facts logs nothing when done_reason is not 'length'."""
    cfg = Settings(
        fact_extraction_model="qwen3:14b",
        fact_extraction_think=None,
        fact_extraction_num_ctx=8192,
        fact_extraction_num_predict=512,
        fact_extraction_timeout_seconds=120.0,
        fact_extraction_max_facts=40,
        ollama_base_url="http://ollama:11434",
        ollama_api_key="",
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "response": '{"facts": ["The user has a cat."]}',
        "done_reason": "stop",
    }
    mock_resp.raise_for_status = MagicMock()

    with patch("app.services.fact_extraction.httpx.Client") as client_cls:
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.post.return_value = mock_resp
        client_cls.return_value = inst

        with caplog.at_level(logging.WARNING, logger="app.services.fact_extraction"):
            extract_facts(
                [{"role": "user", "content": "test"}],
                date_label="2023-05-20",
                settings=cfg,
            )

    assert caplog.records == []


def test_parse_facts_invalid_json_logs_warning(caplog):
    """Non-empty malformed JSON logs a warning including the input length."""
    raw = '{"facts": [invalid json]}'
    with caplog.at_level(logging.WARNING, logger="app.services.fact_extraction"):
        facts = parse_facts(raw, max_facts=40)

    assert facts == []
    assert str(len(raw)) in caplog.text


def test_parse_facts_empty_string_does_not_log_warning(caplog):
    """Empty input stays silent (no warning) since there is nothing to parse."""
    with caplog.at_level(logging.WARNING, logger="app.services.fact_extraction"):
        facts = parse_facts("", max_facts=40)

    assert facts == []
    assert caplog.records == []


def test_parse_facts_removes_nul_characters():
    """NUL characters are stripped from fact strings (Postgres TEXT rejects them)."""
    raw = '{"facts": ["The user has a \\u0000cat."]}'
    facts = parse_facts(raw, max_facts=40)
    assert len(facts) == 1
    assert "\x00" not in facts[0]
    assert facts[0] == "The user has a cat."


def test_default_limits_hold_the_longest_extraction_measured():
    """A MemoryArena session needed 1,248 tokens, 64 seconds and 41 facts with qwen3:14b.

    The timeout must cover a full-length reply too: a timeout loses every fact,
    a cut reply only the last ones.
    """
    cfg = Settings(_env_file=None)
    assert cfg.fact_extraction_num_predict > 1248
    assert cfg.fact_extraction_max_facts > 41
    tokens_per_second = 1248 / 64
    assert cfg.fact_extraction_timeout_seconds > cfg.fact_extraction_num_predict / tokens_per_second


def test_parse_facts_salvages_complete_facts_from_truncated_json():
    """Truncated JSON (cut off mid-array) salvages only the complete string literals."""
    raw = (
        '{"facts": ["The user has a cat.", "The user owns an Instant Pot.", '
        '"The user bought a Coa'
    )
    facts = parse_facts(raw, max_facts=40)
    assert facts == ["The user has a cat.", "The user owns an Instant Pot."]


def test_parse_facts_salvages_truncated_json_with_escaped_quotes():
    """A salvaged fact containing escaped quotes decodes correctly."""
    raw = (
        '{"facts": ["The user said \\"hello\\" to her friend.", "The user has a c'
    )
    facts = parse_facts(raw, max_facts=40)
    assert facts == ['The user said "hello" to her friend.']


def test_parse_facts_truncated_garbage_without_facts_key_returns_empty():
    """Truncated garbage with no 'facts' key returns an empty list."""
    raw = '{"nope": ["The user has a cat.", "The user owns an Instant P'
    facts = parse_facts(raw, max_facts=40)
    assert facts == []


def test_parse_facts_valid_json_unaffected_by_salvage_path():
    """Valid (non-truncated) JSON still parses via the normal path, unaffected by salvage logic."""
    raw = '{"facts": ["The user has a cat.", "The user has a dog."]}'
    facts = parse_facts(raw, max_facts=40)
    assert facts == ["The user has a cat.", "The user has a dog."]


def test_parse_facts_salvage_applies_dedup_and_max_facts():
    """Dedup (case-insensitive) and max_facts apply to salvaged facts too."""
    raw = (
        '{"facts": ["The user has a cat.", "the user has a cat.", '
        '"The user has a dog.", "The user has a bi'
    )
    facts = parse_facts(raw, max_facts=1)
    assert facts == ["The user has a cat."]


def test_parse_facts_logs_warning_with_salvaged_count_on_truncated_json(caplog):
    """The invalid-JSON warning still fires and may note how many facts were salvaged."""
    raw = (
        '{"facts": ["The user has a cat.", "The user owns an Instant Pot.", '
        '"The user bought a Coa'
    )
    with caplog.at_level(logging.WARNING, logger="app.services.fact_extraction"):
        facts = parse_facts(raw, max_facts=40)

    assert facts == ["The user has a cat.", "The user owns an Instant Pot."]
    assert str(len(raw)) in caplog.text


def test_parse_facts_drops_an_echo_of_the_prompts_own_date():
    raw = json.dumps(
        {
            "facts": [
                "The user's messages were from a conversation dated 2023-05-13.",
                "The user had a conversation with a director on May 13.",
            ]
        }
    )
    assert parse_facts(raw, max_facts=5) == [
        "The user had a conversation with a director on May 13."
    ]


def test_parse_facts_reports_facts_beyond_the_maximum(caplog):
    """Dropping facts must leave a trace: a missing fact looks like one never said."""
    raw = json.dumps({"facts": [f"Fact {n}" for n in range(5)]})
    with caplog.at_level(logging.WARNING):
        assert len(parse_facts(raw, max_facts=3)) == 3
    assert "2 fact(s)" in caplog.text


def test_parse_facts_is_silent_when_everything_fits(caplog):
    raw = json.dumps({"facts": ["Fact 1", "Fact 2", "fact 2"]})
    with caplog.at_level(logging.WARNING):
        assert len(parse_facts(raw, max_facts=2)) == 2
    assert caplog.text == ""
