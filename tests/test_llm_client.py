"""The Claude backend must send only what current models accept, and never pass off a cut-off reply as an answer."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.llm_client import LLMClient


@pytest.fixture
def make_client(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.delenv("LLM_MODEL", raising=False)

    def make(stop_reason="end_turn"):
        client, sent = LLMClient(), {}
        blocks = [
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text='{"resolved": true, "reason": "ok"}'),
        ]
        reply = SimpleNamespace(
            model="test-judge", content=blocks, stop_reason=stop_reason,
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        messages = SimpleNamespace(create=lambda **kwargs: sent.update(kwargs) or reply)
        client.client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
        return client, sent

    return make


def test_claude_reply_is_read_past_the_thinking_and_tokens_are_counted(make_client):
    client, sent = make_client()
    assert client.chat_json("system", "user", temperature=0.1, max_tokens=256) == {"resolved": True, "reason": "ok"}
    assert client.answered_by == "test-judge"
    assert sent["fallbacks"] == "default"
    assert "temperature" not in sent
    assert sent["max_tokens"] > 1024  # room to think as well as answer
    assert client.tokens == {"input": 10, "output": 5}


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_an_unfinished_claude_reply_is_an_error(make_client, stop_reason):
    client, _ = make_client(stop_reason)
    with pytest.raises(RuntimeError, match=stop_reason):
        client.chat_json("system", "user")
