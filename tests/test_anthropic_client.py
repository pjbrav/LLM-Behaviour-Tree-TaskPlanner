"""Offline test of AnthropicClient's request shape and response parsing (no network, no key)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from btplanner.llm.anthropic_client import AnthropicClient
from btplanner.llm.base import Message


class _FakeMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


def _client(monkeypatch: pytest.MonkeyPatch, response: Any) -> tuple[AnthropicClient, _FakeMessages]:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    client = AnthropicClient(model="claude-opus-5-5", effort="low")
    fake = _FakeMessages(response)
    client._client = SimpleNamespace(beta=SimpleNamespace(messages=fake))  # type: ignore[assignment]
    return client, fake


def _resp(text: str, stop: str = "end_turn") -> Any:
    usage = SimpleNamespace(
        input_tokens=100, output_tokens=40, cache_creation_input_tokens=5, cache_read_input_tokens=900
    )
    blocks = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(content=blocks, usage=usage, model="claude-opus-5-5", stop_reason=stop)


def test_request_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    client, fake = _client(monkeypatch, _resp('{"refuse": true, "reason": "x"}'))
    out = client.generate("SYS", [Message("user", "hi")])
    assert out.text == '{"refuse": true, "reason": "x"}'
    assert (out.input_tokens, out.output_tokens, out.cache_read_tokens) == (105, 40, 900)
    k = fake.kwargs
    assert k["model"] == "claude-opus-5-5" and k["system"] == "SYS"
    assert k["output_config"] == {"effort": "low"}
    assert k["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in k["betas"]
    assert k["messages"] == [{"role": "user", "content": "hi"}]


def test_refusal_becomes_plan_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client(monkeypatch, _resp("", stop="refusal"))
    assert '"refuse": true' in client.generate("S", [Message("user", "x")]).text
