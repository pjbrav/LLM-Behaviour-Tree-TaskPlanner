"""Claude via the official Anthropic SDK. Credentials come from the environment
(``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile); nothing is stored in the repo."""

from __future__ import annotations

import time
from typing import Any

import anthropic

from btplanner.llm.base import LLMResponse, Message


class AnthropicClient:
    name = "anthropic"

    def __init__(
        self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000
    ) -> None:
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic()

    def generate(self, system: str, messages: list[Message]) -> LLMResponse:
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "output_config": {"effort": self.effort},
            # The system prompt is identical across calls: cache it.
            "cache_control": {"type": "ephemeral"},
            # On a safety-classifier refusal, let the API retry on a fallback model.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        response = self._client.beta.messages.create(**kwargs)
        latency = time.perf_counter() - t0
        text = "".join(block.text for block in response.content if block.type == "text")
        if response.stop_reason == "refusal":
            text = '{"refuse": true, "reason": "model declined the request"}'
        usage = response.usage
        return LLMResponse(
            text=text,
            input_tokens=int(usage.input_tokens or 0)
            + int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
            output_tokens=int(usage.output_tokens or 0),
            latency_s=latency,
            model=response.model,
            cache_read_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
            stop_reason=response.stop_reason,
        )
