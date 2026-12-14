"""LLM client interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str
    cache_read_tokens: int = 0
    stop_reason: str | None = None


class LLMClient(Protocol):
    name: str

    def generate(self, system: str, messages: list[Message]) -> LLMResponse: ...
