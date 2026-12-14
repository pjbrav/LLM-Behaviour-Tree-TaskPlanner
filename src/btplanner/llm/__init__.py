"""LLM clients behind a common interface."""

from __future__ import annotations

from btplanner.config import Settings
from btplanner.llm.base import LLMClient, LLMResponse, Message
from btplanner.llm.mock import FaultModel, MockLLM
from btplanner.world import World


def make_client(settings: Settings, world: World, backend: str | None = None) -> LLMClient:
    kind = backend or settings.llm
    if kind == "mock":
        return MockLLM(world, seed=settings.seed)
    if kind == "anthropic":
        from btplanner.llm.anthropic_client import AnthropicClient

        return AnthropicClient(model=settings.model, effort=settings.effort)
    raise ValueError(f"unknown LLM backend '{kind}' (expected 'mock' or 'anthropic')")


__all__ = ["FaultModel", "LLMClient", "LLMResponse", "Message", "MockLLM", "make_client"]
