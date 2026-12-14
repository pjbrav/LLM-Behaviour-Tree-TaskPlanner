"""Structured verifier output."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Layer = Literal["schema", "symbolic", "geometric", "physics"]
LAYERS: tuple[Layer, ...] = ("schema", "symbolic", "geometric", "physics")


class Violation(BaseModel):
    layer: Layer
    code: str
    message: str
    node_path: str = "root"
    details: dict[str, Any] = Field(default_factory=dict)


class LayerResult(BaseModel):
    layer: Layer
    ran: bool
    passed: bool
    violations: list[Violation] = Field(default_factory=list)
    seconds: float = 0.0


class VerificationReport(BaseModel):
    passed: bool
    layers: list[LayerResult]
    refused: bool = False
    refusal_reason: str | None = None

    @property
    def violations(self) -> list[Violation]:
        return [v for lr in self.layers for v in lr.violations]

    def codes(self) -> list[str]:
        return [v.code for v in self.violations]

    def feedback(self) -> str:
        """Compact text listing of violations for the repair prompt."""
        lines = [
            f"- [{v.layer}] {v.code} at {v.node_path}: {v.message}" + (f" {v.details}" if v.details else "")
            for v in self.violations
        ]
        return "\n".join(lines) if lines else "(no violations)"
