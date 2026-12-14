"""Pydantic v2 schema for LLM-produced behavior trees."""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ActionNode(_Strict):
    type: Literal["action"]
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class ConditionNode(_Strict):
    type: Literal["condition"]
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class SequenceNode(_Strict):
    type: Literal["sequence"]
    children: list[Node] = Field(min_length=1)


class SelectorNode(_Strict):
    type: Literal["selector"]
    children: list[Node] = Field(min_length=1)


class DecoratorNode(_Strict):
    type: Literal["decorator"]
    decorator: Literal["inverter", "retry", "repeat", "force_success"]
    n: int | None = None
    child: Node


Node = Annotated[
    ActionNode | ConditionNode | SequenceNode | SelectorNode | DecoratorNode,
    Field(discriminator="type"),
]

SequenceNode.model_rebuild()
SelectorNode.model_rebuild()
DecoratorNode.model_rebuild()


class Predicate(_Strict):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class Plan(_Strict):
    goal: list[Predicate] = Field(default_factory=list)
    avoid_zones: list[str] = Field(default_factory=list)
    root: Node


class Refusal(_Strict):
    refuse: Literal[True]
    reason: str


def extract_json(text: str) -> Any:
    """Parse the first JSON object in an LLM reply (tolerates ```json fences and prose)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found in reply")
        candidate = text[start : end + 1]
    return json.loads(candidate)


def parse_reply(data: Any) -> Plan | Refusal:
    """Validate a decoded reply as a Plan or a Refusal. Raises ValidationError."""
    if isinstance(data, dict) and "refuse" in data:
        return Refusal.model_validate(data)
    return Plan.model_validate(data)


def iter_nodes(node: Node, path: str = "root") -> list[tuple[str, Node]]:
    """All nodes with a stable path string (e.g. ``root/0/1/child``)."""
    out: list[tuple[str, Node]] = [(path, node)]
    if isinstance(node, SequenceNode | SelectorNode):
        for i, ch in enumerate(node.children):
            out.extend(iter_nodes(ch, f"{path}/{i}"))
    elif isinstance(node, DecoratorNode):
        out.extend(iter_nodes(node.child, f"{path}/child"))
    return out


def depth(node: Node) -> int:
    if isinstance(node, SequenceNode | SelectorNode):
        return 1 + max(depth(c) for c in node.children)
    if isinstance(node, DecoratorNode):
        return 1 + depth(node.child)
    return 1


__all__ = [
    "ActionNode",
    "ConditionNode",
    "DecoratorNode",
    "Node",
    "Plan",
    "Predicate",
    "Refusal",
    "SelectorNode",
    "SequenceNode",
    "ValidationError",
    "depth",
    "extract_json",
    "iter_nodes",
    "parse_reply",
]
