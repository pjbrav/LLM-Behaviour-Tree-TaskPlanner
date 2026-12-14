"""The fixed, typed action/condition vocabulary. The LLM may only use these leaves.

Preconditions and effects are documented here (and shown to the LLM); they are implemented
once, in :mod:`btplanner.symbolic`, and mirrored by the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ParamKind = Literal["location", "object", "seconds", "level"]


@dataclass(frozen=True)
class ParamSpec:
    kind: ParamKind
    description: str


@dataclass(frozen=True)
class LeafSpec:
    name: str
    kind: Literal["action", "condition"]
    params: dict[str, ParamSpec]
    description: str
    preconditions: tuple[str, ...] = ()
    effects: tuple[str, ...] = ()


ACTIONS: dict[str, LeafSpec] = {
    "navigate_to": LeafSpec(
        "navigate_to",
        "action",
        {"target": ParamSpec("location", "location name, or 'cell:x,y' for a grid cell")},
        "Drive to a target along the shortest path that avoids the plan's avoid_zones.",
        preconditions=("a path exists to target", "battery after the drive >= reserve"),
        effects=("robot_at(target)", "battery -= path_length * battery_per_cell"),
    ),
    "pick": LeafSpec(
        "pick",
        "action",
        {"object": ParamSpec("object", "object name")},
        "Lift an object located where the robot is.",
        preconditions=("not holding anything", "object_at(object, robot location)", "weight <= payload"),
        effects=("is_holding(object)", "battery -= battery_per_manipulation"),
    ),
    "place": LeafSpec(
        "place",
        "action",
        {"object": ParamSpec("object", "object name"), "location": ParamSpec("location", "location name")},
        "Put down the held object at the robot's current location.",
        preconditions=("is_holding(object)", "robot_at(location)"),
        effects=("object_at(object, location)", "not holding", "battery -= battery_per_manipulation"),
    ),
    "wait": LeafSpec(
        "wait",
        "action",
        {"seconds": ParamSpec("seconds", "0 < seconds <= 60")},
        "Stay in place.",
        effects=("battery -= seconds * battery_per_second_wait",),
    ),
    "charge": LeafSpec(
        "charge",
        "action",
        {},
        "Recharge to full at the charger.",
        preconditions=("robot_at(charger)",),
        effects=("battery = capacity",),
    ),
}

CONDITIONS: dict[str, LeafSpec] = {
    "check_battery": LeafSpec(
        "check_battery",
        "condition",
        {"min_level": ParamSpec("level", "0..100")},
        "SUCCESS if battery >= min_level.",
    ),
    "robot_at": LeafSpec("robot_at", "condition", {"location": ParamSpec("location", "location name")}, ""),
    "is_holding": LeafSpec("is_holding", "condition", {"object": ParamSpec("object", "object name")}, ""),
    "object_at": LeafSpec(
        "object_at",
        "condition",
        {"object": ParamSpec("object", "object name"), "location": ParamSpec("location", "location name")},
        "",
    ),
}

GOAL_PREDICATES = ("robot_at", "is_holding", "object_at")
DECORATORS = ("inverter", "retry", "repeat", "force_success")
MAX_DECORATOR_N = 5
MAX_WAIT_SECONDS = 60.0


def vocabulary_text() -> str:
    """Human/LLM-readable description of the vocabulary."""
    lines = ["ACTIONS:"]
    for spec in ACTIONS.values():
        params = ", ".join(f"{k}: {v.kind} ({v.description})" for k, v in spec.params.items()) or "none"
        lines.append(f"- {spec.name}({params}): {spec.description}")
        if spec.preconditions:
            lines.append(f"    pre: {'; '.join(spec.preconditions)}")
        if spec.effects:
            lines.append(f"    eff: {'; '.join(spec.effects)}")
    lines.append("CONDITIONS:")
    for spec in CONDITIONS.values():
        params = ", ".join(f"{k}: {v.kind}" for k, v in spec.params.items())
        lines.append(f"- {spec.name}({params}) {spec.description}".rstrip())
    lines.append(f"DECORATORS: {', '.join(DECORATORS)} (retry/repeat take n in 1..{MAX_DECORATOR_N})")
    return "\n".join(lines)
