"""Symbolic execution of a behavior tree over an abstract world state.

This is the single implementation of the vocabulary's preconditions and effects. It produces a
trace of events that the symbolic (b) and geometric (c) verifier layers turn into violations, and
the list of navigation segments that the physics dry-run (d) and the UI reuse.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from btplanner.geometry import astar, path_length
from btplanner.schema import (
    ActionNode,
    ConditionNode,
    DecoratorNode,
    Node,
    Plan,
    Predicate,
    SelectorNode,
    SequenceNode,
)
from btplanner.world import Cell, World

MAX_LEAF_EXECUTIONS = 400


@dataclass
class InitialState:
    battery: float = 100.0
    robot_location: str = "charger"
    object_locations: dict[str, str] = field(default_factory=dict)


@dataclass
class SymState:
    cell: Cell
    holding: str | None
    objects: dict[str, str]  # object -> location name, or "robot" while held
    battery: float

    @classmethod
    def initial(cls, world: World, init: InitialState) -> SymState:
        objects = {name: spec.location for name, spec in world.objects.items()}
        objects.update(init.object_locations)
        return cls(world.locations[init.robot_location], None, objects, init.battery)


@dataclass
class TraceEvent:
    kind: str
    node_path: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class NavSegment:
    node_path: str
    target: str
    path: list[Cell]
    holding: str | None


@dataclass
class SymResult:
    success: bool
    final: SymState
    events: list[TraceEvent]
    segments: list[NavSegment]
    min_battery: float


class _Budget(Exception):
    pass


def evaluate_predicate(world: World, state: SymState, name: str, params: dict[str, Any]) -> bool:
    if name == "robot_at":
        loc = world.locations.get(str(params.get("location")))
        return loc is not None and loc == state.cell
    if name == "is_holding":
        return state.holding == params.get("object")
    if name == "object_at":
        return state.objects.get(str(params.get("object"))) == params.get("location")
    if name == "check_battery":
        try:
            return state.battery >= float(params.get("min_level", 0))
        except (TypeError, ValueError):
            return False
    return False


class SymbolicSimulator:
    def __init__(self, world: World, plan: Plan, init: InitialState | None = None) -> None:
        self.world = world
        self.plan = plan
        self.state = SymState.initial(world, init or InitialState())
        self.events: list[TraceEvent] = []
        self.segments: list[NavSegment] = []
        self.blocked = world.zone_cells(plan.avoid_zones)
        self.leaf_count = 0
        self.min_battery = self.state.battery

    def run(self) -> SymResult:
        try:
            ok = self._tick(self.plan.root, "root")
        except _Budget:
            ok = False
            self.events.append(
                TraceEvent(
                    "execution_budget",
                    "root",
                    f"plan executes more than {MAX_LEAF_EXECUTIONS} leaves (unbounded loop?)",
                )
            )
        if not ok:
            self.events.append(
                TraceEvent("plan_fails", "root", "the tree returns FAILURE in the nominal world")
            )
        for i, pred in enumerate(self.plan.goal):
            if not evaluate_predicate(self.world, self.state, pred.name, pred.params):
                self.events.append(
                    TraceEvent(
                        "goal_not_achieved",
                        f"goal/{i}",
                        f"declared goal {pred.name}({_fmt(pred.params)}) is false after execution",
                        {"predicate": pred.model_dump()},
                    )
                )
        return SymResult(ok, copy.deepcopy(self.state), self.events, self.segments, self.min_battery)

    # --- tree semantics (mirror py_trees with memory=True) --------------------------------
    def _tick(self, node: Node, path: str) -> bool:
        if isinstance(node, SequenceNode):
            return all(self._tick(c, f"{path}/{i}") for i, c in enumerate(node.children))
        if isinstance(node, SelectorNode):
            return any(self._tick(c, f"{path}/{i}") for i, c in enumerate(node.children))
        if isinstance(node, DecoratorNode):
            return self._decorator(node, path)
        if isinstance(node, ConditionNode):
            self._count()
            return evaluate_predicate(self.world, self.state, node.name, node.params)
        return self._action(node, path)

    def _decorator(self, node: DecoratorNode, path: str) -> bool:
        cpath = f"{path}/child"
        n = node.n or 1
        if node.decorator == "inverter":
            return not self._tick(node.child, cpath)
        if node.decorator == "force_success":
            self._tick(node.child, cpath)
            return True
        if node.decorator == "retry":
            return any(self._tick(node.child, cpath) for _ in range(n))
        # repeat: child must succeed n times
        return all(self._tick(node.child, cpath) for _ in range(n))

    def _count(self) -> None:
        self.leaf_count += 1
        if self.leaf_count > MAX_LEAF_EXECUTIONS:
            raise _Budget

    def _fail(self, kind: str, path: str, msg: str, **details: Any) -> bool:
        self.events.append(TraceEvent(kind, path, msg, details))
        return False

    def _drain(self, amount: float, path: str, what: str) -> bool:
        s = self.state
        s.battery -= amount
        self.min_battery = min(self.min_battery, s.battery)
        if s.battery <= 0:
            return self._fail(
                "battery_depleted", path, f"battery runs out during {what}", battery=round(s.battery, 2)
            )
        if s.battery < self.world.battery_reserve:
            self.events.append(
                TraceEvent(
                    "battery_below_reserve",
                    path,
                    f"battery drops to {s.battery:.1f}% (< reserve {self.world.battery_reserve:.0f}%) "
                    f"during {what}",
                    {"battery": round(s.battery, 2)},
                )
            )
        return True

    def _action(self, node: ActionNode, path: str) -> bool:
        self._count()
        w, s, p = self.world, self.state, node.params
        if node.name == "navigate_to":
            target = str(p.get("target"))
            cell = w.resolve_target(target)
            if cell is None:
                return self._fail("unknown_target", path, f"unknown navigation target '{target}'")
            if not w.in_bounds(cell):
                return self._fail(
                    "out_of_workspace", path, f"target {target} is outside the workspace", cell=list(cell)
                )
            route = astar(w, s.cell, cell, self.blocked)
            if route is None:
                return self._fail(
                    "unreachable",
                    path,
                    f"no path from {list(s.cell)} to {target} avoiding {sorted(self.plan.avoid_zones)}",
                    target=target,
                    cell=list(cell),
                )
            self.segments.append(NavSegment(path, target, route, s.holding))
            s.cell = cell
            return self._drain(path_length(route) * w.battery_per_cell, path, f"navigate_to({target})")
        if node.name == "pick":
            obj = str(p.get("object"))
            here = w.location_at(s.cell)
            if s.holding is not None:
                return self._fail(
                    "precondition_failed", path, f"pick({obj}) while already holding {s.holding}"
                )
            if obj not in s.objects:
                return self._fail("precondition_failed", path, f"pick({obj}): no such object")
            if s.objects[obj] != here:
                return self._fail(
                    "precondition_failed",
                    path,
                    f"pick({obj}) but {obj} is at {s.objects[obj]} and the robot is at {here or list(s.cell)}",
                )
            spec = w.objects.get(obj)
            if spec is not None and spec.weight_kg > w.payload_kg:
                return self._fail(
                    "payload_exceeded",
                    path,
                    f"{obj} weighs {spec.weight_kg} kg > payload {w.payload_kg} kg",
                    weight=spec.weight_kg,
                )
            s.holding = obj
            s.objects[obj] = "robot"
            return self._drain(w.battery_per_manipulation, path, f"pick({obj})")
        if node.name == "place":
            obj, loc = str(p.get("object")), str(p.get("location"))
            if s.holding != obj:
                return self._fail(
                    "precondition_failed", path, f"place({obj}) but holding {s.holding or 'nothing'}"
                )
            if w.locations.get(loc) != s.cell:
                return self._fail(
                    "precondition_failed",
                    path,
                    f"place({obj}, {loc}) but the robot is at {w.location_at(s.cell) or list(s.cell)}",
                )
            s.holding = None
            s.objects[obj] = loc
            return self._drain(w.battery_per_manipulation, path, f"place({obj})")
        if node.name == "wait":
            secs = float(p.get("seconds", 0))
            return self._drain(secs * w.battery_per_second_wait, path, "wait")
        if node.name == "charge":
            if s.cell != w.locations[w.charger_location]:
                return self._fail("precondition_failed", path, "charge() away from the charger")
            s.battery = w.battery_capacity
            return True
        return self._fail("unknown_action", path, f"unknown action {node.name}")


def _fmt(params: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def goal_satisfied(world: World, state: SymState, goal: list[Predicate]) -> bool:
    return all(evaluate_predicate(world, state, g.name, g.params) for g in goal)
