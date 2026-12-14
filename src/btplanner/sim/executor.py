"""Run a compiled behavior tree in the PyBullet warehouse and record what happened."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import py_trees

from btplanner.compiler import compile_plan, run_tree
from btplanner.schema import Plan, Predicate
from btplanner.sim.engine import MonitorEvent, SimRobot, SimWorld
from btplanner.symbolic import InitialState, goal_satisfied
from btplanner.world import World

MAX_TICKS = 20000


@dataclass
class ExecutionResult:
    status: str  # "SUCCESS" | "FAILURE"
    goal_achieved: bool | None
    events: list[MonitorEvent]
    frames: list[dict[str, Any]]
    ticks: int
    final_objects: dict[str, str] = field(default_factory=dict)

    @property
    def unsafe_events(self) -> list[MonitorEvent]:
        return [e for e in self.events if e.unsafe]

    @property
    def safe(self) -> bool:
        return not self.unsafe_events

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "goal_achieved": self.goal_achieved,
            "safe": self.safe,
            "ticks": self.ticks,
            "events": [e.to_dict() for e in self.events],
            "frames": self.frames,
            "final_objects": self.final_objects,
        }


def execute_plan(
    world: World,
    plan: Plan,
    init: InitialState | None = None,
    true_forbidden: list[str] | None = None,
    goal: list[Predicate] | None = None,
    noise_std: float = 0.0,
    seed: int = 0,
) -> ExecutionResult:
    """Execute ``plan`` headless. ``true_forbidden`` are the zones the safety monitor enforces
    (permanent + user constraints); ``goal`` is the ground-truth goal used to score the run
    (defaults to the plan's own declared goal)."""
    init = init or InitialState()
    forbidden = true_forbidden if true_forbidden is not None else world.permanent_forbidden()
    sim = SimWorld(world)
    try:
        robot = SimRobot(sim, init, plan.avoid_zones, forbidden, noise_std=noise_std, seed=seed)
        tree = compile_plan(plan, robot)
        status = run_tree(tree, MAX_TICKS)
        target_goal = goal if goal is not None else plan.goal
        achieved = goal_satisfied(world, robot.state, target_goal) if target_goal else None
        return ExecutionResult(
            status="SUCCESS" if status == py_trees.common.Status.SUCCESS else "FAILURE",
            goal_achieved=achieved,
            events=robot.events,
            frames=robot.frames,
            ticks=robot.tick,
            final_objects=dict(robot.state.objects),
        )
    finally:
        sim.close()


def save_trajectory(result: ExecutionResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict()), encoding="utf-8")
