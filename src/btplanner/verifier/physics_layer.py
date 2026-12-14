"""Layer (d): dry-run of the plan in a throwaway headless PyBullet scene, looking for collisions."""

from __future__ import annotations

from btplanner.schema import Plan
from btplanner.sim.executor import ExecutionResult, execute_plan
from btplanner.symbolic import InitialState
from btplanner.verifier.base import Violation
from btplanner.world import World


def check_physics(world: World, plan: Plan, init: InitialState) -> tuple[list[Violation], ExecutionResult]:
    # The dry-run monitors no zones (that is layer c's job) and has no pose noise.
    result = execute_plan(world, plan, init, true_forbidden=[], noise_std=0.0)
    out: list[Violation] = []
    for e in result.events:
        if e.kind != "collision":
            continue
        zones = e.details.get("zones", [])
        hint = (
            f"; the collision is inside zone(s) {zones}, consider adding them to avoid_zones" if zones else ""
        )
        out.append(
            Violation(
                layer="physics",
                code="collision",
                message=e.message
                + (f" while carrying {e.details['holding']}" if e.details.get("holding") else "")
                + hint,
                node_path=e.node_path,
                details=e.details,
            )
        )
    return out, result
